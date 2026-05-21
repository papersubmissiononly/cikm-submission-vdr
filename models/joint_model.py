"""DistilVDR Joint Model: Query Encoder + Doc Encoder, 768d direct alignment.

Query:  DistilBERT (66M) → Linear(768→768) → L2-norm → 768d
Doc:    InternViT-300M → ModernBERT (149M) → Linear(768→768) → L2-norm → 768d
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


def _load_visual_encoder(name: str):
    """Load visual encoder, extracting vision-only model if needed."""
    model = AutoModel.from_pretrained(name, trust_remote_code=True)
    if hasattr(model, "vision_encoder"):
        return model.vision_encoder, 256
    if hasattr(model, "vision_model"):
        cfg = model.config
        dim = cfg.vision_config.hidden_size if hasattr(cfg, "vision_config") else cfg.hidden_size
        return model.vision_model, dim
    dim = model.config.hidden_size
    return model, dim


class QueryEncoder(nn.Module):
    """DistilBERT → (mean or EOS/last-token pool) → Linear or MLP → L2-norm.

    pool_type:
      "mean" (default): masked mean over all non-pad tokens (legacy behavior).
      "eos":  take the last non-pad token (≈ [SEP] for DistilBERT), matches the
              Qwen3-VL-Embedding teacher's _pooling_last behavior.
    """

    def __init__(self, backbone_name="distilbert/distilbert-base-uncased", embed_dim=768,
                 use_mlp=False, pool_type="mean"):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        self.tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(backbone_name)
        hidden = self.backbone.config.hidden_size
        if use_mlp:
            self.proj = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, embed_dim))
        else:
            self.proj = nn.Linear(hidden, embed_dim)
        assert pool_type in ("mean", "eos"), f"Invalid pool_type: {pool_type}"
        self.pool_type = pool_type

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        if self.pool_type == "eos":
            # Last non-pad token index per row (matches Qwen3-VL _pooling_last)
            seq_lengths = attention_mask.sum(dim=1).long() - 1  # (B,)
            batch_idx = torch.arange(hidden.size(0), device=hidden.device)
            pooled = hidden[batch_idx, seq_lengths]
        else:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        emb = self.proj(pooled)
        return F.normalize(emb, p=2, dim=-1)


class DocEncoder(nn.Module):
    """[ViT or SigLIP2] → [optional pixel-shuffle] → Connect → [text encoder] →
       (mean or EOS pool) → Linear → L2-norm.

    pool_type:
      "mean" (default): mean over all pseudo-tokens (legacy behavior).
      "eos":  append a learnable [EOS] embedding and extract its final hidden
              state.

    pixel_shuffle_r:
      1 (default, legacy): no shuffle. Used by InternViT-300M + ModernBERT
         where ModernBERT's 8192 context can absorb 7 × 1024 patches.
      r > 1: pixel-shuffle the spatial patch grid by factor r, concatenating
         the r×r neighborhood into a single fat token (dim × r²). A subsequent
         linear connect projects back to text_dim. Used when the text backbone
         has shorter context (e.g., DistilBERT max_pos=512) so we must compress
         the patch sequence before feeding it in. r=4 → 64 tokens/tile, which
         fits 7 tiles in 448 positions. Matches ColModernVBERT's recipe.
    """

    def __init__(
        self,
        visual_encoder_name="OpenGVLab/InternViT-300M-448px-V2_5",
        text_backbone_name="answerdotai/ModernBERT-base",
        embed_dim=768,
        visual_encoder_lr_scale=0.033,
        use_mlp=False,
        pool_type="mean",
        pixel_shuffle_r=1,
    ):
        super().__init__()
        self.visual_encoder_lr_scale = visual_encoder_lr_scale
        assert pool_type in ("mean", "eos"), f"Invalid pool_type: {pool_type}"
        self.pool_type = pool_type
        assert pixel_shuffle_r >= 1, f"pixel_shuffle_r must be ≥1, got {pixel_shuffle_r}"
        self.pixel_shuffle_r = int(pixel_shuffle_r)

        # Visual encoder (bfloat16 for flash attention)
        self.visual_encoder, self.vis_dim = _load_visual_encoder(visual_encoder_name)
        self._vis_dtype = torch.bfloat16
        try:
            self.visual_encoder = self.visual_encoder.to(self._vis_dtype)
        except Exception:
            self._vis_dtype = torch.float32

        # Text backbone
        self.text_backbone = AutoModel.from_pretrained(text_backbone_name)
        text_dim = self.text_backbone.config.hidden_size  # typically 768

        # Connect: (vis_dim × r²) → text_dim (when pixel_shuffle_r>1, input is fat)
        connect_in = self.vis_dim * (self.pixel_shuffle_r ** 2)
        self.connect = nn.Linear(connect_in, text_dim)

        # Learnable [EOS] query token (only used if pool_type == "eos")
        if pool_type == "eos":
            self.eos_token = nn.Parameter(torch.randn(1, 1, text_dim) * 0.02)

        # Projection head
        if use_mlp:
            self.proj = nn.Sequential(nn.Linear(text_dim, text_dim), nn.GELU(), nn.Linear(text_dim, embed_dim))
        else:
            self.proj = nn.Linear(text_dim, embed_dim)

    def _pixel_shuffle(self, patches):
        """Pixel-shuffle by factor r: (B, H*W, D) → (B, (H/r)*(W/r), D*r²).

        Assumes patches come from a square grid (H=W=√N). Concatenates each
        r×r neighborhood's features into one fat token — information preserving,
        reduces sequence length by r².
        """
        import math
        B, N, D = patches.shape
        hw = int(round(math.sqrt(N)))
        if hw * hw != N:
            # Non-square grid — fall back to identity (skip shuffle)
            return patches
        r = self.pixel_shuffle_r
        if hw % r != 0:
            # Shape doesn't divide evenly — can't shuffle
            return patches
        x = patches.reshape(B, hw, hw, D)
        x = x.reshape(B, hw // r, r, hw // r, r, D)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # (B, H/r, W/r, r, r, D)
        x = x.reshape(B, (hw // r) ** 2, r * r * D)
        return x

    def get_param_groups(self, base_lr):
        vis_lr = base_lr * self.visual_encoder_lr_scale
        groups = [
            {"params": self.visual_encoder.parameters(), "lr": vis_lr},
            {"params": self.connect.parameters(), "lr": base_lr},
            {"params": self.text_backbone.parameters(), "lr": base_lr},
            {"params": self.proj.parameters(), "lr": base_lr},
        ]
        if self.pool_type == "eos":
            groups.append({"params": [self.eos_token], "lr": base_lr})
        return groups

    def forward(self, pixel_values, attention_mask=None, pixel_attention_mask=None,
                spatial_shapes=None, tile_mask=None, **kwargs):
        """
        pixel_values: (B, 3, H, W) for single-tile (legacy) or
                      (B, T, 3, H, W) for dynamic-tiling mode.
        tile_mask:    (B, T) bool, True for real tiles, False for padding.
                      Required when pixel_values is 5D.
        """
        # Visual encoder kwargs
        vis_kwargs = {**kwargs}
        attn = pixel_attention_mask if pixel_attention_mask is not None else attention_mask
        if attn is not None:
            vis_kwargs["attention_mask"] = attn
        if spatial_shapes is not None:
            vis_kwargs["spatial_shapes"] = spatial_shapes

        is_tiled = pixel_values.dim() == 5
        if is_tiled:
            B, T, C, H, W = pixel_values.shape
            pv = pixel_values.reshape(B * T, C, H, W)
        else:
            B = pixel_values.size(0)
            T = 1
            pv = pixel_values

        # Visual encoder → patch tokens
        vis_out = self.visual_encoder(pixel_values=pv.to(self._vis_dtype), **vis_kwargs)
        patch_tokens = vis_out.last_hidden_state if hasattr(vis_out, "last_hidden_state") else vis_out[0]
        patch_tokens = patch_tokens.float()

        # Handle spatial (B, C, H, W) → (B, N, C)
        if patch_tokens.dim() == 4:
            patch_tokens = F.adaptive_avg_pool2d(patch_tokens, (16, 16))
            patch_tokens = patch_tokens.flatten(2).transpose(1, 2)

        # Optional pixel-shuffle (per-tile, before reshaping across tiles)
        if self.pixel_shuffle_r > 1:
            patch_tokens = self._pixel_shuffle(patch_tokens)
            # shape now (B*T, N', D × r²) with N' = N / r²

        N_per_tile = patch_tokens.size(1)
        vis_dim = patch_tokens.size(2)  # D if r=1, D×r² if pixel-shuffled

        # Reshape back if tiled: (B*T, N', C) → (B, T*N', C)
        if is_tiled:
            patch_tokens = patch_tokens.reshape(B, T * N_per_tile, vis_dim)

        # Connect → text backbone
        pseudo_tokens = self.connect(patch_tokens)
        max_pos = self.text_backbone.config.max_position_embeddings

        # Build attention mask: real tile patches get 1, padded tile patches get 0
        if is_tiled and tile_mask is not None:
            # tile_mask: (B, T) → expand to (B, T, N_per_tile) → (B, T*N_per_tile)
            attn_mask = tile_mask.unsqueeze(-1).expand(B, T, N_per_tile).reshape(B, T * N_per_tile)
            attn_mask = attn_mask.to(pseudo_tokens.device).long()
        else:
            attn_mask = torch.ones(B, pseudo_tokens.size(1),
                                   device=pseudo_tokens.device, dtype=torch.long)

        if self.pool_type == "eos":
            # Reserve room for the appended EOS token; truncate patches if needed.
            if pseudo_tokens.size(1) > max_pos - 1:
                pseudo_tokens = pseudo_tokens[:, :max_pos - 1]
                attn_mask = attn_mask[:, :max_pos - 1]
            eos = self.eos_token.expand(B, 1, -1).to(pseudo_tokens.dtype)
            pseudo_tokens = torch.cat([pseudo_tokens, eos], dim=1)
            attn_mask = torch.cat([attn_mask,
                                   torch.ones(B, 1, device=attn_mask.device, dtype=torch.long)],
                                  dim=1)
        else:
            if pseudo_tokens.size(1) > max_pos:
                pseudo_tokens = pseudo_tokens[:, :max_pos]
                attn_mask = attn_mask[:, :max_pos]

        text_out = self.text_backbone(inputs_embeds=pseudo_tokens, attention_mask=attn_mask)

        if self.pool_type == "eos":
            pooled = text_out.last_hidden_state[:, -1, :]
        else:
            # Masked mean pool (ignore padded-tile positions)
            mask_f = attn_mask.unsqueeze(-1).float()
            pooled = (text_out.last_hidden_state * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
        emb = self.proj(pooled)
        return F.normalize(emb, p=2, dim=-1)
