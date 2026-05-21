"""Dynamic tiling utility (InternVL V2 port).

Shared between eval_doc_tiled.py and train_doc_only.py.
"""
import torch
from PIL import Image


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_tile(image, min_num=1, max_num=4, image_size=448, use_thumbnail=True):
    """Split an image into 448×448 crops following InternVL V2's dynamic_preprocess.

    Returns a list of PIL.Image tiles of size (image_size, image_size). The final
    element is the whole-image thumbnail if `use_thumbnail=True` and more than one
    crop was produced.
    """
    orig_w, orig_h = image.size
    aspect_ratio = orig_w / orig_h

    target_ratios = sorted(
        {(i, j) for n in range(min_num, max_num + 1)
         for i in range(1, n + 1) for j in range(1, n + 1)
         if min_num <= i * j <= max_num},
        key=lambda x: x[0] * x[1],
    )
    best = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_w, orig_h, image_size)
    cols, rows = best

    target_w = image_size * cols
    target_h = image_size * rows
    resized = image.resize((target_w, target_h))

    tiles = []
    for idx in range(cols * rows):
        c = idx % cols
        r = idx // cols
        box = (c * image_size, r * image_size, (c + 1) * image_size, (r + 1) * image_size)
        tiles.append(resized.crop(box))

    if use_thumbnail and len(tiles) > 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def tile_and_pack(image, doc_processor, max_total_tiles=5, image_size=448,
                  min_num=1, max_num=4, use_thumbnail=True):
    """Dynamic-tile + pack into fixed-shape tensors for batching.

    Returns:
        pixel_values: (max_total_tiles, 3, image_size, image_size) float32 tensor,
                      with zero-padding after the last real tile.
        tile_mask:    (max_total_tiles,) bool tensor, True for real tiles.
    """
    tiles = dynamic_tile(image, min_num=min_num, max_num=max_num,
                         image_size=image_size, use_thumbnail=use_thumbnail)
    if len(tiles) > max_total_tiles:
        tiles = tiles[:max_total_tiles]

    processed = doc_processor(images=tiles, return_tensors="pt")
    tile_px = processed["pixel_values"]  # (n_tiles, 3, image_size, image_size)
    n = tile_px.size(0)

    pixel_values = torch.zeros(max_total_tiles, 3, image_size, image_size, dtype=tile_px.dtype)
    pixel_values[:n] = tile_px

    tile_mask = torch.zeros(max_total_tiles, dtype=torch.bool)
    tile_mask[:n] = True
    return pixel_values, tile_mask
