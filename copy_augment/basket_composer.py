"""カゴを背景画像上に配置する処理"""

import random
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from .mask_utils import paste_rgba, bbox_from_mask, mask_to_polygons, compute_bbox_iou
from .fish_placer import place_fish_in_basket


def compose_image(
    background_path: Path,
    basket_template_path: Path,
    fish_paths: List[Path],
    basket_config,
    fish_config,
) -> dict:
    """1枚の合成画像を生成する。

    カゴテンプレートに魚を配置し、それを背景上にランダムに配置する。

    Args:
        background_path: 背景画像のパス
        basket_template_path: カゴテンプレートのパス
        fish_paths: 魚画像パスのリスト
        basket_config: カゴ設定（BasketConfig）
        fish_config: 魚設定（FishConfig）

    Returns:
        dict: {
            "image": PIL.Image (合成結果のRGB画像),
            "annotations": list (各アノテーション辞書),
        }
    """
    background = Image.open(background_path).convert("RGBA")
    bg_w, bg_h = background.size

    # カゴ数を決定
    num_baskets = random.randint(basket_config.min_count, basket_config.max_count)

    # 各カゴを生成
    baskets = []
    for _ in range(num_baskets):
        basket_template = Image.open(basket_template_path).convert("RGBA")
        basket_img, fish_annotations = place_fish_in_basket(
            basket_img=basket_template,
            fish_paths=fish_paths,
            min_fish=fish_config.min_per_basket,
            max_fish=fish_config.max_per_basket,
            max_overlap_iou=fish_config.max_overlap_iou,
            min_center_dist_factor=fish_config.min_center_dist_factor,
            rotation_range=fish_config.rotation_range,
        )
        baskets.append({"image": basket_img, "fish_annotations": fish_annotations})

    # カゴを背景上にランダム配置
    placed_basket_bboxes = []
    all_annotations = []
    composed = background.copy()
    max_placement_attempts = 200

    for basket_data in baskets:
        basket_img = basket_data["image"]
        bw0, bh0 = basket_img.size

        placed = False
        for _ in range(max_placement_attempts):
            # ランダムスケール・回転
            scale = random.uniform(basket_config.scale_min, basket_config.scale_max)
            angle = random.uniform(0, 360)

            new_w = max(1, int(bw0 * scale))
            new_h = max(1, int(bh0 * scale))
            resized = basket_img.resize((new_w, new_h), resample=Image.BICUBIC)
            rotated = resized.rotate(angle, expand=True)

            final_w, final_h = rotated.size
            if final_w > bg_w or final_h > bg_h:
                continue

            x = random.randint(0, bg_w - final_w)
            y = random.randint(0, bg_h - final_h)
            basket_bbox = (x, y, x + final_w, y + final_h)

            # 他のカゴとの重なりチェック
            overlaps = any(
                compute_bbox_iou(basket_bbox, existing_bbox) > basket_config.max_overlap_iou
                for existing_bbox in placed_basket_bboxes
            )
            if overlaps:
                continue

            # カゴを背景に合成
            composed = paste_rgba(composed, rotated, (x, y))
            placed_basket_bboxes.append(basket_bbox)

            # 各魚のアノテーションを最終画像座標系に変換
            for fish_ann in basket_data["fish_annotations"]:
                fish_mask = fish_ann["mask"]

                # マスクをスケール・回転して最終座標に変換
                mask_pil = Image.fromarray((fish_mask * 255).astype("uint8"))
                mask_pil = mask_pil.resize((new_w, new_h), resample=Image.NEAREST)
                mask_pil = mask_pil.rotate(angle, expand=True)
                mask_arr = np.array(mask_pil) > 0

                mask_h, mask_w = mask_arr.shape
                full_mask = np.zeros((bg_h, bg_w), dtype=np.uint8)

                # クリッピング処理
                paste_h = min(mask_h, bg_h - y)
                paste_w = min(mask_w, bg_w - x)
                if paste_h <= 0 or paste_w <= 0:
                    continue
                full_mask[y : y + paste_h, x : x + paste_w] = mask_arr[:paste_h, :paste_w].astype(np.uint8)

                bbox = bbox_from_mask(full_mask)
                if bbox is None:
                    continue

                polygons = mask_to_polygons(full_mask)
                if not polygons:
                    continue

                all_annotations.append({
                    "species": fish_ann["species"],
                    "mask": full_mask,
                    "bbox": bbox,
                    "polygons": polygons,
                })

            placed = True
            break

    return {
        "image": composed.convert("RGB"),
        "annotations": all_annotations,
    }
