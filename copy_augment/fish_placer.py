"""カゴテンプレート内に魚を配置する処理"""

import math
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from .image_transform import random_transform_fish
from .mask_utils import mask_from_alpha, paste_rgba


def collect_fish_images(fish_dir: Path) -> Tuple[List[Path], set]:
    """魚画像ディレクトリから全画像ファイルパスと種名の一覧を取得する。

    Args:
        fish_dir: 種ごとのサブフォルダを含むディレクトリ

    Returns:
        (全魚画像パスのリスト, 種名のセット)
    """
    IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
    fish_files = []
    species_set = set()

    for species_dir in sorted(fish_dir.iterdir()):
        if not species_dir.is_dir():
            continue
        for img_path in species_dir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                fish_files.append(img_path)
                species_set.add(species_dir.name)

    return fish_files, species_set


def place_fish_in_basket(
    basket_img: Image.Image,
    fish_paths: List[Path],
    min_fish: int = 5,
    max_fish: int = 10,
    max_overlap_iou: float = 0.3,
    min_center_dist_factor: float = 0.12,
    rotation_range: tuple = (-30.0, 30.0),
) -> Tuple[Image.Image, list]:
    """カゴテンプレート上にランダムに魚を配置する。

    Args:
        basket_img: カゴテンプレート画像（RGBA）
        fish_paths: 魚画像ファイルパスのリスト
        min_fish: 配置する最小魚数
        max_fish: 配置する最大魚数
        max_overlap_iou: 魚同士の最大許容IoU
        min_center_dist_factor: 魚中心間の最小距離係数（カゴ短辺に対する割合）
        rotation_range: 回転角度の範囲（度）

    Returns:
        (合成後のカゴ画像, アノテーションリスト)
        各アノテーションは {"species": str, "mask": np.ndarray, "bbox": tuple} の辞書
    """
    basket_w, basket_h = basket_img.size
    basket_short_side = min(basket_w, basket_h)
    base = basket_img.copy()

    placed_masks: List[np.ndarray] = []
    placed_centers: List[Tuple[float, float, int, int]] = []
    annotations = []

    num_fish = random.randint(min_fish, max_fish)
    placed_count = 0
    max_total_trials = max(500, num_fish * 200)

    for trial in range(max_total_trials):
        if placed_count >= num_fish:
            break

        fish_path = random.choice(fish_paths)
        try:
            fish_img = Image.open(fish_path).convert("RGBA")
        except Exception:
            continue

        transformed = random_transform_fish(fish_img, basket_short_side, rotation_range)
        mask = mask_from_alpha(transformed)
        inst_h, inst_w = mask.shape

        if inst_w == 0 or inst_h == 0 or inst_w > basket_w or inst_h > basket_h:
            continue

        # 配置位置を50回試行
        for _ in range(50):
            x = random.randint(0, basket_w - inst_w)
            y = random.randint(0, basket_h - inst_h)

            placed_mask = np.zeros((basket_h, basket_w), dtype=np.uint8)
            placed_mask[y : y + inst_h, x : x + inst_w] = mask

            # 中心距離チェック（密集回避）
            cx = x + inst_w / 2.0
            cy = y + inst_h / 2.0
            min_dist = min_center_dist_factor * basket_short_side

            too_close = any(
                math.hypot(pcx - cx, pcy - cy) < min_dist
                for pcx, pcy, _, _ in placed_centers
            )
            if too_close:
                continue

            # IoUチェック
            too_much_overlap = any(
                _compute_mask_iou(pm, placed_mask) > max_overlap_iou
                for pm in placed_masks
            )
            if too_much_overlap:
                continue

            # 配置を確定
            base = paste_rgba(base, transformed, (x, y))
            placed_masks.append(placed_mask)
            placed_centers.append((cx, cy, inst_w, inst_h))

            from .mask_utils import bbox_from_mask
            bbox = bbox_from_mask(placed_mask)
            annotations.append({
                "species": fish_path.parent.name,
                "mask": placed_mask,
                "bbox": bbox,
            })
            placed_count += 1
            break

    return base, annotations


def _compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """2つのマスクのIoUを高速に計算する（内部用）"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)
