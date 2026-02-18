"""マスク関連のユーティリティ（IoU計算、ポリゴン変換、画像合成など）"""

import numpy as np
from PIL import Image
import cv2


def mask_from_alpha(pil_img: Image.Image) -> np.ndarray:
    """RGBA画像のアルファチャンネルからバイナリマスクを生成する。

    Args:
        pil_img: RGBA形式のPIL画像

    Returns:
        2次元バイナリマスク（0/1のuint8配列）
    """
    if pil_img.mode != "RGBA":
        pil_img = pil_img.convert("RGBA")
    alpha = np.array(pil_img.split()[-1])
    return (alpha > 0).astype(np.uint8)


def paste_rgba(base: Image.Image, overlay: Image.Image, position: tuple) -> Image.Image:
    """RGBA画像をベース画像上にアルファブレンドで合成する。

    Args:
        base: ベース画像
        overlay: 重ねる画像（RGBA）
        position: 貼り付け位置 (x, y)

    Returns:
        合成後のRGBA画像
    """
    base_rgba = base.convert("RGBA")
    layer = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    layer.paste(overlay, position, overlay)
    return Image.alpha_composite(base_rgba, layer)


def bbox_from_mask(mask: np.ndarray):
    """バイナリマスクからバウンディングボックスを計算する。

    Args:
        mask: 2次元バイナリ配列

    Returns:
        (xmin, ymin, xmax, ymax) のタプル、またはマスクが空の場合 None
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def mask_to_polygons(mask: np.ndarray) -> list:
    """バイナリマスクからCOCO形式のポリゴン座標リストに変換する。

    Args:
        mask: 2次元バイナリ配列（0/1）

    Returns:
        ポリゴンのリスト。各ポリゴンは [x1, y1, x2, y2, ...] のfloatリスト。
    """
    mask_u8 = (mask.astype("uint8") * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if contour.ndim == 3:
            contour = contour.reshape(-1, 2)
        if contour.shape[0] < 3:
            continue
        poly = [float(x) for x in contour.flatten().tolist()]
        polygons.append(poly)
    return polygons


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """2つのバイナリマスクのIoU（Intersection over Union）を計算する。

    Args:
        mask1: バイナリマスク1
        mask2: バイナリマスク2

    Returns:
        IoU値（0.0〜1.0）
    """
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def compute_bbox_iou(box_a: tuple, box_b: tuple) -> float:
    """2つのバウンディングボックスのIoUを計算する。

    Args:
        box_a: (xmin, ymin, xmax, ymax)
        box_b: (xmin, ymin, xmax, ymax)

    Returns:
        IoU値（0.0〜1.0）
    """
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_w = max(0, min(xa2, xb2) - max(xa1, xb1))
    inter_h = max(0, min(ya2, yb2) - max(ya1, yb1))
    inter = inter_w * inter_h
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter
    if union == 0:
        return 0.0
    return float(inter) / float(union)
