"""合成結果の可視化（BBox・セグメンテーションオーバーレイ）"""

import numpy as np
import cv2
from PIL import Image


def draw_visualization(image: Image.Image, annotations: list) -> np.ndarray:
    """合成画像にBBoxとセグメンテーションマスクを描画した可視化画像を生成する。

    Args:
        image: 合成済みRGB画像
        annotations: アノテーション辞書のリスト
            各要素は {"species": str, "mask": ndarray, "bbox": tuple, ...}

    Returns:
        BGR形式のnumpy配列（OpenCV形式の可視化画像）
    """
    vis = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    overlay = vis.copy()

    RED = (0, 0, 255)

    # セグメンテーションマスクの描画
    for ann in annotations:
        mask = ann["mask"]
        overlay[mask == 1] = (
            overlay[mask == 1] * 0.4 + np.array(RED) * 0.6
        ).astype(np.uint8)

    # BBoxとラベルの描画
    for ann in annotations:
        bbox = ann["bbox"]
        if bbox is None:
            continue
        xmin, ymin, xmax, ymax = bbox
        cv2.rectangle(overlay, (xmin, ymin), (xmax, ymax), RED, 2)
        cv2.putText(
            overlay,
            ann["species"],
            (xmin, max(0, ymin - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            RED,
            2,
        )

    # 最終ブレンド
    result = cv2.addWeighted(overlay, 0.85, vis, 0.15, 0)
    return result
