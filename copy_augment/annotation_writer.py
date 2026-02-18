"""COCOフォーマットのアノテーション管理と書き出し"""

import json
from pathlib import Path
from typing import Dict, List

from .mask_utils import bbox_from_mask


class AnnotationWriter:
    """COCOフォーマットのアノテーションを蓄積し、JSONファイルとして保存する。

    Attributes:
        categories: カテゴリ名→IDのマッピング
        coco: COCO形式の辞書（images, annotations, categories）
    """

    def __init__(self, species_names: set):
        """カテゴリ（魚種）一覧からCOCOデータ構造を初期化する。

        Args:
            species_names: 魚種名のセット
        """
        self.categories: Dict[str, int] = {
            name: idx + 1 for idx, name in enumerate(sorted(species_names))
        }
        self.coco = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": cat_id, "name": name}
                for name, cat_id in self.categories.items()
            ],
        }
        self._next_ann_id = 1
        self._next_img_id = 1

    def add_image(
        self,
        file_name: str,
        width: int,
        height: int,
        annotations: list,
    ) -> None:
        """1枚の画像とそのアノテーションをCOCOデータに追加する。

        Args:
            file_name: 画像ファイル名
            width: 画像の幅
            height: 画像の高さ
            annotations: アノテーション辞書のリスト
                各要素は {"species": str, "mask": ndarray, "bbox": tuple, "polygons": list}
        """
        img_id = self._next_img_id
        self.coco["images"].append({
            "id": img_id,
            "file_name": file_name,
            "width": width,
            "height": height,
        })
        self._next_img_id += 1

        for ann in annotations:
            species = ann["species"]
            cat_id = self.categories.get(species)
            if cat_id is None:
                continue

            mask = ann["mask"]
            bbox = ann["bbox"]
            polygons = ann["polygons"]
            area = int(mask.sum())

            self.coco["annotations"].append({
                "id": self._next_ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "segmentation": polygons,
                "area": area,
                "bbox": [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]],
                "iscrowd": 0,
            })
            self._next_ann_id += 1

    def save(self, output_path: Path) -> None:
        """COCOアノテーションをJSONファイルとして保存する。

        Args:
            output_path: 出力先のJSONファイルパス
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.coco, f)

    @property
    def annotation_count(self) -> int:
        """蓄積済みアノテーション数を返す"""
        return len(self.coco["annotations"])

    @property
    def image_count(self) -> int:
        """蓄積済み画像数を返す"""
        return len(self.coco["images"])
