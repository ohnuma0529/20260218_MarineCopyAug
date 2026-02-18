#!/usr/bin/env python3
"""2段階合成データ拡張のエントリポイント

背景画像、カゴテンプレート、魚画像を合成し、
COCO形式アノテーション付きの学習データセットを生成する。

Usage:
    python generate.py --config config.yaml
    python generate.py --config config.yaml --images 10
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from copy_augment.config import load_config
from copy_augment.fish_placer import collect_fish_images
from copy_augment.basket_composer import compose_image
from copy_augment.annotation_writer import AnnotationWriter
from copy_augment.visualizer import draw_visualization


def main():
    parser = argparse.ArgumentParser(
        description="2段階合成によるデータ拡張（カゴ＋魚→背景）"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="設定ファイルのパス（デフォルト: config.yaml）"
    )
    # CLIからのオーバーライド（任意）
    parser.add_argument("--images", type=int, default=None, help="生成画像数のオーバーライド")
    parser.add_argument("--seed", type=int, default=None, help="乱数シードのオーバーライド")
    parser.add_argument("--output-dir", type=str, default=None, help="出力先のオーバーライド")
    args = parser.parse_args()

    # 設定の読み込み
    config = load_config(args.config)

    # CLIオーバーライドの適用
    if args.images is not None:
        config.generation.num_images = args.images
    if args.seed is not None:
        config.generation.seed = args.seed
    if args.output_dir is not None:
        config.paths.output_dir = Path(args.output_dir)

    # 乱数シード設定
    random.seed(config.generation.seed)
    np.random.seed(config.generation.seed)

    # 入力データの収集
    bg_dir = config.paths.backgrounds_dir
    IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
    backgrounds = [
        p for p in bg_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not backgrounds:
        print(f"エラー: 背景画像が見つかりません: {bg_dir}")
        return

    fish_paths, species_set = collect_fish_images(config.paths.fish_images_dir)
    if not fish_paths:
        print(f"エラー: 魚画像が見つかりません: {config.paths.fish_images_dir}")
        return

    # 出力ディレクトリの準備
    out_dir = config.paths.output_dir
    images_dir = out_dir / "images"
    masks_dir = out_dir / "masks"
    visuals_dir = out_dir / "visuals"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    # アノテーションライター初期化
    writer = AnnotationWriter(species_set)

    print(f"=== 2段階合成データ拡張 ===")
    print(f"背景画像数: {len(backgrounds)}")
    print(f"魚画像数:   {len(fish_paths)} ({len(species_set)} 種)")
    print(f"生成枚数:   {config.generation.num_images}")
    print(f"出力先:     {out_dir}")
    print()

    # 画像生成ループ
    ann_id_counter = 1
    for i in range(config.generation.num_images):
        bg_path = random.choice(backgrounds)
        print(f"[{i + 1}/{config.generation.num_images}] 背景: {bg_path.name}")

        result = compose_image(
            background_path=bg_path,
            basket_template_path=config.paths.basket_template,
            fish_paths=fish_paths,
            basket_config=config.basket,
            fish_config=config.fish,
        )

        composed_image = result["image"]
        annotations = result["annotations"]

        # 画像の保存
        img_name = f"synthetic_{i:06d}.png"
        composed_image.save(images_dir / img_name)

        # マスクの保存
        for ann in annotations:
            mask_pil = Image.fromarray((ann["mask"] * 255).astype("uint8"))
            mask_pil.save(masks_dir / f"synthetic_{i:06d}_inst{ann_id_counter:06d}.png")
            ann_id_counter += 1

        # アノテーションの追加
        w, h = composed_image.size
        writer.add_image(img_name, w, h, annotations)

        # 可視化の保存
        vis = draw_visualization(composed_image, annotations)
        cv2.imwrite(str(visuals_dir / f"synthetic_{i:06d}_vis.png"), vis)

    # COCOアノテーションの保存
    writer.save(out_dir / "annotations_coco.json")

    print()
    print(f"完了！")
    print(f"  画像数:       {writer.image_count}")
    print(f"  アノテーション数: {writer.annotation_count}")
    print(f"  出力先:       {out_dir}")


if __name__ == "__main__":
    main()
