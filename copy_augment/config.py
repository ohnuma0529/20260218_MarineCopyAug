"""設定ファイル（config.yaml）の読み込みとバリデーション"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import yaml


@dataclass
class PathsConfig:
    """入出力パスの設定"""
    backgrounds_dir: Path
    basket_template: Path
    fish_images_dir: Path
    output_dir: Path


@dataclass
class GenerationConfig:
    """生成全般の設定"""
    num_images: int = 200
    seed: int = 0


@dataclass
class BasketConfig:
    """カゴ配置の設定"""
    min_count: int = 1
    max_count: int = 5
    scale_min: float = 1.0
    scale_max: float = 2.0
    max_overlap_iou: float = 0.05


@dataclass
class FishConfig:
    """魚配置の設定"""
    min_per_basket: int = 5
    max_per_basket: int = 10
    max_overlap_iou: float = 0.3
    min_center_dist_factor: float = 0.12
    rotation_range: Tuple[float, float] = (-30.0, 30.0)


@dataclass
class AugmentConfig:
    """合成データ拡張の全設定"""
    paths: PathsConfig
    generation: GenerationConfig
    basket: BasketConfig
    fish: FishConfig


def load_config(config_path: str) -> AugmentConfig:
    """config.yaml を読み込み、AugmentConfig を返す。

    Args:
        config_path: 設定ファイルのパス

    Returns:
        AugmentConfig: 解析済み設定

    Raises:
        FileNotFoundError: 設定ファイルが存在しない場合
        ValueError: 必須パラメータが不足している場合
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"設定ファイルが見つかりません: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        raise ValueError("設定ファイルが空です")

    # パス設定
    paths_raw = raw.get("paths", {})
    paths = PathsConfig(
        backgrounds_dir=Path(paths_raw.get("backgrounds_dir", "back")),
        basket_template=Path(paths_raw.get("basket_template", "double_sync/basket.png")),
        fish_images_dir=Path(paths_raw.get("fish_images_dir", "onlyfish_crops")),
        output_dir=Path(paths_raw.get("output_dir", "output")),
    )

    # 生成設定
    gen_raw = raw.get("generation", {})
    generation = GenerationConfig(
        num_images=gen_raw.get("num_images", 200),
        seed=gen_raw.get("seed", 0),
    )

    # カゴ設定
    basket_raw = raw.get("basket", {})
    basket = BasketConfig(
        min_count=basket_raw.get("min_count", 1),
        max_count=basket_raw.get("max_count", 5),
        scale_min=basket_raw.get("scale_min", 1.0),
        scale_max=basket_raw.get("scale_max", 2.0),
        max_overlap_iou=basket_raw.get("max_overlap_iou", 0.05),
    )

    # 魚設定
    fish_raw = raw.get("fish", {})
    rot = fish_raw.get("rotation_range", [-30.0, 30.0])
    fish = FishConfig(
        min_per_basket=fish_raw.get("min_per_basket", 5),
        max_per_basket=fish_raw.get("max_per_basket", 10),
        max_overlap_iou=fish_raw.get("max_overlap_iou", 0.3),
        min_center_dist_factor=fish_raw.get("min_center_dist_factor", 0.12),
        rotation_range=(float(rot[0]), float(rot[1])),
    )

    config = AugmentConfig(paths=paths, generation=generation, basket=basket, fish=fish)
    _validate(config)
    return config


def _validate(config: AugmentConfig) -> None:
    """設定の妥当性を検証する"""
    p = config.paths
    if not p.backgrounds_dir.exists():
        raise FileNotFoundError(f"背景画像ディレクトリが存在しません: {p.backgrounds_dir}")
    if not p.basket_template.exists():
        raise FileNotFoundError(f"カゴテンプレートが存在しません: {p.basket_template}")
    if not p.fish_images_dir.exists():
        raise FileNotFoundError(f"魚画像ディレクトリが存在しません: {p.fish_images_dir}")

    b = config.basket
    if b.min_count < 1:
        raise ValueError(f"basket.min_count は1以上である必要があります: {b.min_count}")
    if b.max_count < b.min_count:
        raise ValueError(f"basket.max_count ({b.max_count}) < basket.min_count ({b.min_count})")

    f = config.fish
    if f.min_per_basket < 1:
        raise ValueError(f"fish.min_per_basket は1以上である必要があります: {f.min_per_basket}")
    if f.max_per_basket < f.min_per_basket:
        raise ValueError(
            f"fish.max_per_basket ({f.max_per_basket}) < fish.min_per_basket ({f.min_per_basket})"
        )
