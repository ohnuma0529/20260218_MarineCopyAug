"""画像のランダム変換（スケール・回転）"""

import random
from PIL import Image


def random_transform_fish(
    fish_img: Image.Image,
    basket_short_side: int,
    rotation_range: tuple = (-30.0, 30.0),
) -> Image.Image:
    """カゴ内に収まるよう魚画像をランダムにスケール・回転する。

    スケール範囲は、魚の長辺がカゴの短辺以下になるよう自動計算される。

    Args:
        fish_img: RGBA形式の魚画像
        basket_short_side: カゴテンプレートの短辺のピクセル数
        rotation_range: 回転角度の下限・上限（度）

    Returns:
        変換後のRGBA画像
    """
    w, h = fish_img.size
    long_side = max(w, h)
    if long_side == 0:
        return fish_img

    scale_max = max(0.01, float(basket_short_side) / float(long_side))
    scale_min = scale_max / 3.0
    scale = random.uniform(scale_min, scale_max)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    result = fish_img.resize((new_w, new_h), resample=Image.BICUBIC)

    angle = random.uniform(rotation_range[0], rotation_range[1])
    result = result.rotate(angle, expand=True)

    return result
