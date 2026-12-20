# Reference: https://github.com/woctezuma/match-steam-banners/blob/master/generic_utils.py

import io

import numpy as np
from PIL import Image as pil_image


def get_interpolation_methods():
    interpolation_methods = {
        "nearest": pil_image.Resampling.NEAREST,
        "bilinear": pil_image.Resampling.BILINEAR,
        "bicubic": pil_image.Resampling.BICUBIC,
    }

    return interpolation_methods


def resize_image(img, target_size=None, interpolation="nearest"):
    interpolation_methods = get_interpolation_methods()
    resample = interpolation_methods[interpolation]

    if target_size is not None:
        width_height_tuple = (target_size[1], target_size[0])
        if img.size != width_height_tuple:
            img = img.resize(width_height_tuple, resample)

    return img


def load_image(image_filename, target_size=None, interpolation="nearest"):
    with open(image_filename, "rb") as f:
        img = pil_image.open(io.BytesIO(f.read()))
        img = resize_image(img, target_size=target_size, interpolation=interpolation)

    return img
