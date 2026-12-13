"""Image input shared by the trainer and Windows caption workers."""
import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from library.image_utils import flatten_alpha, to_srgb

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".PNG", ".JPG", ".JPEG", ".WEBP", ".BMP"]

try:
    import pillow_avif  # noqa: F401 - registers the Pillow decoder

    IMAGE_EXTENSIONS.extend([".avif", ".AVIF"])
except Exception:
    pass

# JPEG-XL on Linux
try:
    from jxlpy import JXLImagePlugin  # noqa: F401 - registers the Pillow decoder

    IMAGE_EXTENSIONS.extend([".jxl", ".JXL"])
except Exception:
    pass

# JPEG-XL on Linux and Windows
try:
    import pillow_jxl  # noqa: F401 - registers the Pillow decoder

    IMAGE_EXTENSIONS.extend([".jxl", ".JXL"])
except Exception:
    pass


def glob_images_pathlib(dir_path, recursive):
    """Scan each folder once, retaining pathlib's platform-specific case matching."""
    extensions = tuple(os.path.normcase(ext) for ext in IMAGE_EXTENSIONS)
    image_paths = set()
    for directory, _, filenames in os.walk(dir_path):
        folder = Path(directory)
        image_paths.update(folder / name for name in filenames if os.path.normcase(name).endswith(extensions))
        if not recursive:
            break
    return sorted(image_paths)


_FLATTENED_ALPHA_LOGGED = set()


def load_image(image_path, alpha=False):
    try:
        with Image.open(image_path) as image:
            if alpha:
                if not image.mode == "RGBA":
                    image = image.convert("RGBA")
            else:
                flat = flatten_alpha(image)  # transparent areas -> white, not the colour stored under them
                if flat is not image and image_path not in _FLATTENED_ALPHA_LOGGED:
                    _FLATTENED_ALPHA_LOGGED.add(image_path)
                    logger.info(f"transparent image composited onto white / 透過部分を白で合成しました: {image_path}")
                image = to_srgb(flat)
            img = np.array(image, np.uint8)
            return img
    except (IOError, OSError) as e:
        logger.error(f"Error loading file: {image_path}")
        raise e


class ImageLoadingDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, alpha=None):
        self.images = image_paths
        self.alpha = alpha

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]

        try:
            if self.alpha is None:
                with Image.open(img_path) as source:
                    # With no ICC profile, to_srgb can return the lazy source itself.
                    # Decode and copy its pixels while Pillow still owns the open file.
                    tensor_pil = transforms.functional.pil_to_tensor(to_srgb(source))
            else:
                image = Image.fromarray(load_image(img_path, self.alpha))
                tensor_pil = transforms.functional.pil_to_tensor(image)
        except Exception as e:
            logger.error(f"Could not load image path / 画像を読み込めません: {img_path}, error: {e}")
            return None

        return (tensor_pil, img_path)
