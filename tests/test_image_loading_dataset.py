"""The caption worker must finish reading pixels before the image handle closes."""
import os

import numpy as np
from PIL import Image, ImageCms
import pytest
import torch

from library.train_util import ImageLoadingDataset, glob_images_pathlib


def test_caption_discovery_skips_directories_and_preserves_path_order(tmp_path):
    folder = tmp_path / "[subfolder].png"
    folder.mkdir()
    images = [tmp_path / "z.JPG", tmp_path / ".hidden.png", tmp_path / "a.webp", tmp_path / "그림.bmp"]
    child = folder / "child.jpeg"
    mixed = tmp_path / "mixed.JpG"
    for path in [*images, child, mixed, tmp_path / "z.txt", tmp_path / "other.jpeg.bak"]:
        path.touch()
    if os.name == "nt":
        images.append(mixed)
    assert glob_images_pathlib(tmp_path, recursive=False) == sorted(images)
    assert glob_images_pathlib(tmp_path, recursive=True) == sorted([*images, child])


@pytest.mark.parametrize("workers", [0, 1])
def test_caption_loader_keeps_plain_rgb_and_only_skips_corrupt_files(tmp_path, workers):
    from finetune.make_captions_by_git import collate_fn_remove_corrupted

    paths = []
    expected = []
    pixels = np.arange(9 * 13 * 3, dtype=np.uint8).reshape(9, 13, 3)
    for ext in ("png", "jpg"):
        path = tmp_path / f"plain.{ext}"
        Image.fromarray(pixels).save(path)
        with Image.open(path) as image:
            assert image.mode == "RGB" and not image.info.get("icc_profile")
            expected.append(torch.from_numpy(np.array(image)).permute(2, 0, 1))
        paths.append(path)
    corrupt = tmp_path / "truncated.png"
    corrupt.write_bytes(paths[0].read_bytes()[:50])
    loader = torch.utils.data.DataLoader(
        ImageLoadingDataset([paths[0], corrupt, paths[1]]), batch_size=2, num_workers=workers,
        collate_fn=collate_fn_remove_corrupted, multiprocessing_context="spawn" if workers else None,
    )
    records = [item for batch in loader for item in batch]
    assert [path for _, path in records] == paths
    for (tensor, _), reference in zip(records, expected):
        torch.testing.assert_close(tensor, reference, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["RGBA", "L", "RGB"])
def test_caption_loader_preserves_srgb_conversion(tmp_path, mode):
    path = tmp_path / "input.png"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    options = {"icc_profile": profile} if mode == "RGB" else {}
    Image.new(mode, (8, 6), 32 if mode == "L" else (32, 32, 32)).save(path, **options)
    tensor, _ = ImageLoadingDataset([path])[0]
    assert tensor.shape == (3, 6, 8)
    assert tensor.dtype == torch.uint8
    assert torch.equal(tensor, torch.full_like(tensor, 32))


@pytest.mark.parametrize("alpha,channels", [(True, 4), (False, 3)])
def test_bucket_worker_retains_explicit_alpha_handling(tmp_path, alpha, channels):
    path = tmp_path / "rgba.png"
    Image.new("RGBA", (5, 7), (32, 64, 128, 91)).save(path)
    tensor, _ = ImageLoadingDataset([path], alpha=alpha)[0]
    assert tensor.shape == (channels, 7, 5)
    if alpha:
        assert (tensor[3] == 91).all()
