"""Public caption, metadata/cache discovery and dataset preview regressions."""
from dataclasses import asdict
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from library import train_util
from library.config_util import (DreamBoothDatasetParams, DreamBoothSubsetParams,
                                 FineTuningDatasetParams, FineTuningSubsetParams)
from library.strategy_anima import AnimaLatentsCachingStrategy
from library.strategy_base import LatentsCachingStrategy


@pytest.mark.parametrize("separator", [",", ";", " / "])
@pytest.mark.parametrize("canonical", [False, True])
def test_caption_rejoining_preserves_separator(tmp_path, separator, canonical):
    Image.new("RGB", (64, 64)).save(tmp_path / "a.png")
    subset = train_util.DreamBoothSubset(**asdict(DreamBoothSubsetParams(
        image_dir=str(tmp_path), shuffle_caption=True, caption_separator=separator, keep_tokens_separator="|||")))
    dataset = train_util.DreamBoothDataset(subsets=[subset], is_training_dataset=True,
                                         **asdict(DreamBoothDatasetParams(resolution=(64, 64))))
    process = dataset.process_caption_canonical if canonical else dataset.process_caption
    assert process(subset, "first ||| middle ||| last") == f"first{separator} middle{separator} last"


def make_finetuning(tmp_path, entries, jsonl=False, **subset_options):
    metadata = tmp_path / ("metadata.jsonl" if jsonl else "metadata.json")
    if jsonl:
        metadata.write_text("\n".join(json.dumps(dict(image_path=k, **v)) for k, v in entries.items()), encoding="utf-8")
    else:
        metadata.write_text(json.dumps(entries), encoding="utf-8")
    subset = train_util.FineTuningSubset(**asdict(FineTuningSubsetParams(
        image_dir=tmp_path.as_posix(), metadata_file=str(metadata), **subset_options)))
    return train_util.FineTuningDataset(subsets=[subset], **asdict(FineTuningDatasetParams(resolution=(64, 64))))


def test_finetuning_image_info_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(LatentsCachingStrategy, "_strategy", None)
    image = tmp_path / "a.png"
    Image.new("RGB", (64, 64)).save(image)
    dataset = make_finetuning(tmp_path, {"a.png": {"caption": "caption"}}, caption_dropout_rate=0.25)
    info = dataset.image_data["a.png"]
    assert Path(info.absolute_path) == image
    assert info.is_reg is False
    assert info.is_val is False
    assert info.caption_dropout_rate == 0.25


@pytest.mark.parametrize("absolute", [False, True])
def test_finetuning_reuses_resolved_disk_latents(tmp_path, monkeypatch, absolute):
    strategy = AnimaLatentsCachingStrategy(True, 1, False)
    monkeypatch.setattr(LatentsCachingStrategy, "_strategy", strategy)
    # Prefix collisions must keep the longer image's cache separate.
    entries = {}
    caches = {}
    for name in ("a", "a_long"):
        image = tmp_path / f"{name}.png"
        key = image.as_posix() if absolute else image.name
        cache = strategy.get_latents_npz_path(str(image), (64, 96))
        strategy.save_latents_to_disk(cache, torch.ones(16, 12, 8), [64, 96], [0, 0, 64, 96], key_reso_suffix="_12x8")
        entries[key] = {"caption": name}
        caches[key] = cache
    dataset = make_finetuning(tmp_path, entries, resolution=(64, 96))
    for info in dataset.image_data.values():
        assert info.latents_npz is None  # discovery must not bypass cache validation
    dataset.make_buckets()
    vae = TinyVAE()
    dataset.new_cache_latents(vae, cpu_accelerator())
    assert not vae.calls  # missing images are OK only when the normal validator accepts their caches
    for key, info in dataset.image_data.items():
        assert Path(info.latents_npz) == Path(caches[key])
        assert info.image_size == (64, 96)
        latents = strategy.load_latents_from_disk(info.latents_npz, (64, 96))[0]
        np.testing.assert_array_equal(latents, np.ones((16, 12, 8)))


class TinyVAE:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.calls = []

    def encode_pixels_to_latents(self, pixels):
        self.calls.append(tuple(pixels.shape))
        return torch.nn.functional.avg_pool2d(pixels, 8).repeat(1, 6, 1, 1)[:, :16]


def cpu_accelerator():
    return SimpleNamespace(num_processes=1, process_index=0, device=torch.device("cpu"))


@pytest.mark.parametrize("change", ["none", "flip", "alpha", "bucket", "variants", "source", "source_size", "jitter"])
def test_finetuning_discovery_runs_normal_cache_validation(tmp_path, monkeypatch, change):
    strategy = AnimaLatentsCachingStrategy(True, 1, False)
    monkeypatch.setattr(LatentsCachingStrategy, "_strategy", strategy)
    image = tmp_path / "a.png"
    Image.new("RGBA", (128, 128), (30, 60, 90, 100)).save(image)
    cache = strategy.get_latents_npz_path(str(image), (128, 128))
    strategy.save_latents_to_disk(cache, torch.ones(16, 8, 8), [128, 128], [0, 0, 128, 128],
                                 key_reso_suffix="_8x8", source_path=str(image))
    options = {}
    if change in ("flip", "alpha"):
        options["flip_aug" if change == "flip" else "alpha_mask"] = True
    if change == "bucket":
        options["resolution"] = (128, 128)
    if change == "variants":
        options["flip_aug"] = True
    if change == "jitter":
        options.update(resolution_jitter_resolutions=[64, 128], resolution_jitter_batch_sizes=[1, 1],
                       resolution_jitter_weights=[1., 1.])
    if change in ("source", "source_size"):
        old = image.stat()
        Image.new("RGBA", (160, 128) if change == "source_size" else (128, 128), (90, 60, 30, 100)).save(image)
        os.utime(image, ns=(old.st_atime_ns, old.st_mtime_ns + 5_000_000_000))
    dataset = make_finetuning(tmp_path, {"a.png": {"caption": "caption"}}, **options)
    if change == "variants":
        dataset.set_aug_variant_config(latents_aug_variants=2)
    info = dataset.image_data["a.png"]
    assert Path(info.absolute_path) == image
    assert info.latents_npz is None
    dataset.make_buckets()
    assert info.image_size == ((160, 128) if change == "source_size" else (128, 128))
    vae = TinyVAE()
    dataset.new_cache_latents(vae, cpu_accelerator())
    assert bool(vae.calls) == (change != "none")
    subset = dataset.subsets[0]
    for bucket in ([(64, 64), (128, 128)] if change == "jitter" else [info.bucket_reso]):
        assert strategy.is_disk_cached_latents_expected(
            bucket, info.latents_npz, subset.flip_aug, subset.alpha_mask,
            num_aug_variants=dataset.get_effective_aug_variant_count(subset),
            aug_config_hash=dataset.get_latent_aug_config_hash(subset))


def test_finetuning_missing_image_cannot_bypass_invalid_cache(tmp_path, monkeypatch):
    strategy = AnimaLatentsCachingStrategy(True, 1, False)
    monkeypatch.setattr(LatentsCachingStrategy, "_strategy", strategy)
    cache = strategy.get_latents_npz_path(str(tmp_path / "a.png"), (64, 64))
    strategy.save_latents_to_disk(cache, torch.ones(16, 8, 8), [64, 64], [0, 0, 64, 64], key_reso_suffix="_8x8")
    dataset = make_finetuning(tmp_path, {"a.png": {"caption": "caption"}}, flip_aug=True)
    dataset.make_buckets()
    with pytest.raises(FileNotFoundError):
        dataset.new_cache_latents(TinyVAE(), cpu_accelerator())


def test_finetuning_jsonl_dimensions_without_caching(tmp_path, monkeypatch):
    monkeypatch.setattr(LatentsCachingStrategy, "_strategy", None)
    dataset = make_finetuning(tmp_path, {"a.png": {"width": 128, "height": 192, "image_size": [1, 2]}}, jsonl=True)
    assert dataset.image_data["a.png"].image_size == (128, 192)


@pytest.mark.parametrize("img10_in_metadata", [False, True])
def test_finetuning_cache_name_must_match_exact_image_stem(tmp_path, monkeypatch, img10_in_metadata):
    strategy = AnimaLatentsCachingStrategy(True, 1, False)
    monkeypatch.setattr(LatentsCachingStrategy, "_strategy", strategy)
    for name, size in (("img1", (64, 64)), ("img10", (64, 96))):
        cache = strategy.get_latents_npz_path(str(tmp_path / f"{name}.png"), size)
        strategy.save_latents_to_disk(cache, torch.ones(16, size[1] // 8, size[0] // 8), list(size), [0, 0, *size])
    entries = {"img1.png": {"caption": "one"}}
    if img10_in_metadata:
        entries["img10.png"] = {"caption": "ten", "image_size": [64, 96]}
    dataset = make_finetuning(tmp_path, entries)
    assert dataset.image_data["img1.png"].image_size == (64, 64)


@pytest.mark.parametrize("conditioning,masked,expected", [(None, None, None), (None, 0.5, 191), (0.0, 0.5, 127)])
def test_debug_dataset_handles_optional_images(monkeypatch, conditioning, masked, expected):
    # cv2 is the UI boundary: collect displayed pixels and exit on Escape.
    shown = {}
    monkeypatch.setattr(train_util.cv2, "imshow", lambda title, image: shown.update({title: image}))
    monkeypatch.setattr(train_util.cv2, "waitKey", lambda: 27)
    monkeypatch.setattr(train_util.cv2, "destroyAllWindows", lambda: None)
    example = dict(latents=None, images=torch.zeros(1, 3, 8, 8), image_keys=["a"], captions=["caption"],
                   loss_weights=[1], original_sizes_hw=[(8, 8)], crop_top_lefts=[(0, 0)],
                   target_sizes_hw=[(8, 8)], flippeds=[False], conditioning_images=None, masked_images=None)
    for key, value in (("conditioning_images", conditioning), ("masked_images", masked)):
        if value is not None:
            example[key] = torch.full((1, 3, 8, 8), value)

    class Dataset:
        image_data = {"a": SimpleNamespace(image_size=(8, 8))}
        def __len__(self): return 1
        def __getitem__(self, index): return example
        def set_current_epoch(self, epoch): pass
        def set_current_step(self, step): pass

    # debug_dataset opens windows only on Windows; simulate that UI branch on Linux too.
    monkeypatch.setattr(train_util, "os", SimpleNamespace(name="nt"))
    train_util.debug_dataset(Dataset())
    assert "img" in shown
    if expected is None:
        assert "cond_img" not in shown
    else:
        assert np.all(shown["cond_img"] == expected)
