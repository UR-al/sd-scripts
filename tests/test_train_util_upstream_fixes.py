"""Public caption, metadata/cache discovery and dataset preview regressions."""
from dataclasses import asdict
import json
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


def make_finetuning(tmp_path, entries, jsonl=False):
    metadata = tmp_path / ("metadata.jsonl" if jsonl else "metadata.json")
    if jsonl:
        metadata.write_text("\n".join(json.dumps(dict(image_path=k, **v)) for k, v in entries.items()), encoding="utf-8")
    else:
        metadata.write_text(json.dumps(entries), encoding="utf-8")
    subset = train_util.FineTuningSubset(**asdict(FineTuningSubsetParams(
        image_dir=tmp_path.as_posix(), metadata_file=str(metadata))))
    return train_util.FineTuningDataset(subsets=[subset], **asdict(FineTuningDatasetParams(resolution=(64, 64))))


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
        strategy.save_latents_to_disk(cache, torch.ones(16, 12, 8), [64, 96], [0, 0, 64, 96])
        entries[key] = {"caption": name}
        caches[key] = cache
    dataset = make_finetuning(tmp_path, entries)
    for key, info in dataset.image_data.items():
        assert Path(info.latents_npz) == Path(caches[key])
        assert info.image_size == (64, 96)
        latents = strategy.load_latents_from_disk(info.latents_npz, (64, 96))[0]
        np.testing.assert_array_equal(latents, np.ones((16, 12, 8)))


def test_finetuning_jsonl_dimensions_without_caching(tmp_path, monkeypatch):
    monkeypatch.setattr(LatentsCachingStrategy, "_strategy", None)
    dataset = make_finetuning(tmp_path, {"a.png": {"width": 128, "height": 192, "image_size": [1, 2]}}, jsonl=True)
    assert dataset.image_data["a.png"].image_size == (128, 192)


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
