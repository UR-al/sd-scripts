"""Disk cache speed controls, rollback on failure, and integration with the legacy bucket tool."""
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from library import cache_utils, strategy_sd, train_util


@pytest.mark.parametrize("policy,expected", [
    ("auto", (ZIP_DEFLATED, ZIP_STORED)), ("store", (ZIP_STORED, ZIP_STORED)),
    ("deflate", (ZIP_DEFLATED, ZIP_DEFLATED)),
])
def test_npz_compression_from_trainer_roundtrips_bf16(tmp_path, monkeypatch, policy, expected):
    import train_network
    monkeypatch.setattr(cache_utils, "_npz_compression", "auto")
    args = train_network.setup_parser().parse_args(["--cache_npz_compression", policy])
    train_util.prepare_dataset_args(args, True)
    path = tmp_path / "cache.npz"
    data = torch.arange(32).bfloat16()
    for compress, method in zip((True, False), expected):
        cache_utils.save_npz(path, {"latents": data}, cache_dtype="bf16", compress=compress)
        with ZipFile(path) as archive:
            assert all(item.compress_type == method for item in archive.infolist())
        np.testing.assert_array_equal(cache_utils.load_npz(path)["latents"], data.float().numpy())
    train_util.prepare_dataset_args(train_network.setup_parser().parse_args([]), True)
    assert cache_utils._npz_compression == "auto"


def test_write_failure_leaves_previous_archive_intact(tmp_path, monkeypatch):
    path = tmp_path / "cache.npz"
    cache_utils.save_npz(path, {"latents": np.arange(3)})
    before = path.read_bytes()
    def interrupted(stream, **_):
        stream.write(b"partial file")
        raise OSError("simulated write failure")
    monkeypatch.setattr(np, "savez_compressed", interrupted)
    monkeypatch.setattr(np, "savez", interrupted)
    with pytest.raises(OSError, match="simulated"):
        cache_utils.save_npz(path, {"latents": np.arange(9)})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


class TinyVAE(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.calls = 0

    def encode(self, images):
        self.calls += 1
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: images[:, :, ::8, ::8]))


@pytest.mark.parametrize("workers", [None, 0])
def test_bucket_tool_cache_and_skip_preserve_alpha_and_flip(tmp_path, monkeypatch, workers):
    from finetune import prepare_buckets_latents as tool
    vae = TinyVAE()
    monkeypatch.setattr(tool.model_util, "load_vae", lambda *a: vae)
    monkeypatch.setattr(tool, "DEVICE", torch.device("cpu"))
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[:, :32, [0, 3]] = 255
    Image.fromarray(rgba).save(tmp_path / "tile.png")
    (tmp_path / "corrupt.png").write_bytes(b"invalid")
    meta = tmp_path / "input.json"
    meta.write_text("{}")
    args = tool.setup_parser().parse_args([str(tmp_path), str(meta), str(tmp_path / "out.json"), "no-model",
                                          "--alpha_mask", "--flip_aug", "--skip_existing", "--max_resolution=64,64",
                                          "--min_bucket_reso=64", "--max_bucket_reso=64", "--bucket_reso_steps=32"])
    args.max_data_loader_n_workers = workers
    tool.main(args)
    path = tmp_path / "tile.npz"
    assert path.is_file() and vae.calls == 2
    strategy = strategy_sd.SdSdxlLatentsCachingStrategy(True, True, 1, False)
    assert strategy.is_disk_cached_latents_expected((64, 64), str(path), True, True)
    latents, _, _, flipped, mask, _ = strategy.load_latents_from_disk(str(path), (64, 64))
    np.testing.assert_array_equal(mask, rgba[:, :, 3] / 255.0)
    np.testing.assert_array_equal(flipped, latents[:, :, ::-1])
    tool.main(args)
    assert vae.calls == 2


def test_preloaded_rgb_has_opaque_mask_and_valid_latents(tmp_path):
    info = train_util.ImageInfo("rgb", 1, "", False, False, str(tmp_path / "unused.png"))
    info.image = Image.new("RGB", (32, 32), (32, 64, 96))
    info.bucket_reso = info.resized_size = (32, 32)
    train_util.cache_batch_latents(TinyVAE(), False, [info], False, True, False)
    assert info.latents.shape == (3, 4, 4)
    assert info.alpha_mask.shape == (32, 32) and float(info.alpha_mask.min()) == 1
