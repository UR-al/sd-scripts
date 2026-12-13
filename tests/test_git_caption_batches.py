"""A corrupt image with a readable header must not discard its healthy batch neighbours."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image


def test_caption_help_does_not_require_model_or_trainer_packages():
    """Spawned image workers reimport the CLI before they start reading pixels."""
    probe = """
import runpy, sys
for package in ('accelerate', 'transformers', 'timm', 'tensorflow', 'onnxruntime'):
    sys.modules[package] = None
for name in ('make_captions_by_git', 'make_captions', 'tag_images_by_wd14_tagger',
             'merge_captions_to_metadata', 'merge_dd_tags_to_metadata'):
    sys.argv = [name + '.py', '--help']
    try:
        runpy.run_module('finetune.' + name, run_name='__main__')
    except SystemExit as e:
        if e.code != 0:
            raise
    else:
        raise AssertionError(name)
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe], env=env, cwd=Path(__file__).resolve().parents[1],
        capture_output=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "--max_data_loader_n_workers" in result.stdout


@pytest.mark.parametrize("workers", [None, 0])
def test_git_skips_lazy_pixel_errors_before_running_the_batch(tmp_path, monkeypatch, workers):
    from finetune import make_captions_by_git as captions
    from transformers import AutoModelForCausalLM, AutoProcessor

    first, broken, last = (tmp_path / name for name in ("01 first.png", "02 broken.png", "03 last.png"))
    for path, value in ((first, 17), (last, 93)):
        Image.new("RGB", (29, 23), (value, 0, 0)).save(path)
    # Keep the IHDR chunk and the start of IDAT. Only the pixel read fails.
    data = first.read_bytes()
    broken.write_bytes(data[:data.index(b"IDAT") + 7])
    with Image.open(broken) as header:
        assert header.size == (29, 23)
        with pytest.raises(OSError):
            header.load()

    class Processor:
        def __call__(self, images, return_tensors):
            values = [im.getpixel((0, 0))[0] if isinstance(im, Image.Image) else im[0, 0, 0].item() for im in images]
            assert values == [17, 93]
            return SimpleNamespace(to=lambda device: SimpleNamespace(pixel_values=values))

        def batch_decode(self, ids, skip_special_tokens):
            return [str(i) for i in ids]

    model = SimpleNamespace(generate=lambda pixel_values, max_length: pixel_values)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a: Processor())
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a: SimpleNamespace(to=lambda dev: model))
    args = captions.setup_parser().parse_args([str(tmp_path), "--batch_size", "2"])
    args.max_data_loader_n_workers = workers
    captions.main(args)
    assert first.with_suffix(".caption").read_text(encoding="utf-8") == "17\n"
    assert last.with_suffix(".caption").read_text(encoding="utf-8") == "93\n"
    assert not broken.with_suffix(".caption").exists()
