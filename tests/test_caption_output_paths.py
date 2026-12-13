"""Validate caption destinations before loading a model or writing a batch."""
import os

from PIL import Image
import pytest


@pytest.mark.parametrize("tool", ["git", "blip", "wd14"])
@pytest.mark.parametrize("problem", ["input", "hardlink", "same_stem"])
def test_caption_path_collision_preserves_every_file(tmp_path, monkeypatch, tool, problem):
    from finetune import make_captions, make_captions_by_git, tag_images_by_wd14_tagger
    from finetune.blip import blip
    from transformers import AutoProcessor

    def unexpected(*args, **kwargs):
        pytest.fail("Unsafe output should have been identified before loading any model")

    monkeypatch.setattr(blip, "blip_decoder", unexpected)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", unexpected)
    monkeypatch.setattr(tag_images_by_wd14_tagger, "hf_hub_download", unexpected)
    monkeypatch.chdir(tmp_path)
    module = {"git": make_captions_by_git, "blip": make_captions, "wd14": tag_images_by_wd14_tagger}[tool]
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (5, 7)).save(images / "early.jpg")
    src = images / "other.png"
    Image.new("RGB", (12, 9)).save(src)
    if problem == "hardlink":
        os.link(src, images / "early.txt")
    elif problem == "same_stem":
        Image.new("RGB", (7, 5)).save(images / "other.jpg")
    before = {p: p.read_bytes() for p in images.iterdir()}
    args = module.setup_parser().parse_args([str(images), "--caption_extension", ".png" if problem == "input" else ".txt"])
    with pytest.raises(ValueError, match="output"):
        module.main(args)
    assert before == {p: p.read_bytes() for p in images.iterdir()}


def test_wd_json_destination_cannot_be_an_input_image(tmp_path, monkeypatch):
    from finetune import tag_images_by_wd14_tagger as wd

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wd, "hf_hub_download", lambda **kw: pytest.fail("unsafe destination reached model download"))
    src = tmp_path / "sample.png"
    Image.new("RGB", (11, 8)).save(src)
    before = src.read_bytes()
    args = wd.setup_parser().parse_args([str(tmp_path), "--output_path", str(src)])
    with pytest.raises(ValueError, match="output"):
        wd.main(args)
    assert src.read_bytes() == before
