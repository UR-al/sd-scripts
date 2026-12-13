"""A corrupt image with a readable header must not discard its healthy batch neighbours."""
from types import SimpleNamespace

import pytest
import torch
from PIL import Image


@pytest.mark.parametrize("workers", [None, 0])
def test_git_skips_lazy_pixel_errors_before_running_the_batch(tmp_path, monkeypatch, workers):
    from finetune import make_captions_by_git as captions

    first, broken, last = (tmp_path / name for name in ("first.png", "broken.png", "last.png"))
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
    monkeypatch.setattr(captions, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(captions.train_util, "glob_images_pathlib", lambda *a: [first, broken, last])
    monkeypatch.setattr(captions.AutoProcessor, "from_pretrained", lambda *a: Processor())
    monkeypatch.setattr(captions.AutoModelForCausalLM, "from_pretrained", lambda *a: SimpleNamespace(to=lambda dev: model))
    args = captions.setup_parser().parse_args([str(tmp_path), "--batch_size", "2"])
    args.max_data_loader_n_workers = workers
    captions.main(args)
    assert first.with_suffix(".caption").read_text(encoding="utf-8") == "17\n"
    assert last.with_suffix(".caption").read_text(encoding="utf-8") == "93\n"
    assert not broken.with_suffix(".caption").exists()
