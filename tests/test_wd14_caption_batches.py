"""Exercise WD14's file and batch handling without external models or downloads."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest


def setup_tagger(tmp_path, monkeypatch, *, mapped=False, fixed=0):
    from finetune import tag_images_by_wd14_tagger as wd

    root = tmp_path / "test_model"
    model = root / "mapped" if mapped else root
    model.mkdir(parents=True)
    (model / ("model_optimized.onnx" if mapped else "model.onnx")).touch()
    if mapped:
        mapping = {0: {"tag": "red", "category": "General"}, 1: {"tag": "untouched", "category": "General"},
                   2: {"tag": "blue", "category": "Character"}}
        (model / "tag_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
    else:
        (model / "selected_tags.csv").write_text(
            "tag_id,name,category,count\n0,a,9,0\n1,b,9,0\n2,c,9,0\n3,d,9,0\n"
            "4,red,0,0\n5,untouched,0,0\n6,blue,4,0\n", encoding="utf-8",
        )

    images = tmp_path / "images"
    images.mkdir()
    calls = []

    # Emulate the shape contract of the optional ONNX Runtime plugin.
    ns = SimpleNamespace
    batch = ns(dim_value=fixed)
    node = ns(name="pixels", type=ns(tensor_type=ns(shape=ns(dim=[batch]))))
    monkeypatch.setitem(sys.modules, "onnx", ns(load=lambda _: ns(graph=ns(input=[node]))))

    def run(_, inputs):
        array = inputs["pixels"]
        assert len(array) and (not fixed or len(array) == fixed)
        assert array.dtype == np.float32
        assert array.shape[1:] == ((3, 448, 448) if mapped else (448, 448, 3))
        calls.append(len(array))
        scores = [4, 3, 2] if mapped else [0, 0, 0, 0, .9, .8, .7]
        return [np.tile(np.asarray(scores, dtype=np.float32), (len(array), 1))]

    monkeypatch.setitem(sys.modules, "onnxruntime", ns(
        get_available_providers=lambda: ["CPUExecutionProvider"], InferenceSession=lambda *a, **kw: ns(run=run),
    ))
    cli = [str(images), "--onnx", "--model_dir", str(tmp_path), "--repo_id", "test/model" + ("/mapped" if mapped else ""),
           "--batch_size", "2"]
    for key in ("general", "character", "copyright", "meta", "model", "artist"):
        cli.extend([f"--{key}_threshold", "0.5"])

    def invoke(*extra):
        wd.main(wd.setup_parser().parse_args([*cli, *extra]))

    return images, calls, invoke


@pytest.mark.parametrize("workers", [None, 0])
@pytest.mark.parametrize("fixed", [0, 2])
def test_mixed_or_empty_wd_batches_preserve_good_inputs(tmp_path, monkeypatch, workers, fixed):
    paths, calls, invoke = setup_tagger(tmp_path, monkeypatch, fixed=fixed)
    for name in ("00", "01", "03"):
        (paths / f"{name}.png").write_bytes(b"bad header")
    for name in ("02", "04"):
        Image.new("RGB", (18, 9), "red").save(paths / f"{name}.png")
    output = tmp_path / "result.json"
    args = [] if workers is None else ["--max_data_loader_n_workers", str(workers)]
    invoke("--output_path", str(output), *args)
    assert calls == [fixed or 1, fixed or 1]
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert {Path(k).stem: v for k, v in saved.items()} == {
        name: {"tags": "red, untouched, blue", "image_size": [18, 9]} for name in ("02", "04")
    }
    assert not list(paths.glob("*.txt"))


@pytest.mark.parametrize("mapped", [False, True])
def test_wd_replacements_leave_unmatched_tags_alone(tmp_path, monkeypatch, mapped):
    paths, _, invoke = setup_tagger(tmp_path, monkeypatch, mapped=mapped)
    Image.new("RGB", (19, 17), "blue").save(paths / "그림.png")
    invoke("--tag_replacement", r"red,warm\,tone;blue,cool\;tone", "--caption_separator", " | ")
    assert (paths / "그림.txt").read_text(encoding="utf-8") == "warm,tone | untouched | cool;tone\n"


def test_invalid_wd_replacement_does_not_write(tmp_path, monkeypatch):
    paths, calls, invoke = setup_tagger(tmp_path, monkeypatch)
    Image.new("RGB", (16, 16), "red").save(paths / "plain.png")
    with pytest.raises(ValueError, match="tag_replacement"):
        invoke("--tag_replacement", "red,orange,blue")
    assert not calls and not list(paths.glob("*.txt"))


def test_wd_can_append_to_existing_sidecars_and_export_shared_stems_to_json(tmp_path, monkeypatch):
    paths, _, invoke = setup_tagger(tmp_path, monkeypatch)
    Image.new("RGB", (20, 10), "red").save(paths / "a.png")
    existing = paths / "a.en.txt"
    existing.write_text("kept, red\n", encoding="utf-8")
    invoke("--append_tags", "--caption_extension", ".en.txt")
    assert existing.read_text(encoding="utf-8") == "kept, red, untouched, blue\n"

    # Aggregate output is keyed by the full image path and can represent both images.
    Image.new("RGB", (10, 20), "green").save(paths / "a.jpg")
    output = tmp_path / "result.json"
    output.write_text("{}", encoding="utf-8")
    invoke("--output_path", str(output))
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert {Path(k).suffix: v["image_size"] for k, v in saved.items()} == {".png": [20, 10], ".jpg": [10, 20]}
    assert existing.read_text(encoding="utf-8") == "kept, red, untouched, blue\n"
