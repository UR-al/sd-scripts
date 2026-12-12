"""Validate every export destination before writing any of the outputs."""
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import routed_lokr_export as export


@pytest.mark.parametrize("fn", [export.export_bake_point, export.export_slider_bundle])
@pytest.mark.parametrize("name", ["base", "adapter", "out"])
def test_report_cannot_overwrite_inputs_or_output_even_if_overwriting(tmp_path, fn, name):
    paths = {key: tmp_path / f"{key}.safetensors" for key in ("base", "adapter", "out")}
    for key, value in paths.items():
        value.write_bytes(key.encode())
    with pytest.raises(ValueError, match="report"):
        fn(*(str(paths[key]) for key in ("adapter", "base", "out")), report_path=str(paths[name]), overwrite=True)
    assert all(path.read_bytes() == key.encode() for key, path in paths.items())


def test_existing_report_is_protected_by_default(tmp_path):
    report = tmp_path / "report.json"
    report.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="report"):
        export.export_bake_point("adapter", "base", str(tmp_path / "out.safetensors"), report_path=str(report))
    assert report.read_bytes() == b"keep"


def test_unpack_checks_all_targets_before_creating_the_first(tmp_path):
    bundle = tmp_path / "trial.slider.safetensors"
    save_file({"anchor.a": torch.ones(2), "diff_1.a": torch.zeros(2)}, bundle)
    (tmp_path / "trial_diff_1.safetensors").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        export.export_bundle_components(str(bundle), str(tmp_path))
    assert not (tmp_path / "trial_anchor.safetensors").exists()


def test_component_paths_cannot_replace_an_input(tmp_path):
    with pytest.raises(ValueError, match="component"):
        export._component_paths(str(tmp_path / "trial.slider.safetensors"), str(tmp_path),
                                ["anchor", "diff_1"], True, [str(tmp_path / "trial_anchor.safetensors")])


def test_invalid_quantile_is_rejected_before_reading_weights(tmp_path):
    for value in (1.5, -0.1, float("nan")):
        with pytest.raises(ValueError, match="clamp_quantile"):
            export.export_slider_bundle("adapter", "base", str(tmp_path / "out.safetensors"), clamp_quantile=value)
