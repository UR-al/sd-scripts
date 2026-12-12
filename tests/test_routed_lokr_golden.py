"""The routed-lokr golden fixture (tests/golden/routed_lokr, tools/make_routed_golden.py) stays true.

1. expected.safetensors equals an independent fp64 evaluation of the formula in golden.json from the raw tensors of
   routed.safetensors + base.safetensors (no trainer code), so a loader comparing against it compares against the formula.
2. Regenerating with the current trainer gives the same files' tensors (the trainer did not drift from the fixture).

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_routed_lokr_golden.py
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from library import routed_lokr

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "routed_lokr")


def _factor(sd, prefix, which):
    if f"{prefix}.lokr_{which}" in sd:
        return sd[f"{prefix}.lokr_{which}"].double(), None
    a, b = sd[f"{prefix}.lokr_{which}_a"].double(), sd[f"{prefix}.lokr_{which}_b"].double()
    return a @ b, a.shape[1]


def _delta(sd, prefix):
    w1, r1 = _factor(sd, prefix, "w1")
    w2, r2 = _factor(sd, prefix, "w2")
    rank = r2 or r1
    scale = 1.0 if rank is None else float(sd[f"{prefix}.alpha"]) / rank
    return torch.kron(w1, w2) * scale


def _reference(routed, base, lora_name, base_key, expert, strength, eps):
    w0 = base[base_key].double()
    v = w0 + _delta(routed, f"{lora_name}.shared")
    m = routed[f"{lora_name}.dora_scale"].double()
    if expert >= 0:
        v = v + _delta(routed, f"{lora_name}.experts.{expert}")
        m = m + routed[f"{lora_name}.expert_dora_delta"][expert].double()
    w1 = v * (m / (torch.linalg.vector_norm(v, dim=1, keepdim=True) + eps))
    return w0 + strength * (w1 - w0)


def test_expected_matches_the_documented_formula():
    meta = json.load(open(os.path.join(GOLDEN, "golden.json"), encoding="utf-8"))
    routed = load_file(os.path.join(GOLDEN, "routed.safetensors"))
    base = load_file(os.path.join(GOLDEN, "base.safetensors"))
    expected = load_file(os.path.join(GOLDEN, "expected.safetensors"))
    with safe_open(os.path.join(GOLDEN, "routed.safetensors"), framework="pt", device="cpu") as f:
        rc = json.loads(f.metadata()[routed_lokr.METADATA_CONFIG_KEY])
    assert rc["triggers"] == meta["triggers"]
    assert len(expected) == len(meta["cases"]) * len(meta["layers"])
    for case in meta["cases"]:
        for name, layer in meta["layers"].items():
            ref = _reference(routed, base, name, layer["base_key"], case["expert"], case["strength"], meta["eps"])
            got = expected[f"{case['id']}/{name}"]
            assert got.dtype == torch.float64 and tuple(got.shape) == tuple(layer["shape"])
            assert torch.allclose(got, ref, rtol=1e-10, atol=1e-12), (case["id"], name)
            if case["strength"] == 0.0:
                assert torch.equal(got, base[layer["base_key"]].double())


def test_regenerating_with_the_current_trainer_gives_the_same_fixture(tmp_path):
    import importlib.util

    path = os.path.join(os.path.dirname(GOLDEN), "..", "..", "tools", "make_routed_golden.py")
    spec = importlib.util.spec_from_file_location("make_routed_golden", os.path.abspath(path))
    tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools)
    try:
        tools.main(str(tmp_path))
    finally:
        from library import lycoris_algo_fixes as laf

        routed_lokr.set_active_config(None)
        laf.clear_route_experts()
    for name in ("base.safetensors", "expected.safetensors"):
        a = load_file(os.path.join(GOLDEN, name))
        b = load_file(str(tmp_path / name))
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), name
    a = load_file(os.path.join(GOLDEN, "routed.safetensors"))
    b = load_file(str(tmp_path / "routed.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
