"""tools/routed_lokr_pack.py: independent LoKr/LoRA + DoRA files packed into one routed-lokr file.

The packed file, read with the routed formula (V = W0 + dW_S + sum c dW_e, m = dora_scale + sum c delta_e,
W' = V m / (||V||_row + eps)), must give each input's LyCORIS training merge when its expert is chosen alone, the
base weight when nothing is chosen, and zero change for an expert whose input lacks the module.  The reference here
reads the input tensors directly in fp64 (no packer or trainer code).

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_routed_lokr_pack.py
"""
from __future__ import annotations

import importlib
import json
import os
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS32 = torch.finfo(torch.float32).eps


@pytest.fixture()
def pack_mod(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        sys.modules.pop("routed_lokr_pack", None)
        yield importlib.import_module("routed_lokr_pack")
    finally:
        sys.path.remove(os.path.join(ROOT, "tools"))


def _base(tmp_path):
    g = torch.Generator().manual_seed(0)
    sd = {
        "net.blocks.0.mlp.layer1.weight": torch.randn(8, 12, generator=g).to(torch.bfloat16),
        "net.blocks.0.mlp.layer2.weight": torch.randn(12, 8, generator=g).to(torch.bfloat16),
        "net.blocks.0.mlp.layer2.bias": torch.randn(12, generator=g),
    }
    sd["net.blocks.0.mlp.layer1.weight"][3].zero_()          # a row with ||W0|| = 0 (adaLN-like)
    path = str(tmp_path / "base.safetensors")
    save_file(sd, path)
    return path, {k: v.to(torch.float64) for k, v in sd.items()}


def _lokr(seed, out_dim, in_dim, *, low_rank_w2=False, negative_rows=(), dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    w1 = torch.randn(2, 2, generator=g) * 0.3
    parts = {"lokr_w1": w1, "alpha": torch.tensor(4.0)}
    if low_rank_w2:
        parts["lokr_w2_a"] = torch.randn(out_dim // 2, 2, generator=g) * 0.2
        parts["lokr_w2_b"] = torch.randn(2, in_dim // 2, generator=g) * 0.2
    else:
        parts["lokr_w2"] = torch.randn(out_dim // 2, in_dim // 2, generator=g) * 0.2
    m = torch.rand(out_dim, 1, generator=g) + 0.5
    for r in negative_rows:
        m[r] = -0.01 * (r + 1)                                 # trained magnitudes can go below zero
    parts["dora_scale"] = m
    return {k: v.to(dtype) for k, v in parts.items()}


def _save_lora(tmp_path, name, modules, meta=None):
    sd = {f"{m}.{s}": t for m, parts in modules.items() for s, t in parts.items()}
    path = str(tmp_path / name)
    save_file(sd, path, metadata=meta or {})
    return path


L1, L2 = "lora_unet_blocks_0_mlp_layer1", "lora_unet_blocks_0_mlp_layer2"
K1, K2 = "net.blocks.0.mlp.layer1.weight", "net.blocks.0.mlp.layer2.weight"


def _src_delta(parts):
    p = {k: v.to(torch.float64) for k, v in parts.items()}
    if "lokr_w2" in p:
        w2, scale = p["lokr_w2"], 1.0
    else:
        w2, scale = p["lokr_w2_a"] @ p["lokr_w2_b"], float(p["alpha"]) / p["lokr_w2_b"].shape[0]
    return torch.kron(p["lokr_w1"], w2) * scale, p["dora_scale"]


def _lycoris(w0, d, m):
    v = w0 + d
    return v * (m / (torch.linalg.vector_norm(v, dim=1, keepdim=True) + EPS32))


def _packed_delta(sd, prefix):
    p = {k[len(prefix) + 1:]: v.to(torch.float64) for k, v in sd.items() if k.startswith(prefix + ".")}
    w1 = p["lokr_w1"] if "lokr_w1" in p else p["lokr_w1_a"] @ p["lokr_w1_b"]
    if "lokr_w2" in p:
        w2, rank = p["lokr_w2"], None
    else:
        w2, rank = p["lokr_w2_a"] @ p["lokr_w2_b"], p["lokr_w2_b"].shape[0]
    scale = 1.0 if rank is None else float(p["alpha"]) / rank
    return torch.kron(w1, w2) * scale


def _routed(sd, module, w0, weights):
    v = w0 + _packed_delta(sd, f"{module}.shared")
    m = sd[f"{module}.dora_scale"].to(torch.float64)
    for e, c in weights:
        v = v + c * _packed_delta(sd, f"{module}.experts.{e}")
        m = m + c * sd[f"{module}.expert_dora_delta"][e].to(torch.float64)
    return v * (m / (torch.linalg.vector_norm(v, dim=1, keepdim=True) + EPS32))


def _load(path):
    with safe_open(path, framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()


def _inputs(tmp_path):
    a = {L1: _lokr(1, 8, 12, negative_rows=(1, 5)), L2: _lokr(2, 12, 8, low_rank_w2=True)}
    b = {L1: _lokr(3, 8, 12, dtype=torch.float16)}                  # fp16 file without layer2
    pa = _save_lora(tmp_path, "a.safetensors", a, {"ss_tag_frequency": json.dumps({"x": {"@a": 3}}),
                                                   "ss_epoch": "10", "modelspec.architecture": "anima-preview/lora"})
    pb = _save_lora(tmp_path, "b.safetensors", b)
    return a, b, pa, pb


def test_single_expert_is_the_input_lycoris_merge_and_none_is_base(tmp_path, pack_mod):
    base_path, base = _base(tmp_path)
    a, b, pa, pb = _inputs(tmp_path)
    out = str(tmp_path / "packed.safetensors")
    summary = pack_mod.main(["--base", base_path, "--add", pa, "@a", "A", "--add", pb, "@b", "--out", out])
    assert summary["modules"] == 2 and [e["modules"] for e in summary["experts"]] == [2, 1]
    assert [e["magnitude_rows_below_1e-6"] for e in summary["experts"]] == [2, 0]    # rows 1 and 5 of input a
    sd, meta = _load(out)
    for module, key in ((L1, K1), (L2, K2)):
        w0 = base[key]
        for e, src in enumerate((a, b)):
            got = _routed(sd, module, w0, [(e, 1.0)])
            if module in src:
                d, m = _src_delta(src[module])
                want = _lycoris(w0, d, m)
            else:
                want = _lycoris(w0, torch.zeros_like(w0), torch.linalg.vector_norm(w0.float(), dim=1, keepdim=True).double())
            torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(_routed(sd, module, w0, []), w0, rtol=0, atol=1e-6)
    # magnitudes below zero survive the packing (sign flips as trained)
    m_a = a[L1]["dora_scale"].double()
    m_packed = sd[f"{L1}.dora_scale"].double() + sd[f"{L1}.expert_dora_delta"][0].double()
    assert bool((m_packed[1] < 0) & (m_packed[5] < 0))
    torch.testing.assert_close(m_packed, m_a, rtol=0, atol=1e-6)
    # a 50/50 blend is the routed formula on the averaged delta and magnitude
    d_a, m_a = _src_delta(a[L1])
    d_b, m_b = _src_delta(b[L1])
    torch.testing.assert_close(_routed(sd, L1, base[K1], [(0, 0.5), (1, 0.5)]),
                               _lycoris(base[K1], 0.5 * d_a + 0.5 * d_b, 0.5 * m_a + 0.5 * m_b), rtol=1e-6, atol=1e-7)


def test_metadata_routing_table(tmp_path, pack_mod):
    base_path, _ = _base(tmp_path)
    _a, _b, pa, pb = _inputs(tmp_path)
    out = str(tmp_path / "packed.safetensors")
    pack_mod.main(["--base", base_path, "--add", pa, "@a", "A", "--add", pb, "@b", "--out", out, "--artist", "duo"])
    sd, meta = _load(out)
    assert meta["ss_saved_format"] == "routed-lokr-native" and meta["ss_lycoris_algo"] == "routed-lokr"
    cfg = json.loads(meta["ss_routed_lokr"])
    assert cfg["version"] == 1 and cfg["triggers"] == ["@a", "@b"] and cfg["artist"] == "duo"
    assert cfg["strip_trigger"] is False and cfg["dora_mode"] == "per_expert" and cfg["dora_formula"] == "lycoris"
    assert [k["label"] for k in cfg["knots"]] == ["A", "b"] and cfg["packed"] is True
    assert [p["file"] for p in cfg["packed_from"]] == ["a.safetensors", "b.safetensors"]
    assert meta["modelspec.architecture"] == "anima-preview/lora"
    assert cfg["unmatched_policy"] == "shared_only"
    assert json.loads(meta["ss_tag_frequency"]) == {"packed": {"@a": 1, "@b": 1}}     # pickers read '@' tags here
    assert tuple(sd[f"{L1}.expert_dora_delta"].shape) == (2, 8, 1) and sd[f"{L1}.dora_scale"].dtype == torch.float32
    assert sd[f"{L1}.experts.1.lokr_w1"].dtype == torch.float16             # inputs are copied, not converted
    assert torch.equal(sd[f"{L1}.experts.0.lokr_w2"], _a[L1]["lokr_w2"])
    out2 = str(tmp_path / "strip.safetensors")
    pack_mod.main(["--base", base_path, "--add", pa, "@a", "--out", out2, "--strip-trigger"])
    assert json.loads(_load(out2)[1]["ss_routed_lokr"])["strip_trigger"] is True


def test_unbalanced_factorization_markers_are_skipped(tmp_path, pack_mod):
    base_path, base = _base(tmp_path)
    parts = _lokr(9, 8, 12)
    parts["lokr_factor"] = torch.tensor(4, dtype=torch.int64)
    parts["lokr_unbalanced"] = torch.tensor(1, dtype=torch.int64)
    p = _save_lora(tmp_path, "unbal.safetensors", {L1: parts})
    out = str(tmp_path / "u.safetensors")
    pack_mod.main(["--base", base_path, "--add", p, "@u", "--out", out])
    sd, _meta = _load(out)
    assert not any(k.endswith(("lokr_factor", "lokr_unbalanced")) for k in sd)
    d, m = _src_delta(parts)
    torch.testing.assert_close(_routed(sd, L1, base[K1], [(0, 1.0)]), _lycoris(base[K1], d, m), rtol=1e-6, atol=1e-7)


def test_a_packed_file_is_not_an_append_parent(tmp_path, pack_mod):
    base_path, _ = _base(tmp_path)
    _a, _b, pa, _pb = _inputs(tmp_path)
    out = str(tmp_path / "packed.safetensors")
    pack_mod.main(["--base", base_path, "--add", pa, "@a", "--out", out])
    sys.path.insert(0, ROOT)
    from library import routed_lokr_append
    with pytest.raises(ValueError, match="packed file"):
        routed_lokr_append.read_routed_metadata(out)


def test_refuses_overwrite_and_bad_inputs(tmp_path, pack_mod):
    base_path, _ = _base(tmp_path)
    _a, _b, pa, pb = _inputs(tmp_path)
    out = str(tmp_path / "packed.safetensors")
    pack_mod.main(["--base", base_path, "--add", pa, "@a", "--out", out])
    with pytest.raises(FileExistsError):
        pack_mod.main(["--base", base_path, "--add", pa, "@a", "--out", out])
    with pytest.raises(ValueError, match="distinct"):
        pack_mod.main(["--base", base_path, "--add", pa, "@a", "--add", pb, "@a", "--out", str(tmp_path / "x.safetensors")])
    with pytest.raises(ValueError, match="already a routed-lokr"):
        pack_mod.main(["--base", base_path, "--add", out, "@z", "--out", str(tmp_path / "y.safetensors")])
    no_dora = {L1: {k: v for k, v in _lokr(5, 8, 12).items() if k != "dora_scale"}}
    p = _save_lora(tmp_path, "nodora.safetensors", no_dora)
    with pytest.raises(ValueError, match="no dora_scale"):
        pack_mod.main(["--base", base_path, "--add", p, "@n", "--out", str(tmp_path / "n.safetensors")])
    input_axis = {L1: dict(_lokr(6, 8, 12), dora_scale=torch.ones(1, 12))}
    p = _save_lora(tmp_path, "inaxis.safetensors", input_axis)
    with pytest.raises(ValueError, match="output axis"):
        pack_mod.main(["--base", base_path, "--add", p, "@i", "--out", str(tmp_path / "i.safetensors")])
    te = {"lora_te_layers_0_mlp": _lokr(7, 8, 12)}
    p = _save_lora(tmp_path, "te.safetensors", te)
    with pytest.raises(ValueError, match="text-encoder"):
        pack_mod.main(["--base", base_path, "--add", p, "@t", "--out", str(tmp_path / "t.safetensors")])
    wrong = {L1: _lokr(8, 12, 8)}                                          # transposed: does not fit the base
    p = _save_lora(tmp_path, "wrong.safetensors", wrong)
    with pytest.raises(ValueError, match="the base weight is"):
        pack_mod.main(["--base", base_path, "--add", p, "@w", "--out", str(tmp_path / "w.safetensors")])
    with pytest.raises(ValueError, match="must differ"):
        pack_mod.main(["--base", base_path, "--add", pa, "@a", "--out", pa])
