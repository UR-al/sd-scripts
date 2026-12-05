"""Golden fixture for routed-lokr loaders: a tiny routed file written by the real trainer save path, its base weights,
and the merged weights the trainer's own formula gives for single-expert / shared-only / strength cases.

A loader (e.g. the ComfyUI pack's AIStudioRoutedLora) loads routed.safetensors on top of base.safetensors and must
reproduce expected.safetensors for each case in golden.json. The file is an append-mode file (parent @a, @b + appended
@c, library/routed_lokr_append.py), so it also carries ss_routed_parent and mixed fp16 / fp32 tensors like a real one.

Trainer formula per adapted Linear (library/routed_lokr.py _rebuild_routed_lokr), e = chosen expert (-1 = none):
  V = W0 + dW_S + dW_e,  m = m_S + delta_m_e,  W' = V * m / (||V||_row + eps),  W = W0 + s * (W' - W0)
  eps = torch.finfo(torch.float32).eps, computed in fp64 here; dW from the saved LoKr factors (fp16 in the file).

Run (CPU, from the repo root):
  CUDA_VISIBLE_DEVICES=-1 ..\\sd_scripts\\venv_t214\\Scripts\\python.exe -B tools\\make_routed_golden.py
Writes tests/golden/routed_lokr/{base,routed,expected}.safetensors + golden.json (deterministic: fixed seeds, CPU).
tests/test_routed_lokr_golden.py checks that the trainer still produces expected.safetensors.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile

if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
    raise SystemExit("CPU only: set CUDA_VISIBLE_DEVICES=-1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from library import lycoris_algo_fixes as laf, lycoris_fast, routed_lokr  # noqa: E402
from tests.test_lycoris_algo_fixes import make_model  # noqa: E402
from tests.test_routed_lokr import make_routed_net, perturb_routed_network  # noqa: E402

OUT_DIR = os.path.join(ROOT, "tests", "golden", "routed_lokr")
LOG = logging.getLogger("make_routed_golden")

# (case id, expert id, strength, what a loader call means)
CASES = [
    ("expert0_s1", 0, 1.0, "trigger '@a' (weight 1.0), shared strength 1, strength 1"),
    ("expert1_s1", 1, 1.0, "trigger '@b' (weight 1.0), shared strength 1, strength 1"),
    ("expert2_s1", 2, 1.0, "trigger '@c' (the appended expert, weight 1.0), shared strength 1, strength 1"),
    ("shared_only_s1", -1, 1.0, "no trigger / shared only: shared strength 1, no expert, strength 1"),
    ("expert0_s0.5", 0, 0.5, "trigger '@a' (weight 1.0), shared strength 1, strength 0.5"),
    ("expert2_s-0.5", 2, -0.5, "trigger '@c' (weight 1.0), shared strength 1, strength -0.5"),
    ("expert1_s0", 1, 0.0, "strength 0: W = W0 exactly"),
]


def build(**kw):
    model = make_model(seed=0, dtype=torch.float32)  # bf16-representable values stored as fp32
    return make_routed_net(model, **kw), model


def base_key(lora_name: str) -> str:
    # lora_unet_blocks_0_mlp1 -> blocks.0.mlp1.weight (toy model: names have no other underscores)
    parts = lora_name[len("lora_unet_"):].split("_")
    return ".".join(parts) + ".weight"


def main(out_dir: str) -> None:
    lycoris_fast.install_fast_lokr_forward()
    laf.apply_module_patches()
    torch.manual_seed(0)
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        parent_path = os.path.join(tmp, "parent.safetensors")
        parent, _ = build(routed_triggers="@a,@b", routed_labels="A,B")
        perturb_routed_network(parent, seed=7)
        parent.save_weights(parent_path, torch.float16, {"ss_base_model_version": "golden-toy"})
        routed_lokr.set_active_config(None)

        app, _ = build(routed_parent=parent_path, routed_triggers="@c", routed_labels="C")
        g = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for m in laf._routed_lokr_modules(app):
                for p in m.experts[2].parameters():
                    p.copy_(torch.randn(p.shape, generator=g) * 0.08)
                m.expert_dora_delta[2].copy_(torch.randn(m.expert_dora_delta[2].shape, generator=g) * 0.05)
        routed_path = os.path.join(out_dir, "routed.safetensors")
        app.save_weights(routed_path, torch.float16, {"ss_base_model_version": "golden-toy"})
        routed_lokr.set_active_config(None)

    full, model = build(routed_triggers="@a,@b,@c", routed_labels="A,B,C")
    info = full.load_weights(routed_path)
    assert not info.get("missing keys") and not info.get("unexpected keys"), info
    mods = laf._routed_lokr_modules(full)
    base = {base_key(m.lora_name): m.org_module[0].weight.detach().float().contiguous() for m in mods}
    for k in base:
        assert k in dict(model.named_parameters()), k
    save_file(base, os.path.join(out_dir, "base.safetensors"))

    expected = {}
    for case, e, s, _ in CASES:
        for m in mods:
            w = m.effective_weight_for_expert(e, multiplier=s, compute_dtype=torch.float64)
            expected[f"{case}/{m.lora_name}"] = w.contiguous()
    save_file(expected, os.path.join(out_dir, "expected.safetensors"))

    meta = {
        "about": "routed-lokr golden fixture (trainer formula). Load routed.safetensors on base.safetensors and compare"
                 " the merged weight of every layer with expected.safetensors['<case>/<lora_name>'] (fp64).",
        "formula": "V = W0 + dW_S + dW_e; m = m_S + delta_m_e; W' = V * m / (||V||_row + eps); W = W0 + s * (W' - W0);"
                   " e = -1: no dW_e, no delta_m_e",
        "eps": float(torch.finfo(torch.float32).eps),
        "suggested_tolerance": {"rtol": 1e-5, "atol": 1e-6, "note": "fp32 loaders; the trainer computed in fp64"},
        "triggers": ["@a", "@b", "@c"],
        "layers": {m.lora_name: {"base_key": base_key(m.lora_name), "shape": list(m.org_module[0].weight.shape)}
                   for m in mods},
        "cases": [{"id": c, "expert": e, "strength": s, "loader_call": d} for c, e, s, d in CASES],
        "made_by": "tools/make_routed_golden.py",
    }
    with open(os.path.join(out_dir, "golden.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {out_dir}: {len(mods)} layers x {len(CASES)} cases")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    main(ap.parse_args().out)
