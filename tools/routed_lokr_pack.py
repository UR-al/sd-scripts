"""Pack independently trained LoKr/LoRA + DoRA files into one routed-lokr file (user 2026-12-11: "train each artist
like a normal LoRA and let routed bundle them").

Each input file becomes one expert with its own trigger word; the shared branch is zero.  The ComfyUI pack's routed
loader (comfy_custom_nodes/ai_studio_forge_parity/routed_lokr.py) then applies the expert whose trigger is in the
prompt, several triggers blend, no trigger leaves the base model as it is.

Per adapted Linear, W0 = the base checkpoint's weight (fp32), n0 = ||W0||_row:
  shared.*                 zero LoKr (lokr_w1 zeros in the expert's w1 shape, lokr_w2_a/b rank-1 zeros)
  experts.<k>.*            the k-th input's tensors, copied unchanged (zero branch when that file lacks the module)
  dora_scale               n0                          (no trigger: W0 * n0 / ||W0|| = W0)
  expert_dora_delta[k]     m_k - n0                    (m_k = the k-th input's dora_scale; 0 when it lacks the module)
so with trigger k alone the loader computes  V = W0 + dW_k,  m = n0 + (m_k - n0) = m_k,  W' = V * m_k / ||V||_row,
which is the LyCORIS training merge of that input file (the "LyCORIS fp32 (as trained)" DoRA mode).  Stock
ComfyUI/Forge divides by ||W0|| instead of ||W0 + dW|| on the output axis, so the packed file matches the input under
the as-trained formula, not under the stock one.  Trained magnitudes can be negative (DoRA flips those rows; seen
in adaLN modulation layers); the summary counts them because a loader that floors the magnitude (the ComfyUI pack's
routed loader up to 1.27.0 clamps it at 1e-6) changes exactly those rows.

Inputs must carry DoRA on the output axis (``dora_scale`` [out, 1]) on every module they adapt and no text-encoder
modules.  The independent files saw their trigger in the captions, so the packed file keeps the trigger in the prompt
(``strip_trigger`` false) unless --strip-trigger is given.  The result is for inference; it is not a routed_parent for
append training (its shared branch has a different layout).

Run (CPU, from the repo root):
  set CUDA_VISIBLE_DEVICES=-1
  ..\\sd_scripts\\venv_t214\\Scripts\\python.exe -B tools\\routed_lokr_pack.py --base <Anima .safetensors>
      --add <a.safetensors> "@trigger_a" [label] --add <b.safetensors> "@trigger_b" [label] --out <packed.safetensors>
Never overwrites an existing output unless --overwrite is given.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
    raise SystemExit("CPU only: set CUDA_VISIBLE_DEVICES=-1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from routed_lokr_export import _atomic_save_safetensors, _overlaps, build_base_weight_map, sha256_file  # noqa: E402

FORMAT = "routed-lokr-native"
ALGO = "routed-lokr"
SEPARATOR = "|||"
# the per-module tensors a LoKr / LoRA (+DoRA) file may hold, LyCORIS kohya naming
BRANCH_SUFFIXES = ("lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b",
                   "lora_up.weight", "lora_down.weight", "alpha")
DORA_SUFFIX = "dora_scale"
KNOWN_SUFFIXES = BRANCH_SUFFIXES + (DORA_SUFFIX,)
# LyCORIS unbalanced_factorization bookkeeping (int64 markers); the w1/w2 factors alone define the weight
SKIPPED_SUFFIXES = ("lokr_factor", "lokr_unbalanced")
FLOOR = 1e-6
_KEY_RE = re.compile(r"^(?P<m>lora_[a-z0-9_]+?)\.(?P<s>" + "|".join(re.escape(s) for s in KNOWN_SUFFIXES) + r")$")


@dataclass(frozen=True)
class Source:
    path: str
    trigger: str
    label: str


def parse_add(groups: Sequence[Sequence[str]]) -> List[Source]:
    sources: List[Source] = []
    for group in groups:
        if not 2 <= len(group) <= 3:
            raise ValueError(f"--add takes PATH TRIGGER [LABEL], got {list(group)}")
        path, trigger = group[0], group[1]
        if not trigger or trigger != trigger.strip() or "," in trigger or SEPARATOR in trigger:
            raise ValueError(f"trigger {trigger!r}: one comma-free word or phrase without leading/trailing spaces")
        label = group[2] if len(group) == 3 else trigger.lstrip("@")
        sources.append(Source(os.path.abspath(path), trigger, label))
    if not sources:
        raise ValueError("give at least one --add PATH TRIGGER [LABEL]")
    canon = [s.trigger.replace("\\(", "(").replace("\\)", ")") for s in sources]
    if len(set(canon)) != len(canon):
        raise ValueError(f"triggers must be distinct, got {[s.trigger for s in sources]}")
    return sources


def module_layout(keys: Sequence[str], path: str) -> Dict[str, Dict[str, str]]:
    """``module -> {suffix: key}``; refuses keys this packer does not understand."""
    layout: Dict[str, Dict[str, str]] = {}
    unknown = []
    for key in keys:
        match = _KEY_RE.match(key)
        if not match:
            if key.rsplit(".", 1)[-1] not in SKIPPED_SUFFIXES:
                unknown.append(key)
            continue
        layout.setdefault(match.group("m"), {})[match.group("s")] = key
    if unknown:
        raise ValueError(f"{path}: {len(unknown)} tensor(s) this packer does not read (LoHa/Tucker/conv/other?), "
                         f"e.g. {unknown[:3]}")
    te = [m for m in layout if not m.startswith("lora_unet_")]
    if te:
        raise ValueError(f"{path}: text-encoder or non-unet modules cannot be routed, e.g. {te[:3]}")
    for module, parts in layout.items():
        has_lokr = any(s.startswith("lokr_") for s in parts)
        has_lora = any(s.startswith("lora_") for s in parts)
        if has_lokr == has_lora:
            raise ValueError(f"{path}: {module} must be either LoKr or LoRA, has {sorted(parts)}")
        if DORA_SUFFIX not in parts:
            raise ValueError(f"{path}: {module} has no dora_scale; only DoRA (wd_on_output) files can be packed")
    return layout


def branch_out_in(parts: Dict[str, torch.Tensor]) -> Tuple[int, int, Optional[Tuple[int, int]], Tuple[int, int]]:
    """(out, in, w1 shape or None for LoRA, w2/up-down shape) of one module's branch tensors."""
    if "lora_up.weight" in parts:
        up, down = parts["lora_up.weight"], parts["lora_down.weight"]
        if up.ndim != 2 or down.ndim != 2 or up.shape[1] != down.shape[0]:
            raise ValueError(f"LoRA up {tuple(up.shape)} / down {tuple(down.shape)} are not a Linear pair")
        return int(up.shape[0]), int(down.shape[1]), None, (int(up.shape[0]), int(down.shape[1]))
    if "lokr_w1" in parts:
        w1 = tuple(int(d) for d in parts["lokr_w1"].shape)
    elif "lokr_w1_a" in parts and "lokr_w1_b" in parts:
        w1 = (int(parts["lokr_w1_a"].shape[0]), int(parts["lokr_w1_b"].shape[-1]))
    else:
        raise ValueError("missing lokr_w1 (or lokr_w1_a/b)")
    if "lokr_w2" in parts:
        w2 = tuple(int(d) for d in parts["lokr_w2"].shape)
    elif "lokr_w2_a" in parts and "lokr_w2_b" in parts:
        w2 = (int(parts["lokr_w2_a"].shape[0]), int(parts["lokr_w2_b"].shape[-1]))
    else:
        raise ValueError("missing lokr_w2 (or lokr_w2_a/b)")
    if len(w1) != 2 or len(w2) != 2:
        raise ValueError(f"only Linear LoKr is supported, got w1 {w1} / w2 {w2}")
    return w1[0] * w2[0], w1[1] * w2[1], w1, w2


def zero_lokr(w1_shape: Tuple[int, int], w2_shape: Tuple[int, int]) -> Dict[str, torch.Tensor]:
    """A LoKr branch whose delta is exactly zero, in the given w1 / w2 layout (w2 stored rank-1, so it is tiny)."""
    return {
        "lokr_w1": torch.zeros(w1_shape, dtype=torch.float32),
        "lokr_w2_a": torch.zeros((w2_shape[0], 1), dtype=torch.float32),
        "lokr_w2_b": torch.zeros((1, w2_shape[1]), dtype=torch.float32),
        "alpha": torch.tensor(1.0, dtype=torch.float32),
    }


def default_w1(out_dim: int, in_dim: int) -> Tuple[int, int]:
    """w1 layout for a zero branch when no input gives one (all inputs are LoRA for that module): factor 4 if it
    divides both sides, else 1."""
    return (4, 4) if out_dim % 4 == 0 and in_dim % 4 == 0 else (1, 1)


def _tag_frequency_has(meta: Dict[str, str], trigger: str) -> Optional[bool]:
    raw = meta.get("ss_tag_frequency")
    if not raw:
        return None
    try:
        freq = json.loads(raw)
    except ValueError:
        return None
    return any(trigger in (tags or {}) for tags in freq.values() if isinstance(tags, dict))


def pack(sources: Sequence[Source], base_path: str, out_path: str, *, artist: str = "", strip_trigger: bool = False,
         overwrite: bool = False, log=print) -> Dict[str, object]:
    out_abs = os.path.abspath(out_path)
    for src in [base_path, *(s.path for s in sources)]:
        if _overlaps(out_abs, (src,)):
            raise ValueError("--out must differ from the base and the input files")
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
    if os.path.exists(out_abs) and not overwrite:
        raise FileExistsError(f"refusing to overwrite {out_abs} (pass --overwrite)")

    with contextlib.ExitStack() as stack:
        handles = [stack.enter_context(safe_open(s.path, framework="pt", device="cpu")) for s in sources]
        return _pack_open(sources, handles, base_path, out_abs, artist=artist, strip_trigger=strip_trigger, log=log)


def _pack_open(sources: Sequence[Source], handles: Sequence, base_path: str, out_abs: str, *, artist: str,
               strip_trigger: bool, log) -> Dict[str, object]:
    metas = [h.metadata() or {} for h in handles]
    for src, meta in zip(sources, metas):
        if str(meta.get("ss_lycoris_algo", "")).strip() == ALGO or FORMAT in str(meta.get("ss_saved_format", "")):
            raise ValueError(f"{src.path} is already a routed-lokr file")
    layouts = [module_layout(list(h.keys()), s.path) for h, s in zip(handles, sources)]
    if not layouts or not all(layouts):
        raise ValueError("Every input must contain at least one DoRA adapter module")
    for src, meta in zip(sources, metas):
        seen = _tag_frequency_has(meta, src.trigger)
        if seen is False:
            log(f"warning: {os.path.basename(src.path)}: {src.trigger!r} is not in its training tags "
                f"(ss_tag_frequency); check the trigger, or pass --strip-trigger if it was trained without one")

    modules = sorted(set().union(*(set(lay) for lay in layouts)))
    base_sha = sha256_file(base_path)
    for src, meta in zip(sources, metas):
        trained_on = str(meta.get("ss_new_sd_model_hash", "") or "")
        if trained_on and trained_on != base_sha:
            log(f"warning: {os.path.basename(src.path)} was trained on base sha256 {trained_on[:12]}..., "
                f"--base is {base_sha[:12]}...; the single-trigger result is still exact, no-trigger = this --base")

    out: Dict[str, torch.Tensor] = {}
    counts = [0] * len(sources)
    max_roundtrip = 0.0
    below_floor = [0] * len(sources)
    with safe_open(base_path, framework="pt", device="cpu") as fb:
        base_map = build_base_weight_map(list(fb.keys()))
        for module in modules:
            if module not in base_map:
                raise ValueError(f"{module}: no matching weight in the base checkpoint")
            w0 = fb.get_tensor(base_map[module]).to(torch.float32)
            if w0.ndim != 2:
                raise ValueError(f"{module}: base weight {tuple(w0.shape)} is not a Linear weight")
            out_dim, in_dim = int(w0.shape[0]), int(w0.shape[1])
            n0 = torch.linalg.vector_norm(w0, dim=1, keepdim=True)
            del w0
            rows = []
            w1_shape: Optional[Tuple[int, int]] = None
            w2_shape: Tuple[int, int] = (out_dim, in_dim)
            loaded = []
            for k, (h, lay) in enumerate(zip(handles, layouts)):
                if module not in lay:
                    loaded.append(None)
                    continue
                parts = {s: h.get_tensor(key) for s, key in lay[module].items()}
                o, i, w1s, w2s = branch_out_in(parts)
                if (o, i) != (out_dim, in_dim):
                    raise ValueError(f"{sources[k].path}: {module} is {(o, i)}, the base weight is {(out_dim, in_dim)}")
                ds = parts[DORA_SUFFIX]
                if tuple(ds.shape) != (out_dim, 1):
                    raise ValueError(f"{sources[k].path}: {module}.dora_scale {tuple(ds.shape)} is not on the output "
                                     f"axis [{out_dim}, 1] (wd_on_output); only that DoRA layout can be packed")
                if w1s is not None and w1_shape is None:
                    w1_shape, w2_shape = w1s, w2s
                loaded.append(parts)
            if w1_shape is None:
                w1_shape = default_w1(out_dim, in_dim)
                w2_shape = (out_dim // w1_shape[0], in_dim // w1_shape[1])
            for name, tensor in zero_lokr(w1_shape, w2_shape).items():
                out[f"{module}.shared.{name}"] = tensor
            for k, parts in enumerate(loaded):
                if parts is None:
                    for name, tensor in zero_lokr(w1_shape, w2_shape).items():
                        out[f"{module}.experts.{k}.{name}"] = tensor
                    rows.append(torch.zeros((out_dim, 1), dtype=torch.float32))
                    continue
                for suffix, tensor in parts.items():
                    if suffix != DORA_SUFFIX:
                        out[f"{module}.experts.{k}.{suffix}"] = tensor.contiguous()
                m_k = parts[DORA_SUFFIX].to(torch.float32)
                row = m_k - n0
                max_roundtrip = max(max_roundtrip, float(((n0 + row) - m_k).abs().max()))
                below_floor[k] += int((m_k < FLOOR).sum())
                rows.append(row)
                counts[k] += 1
            out[f"{module}.dora_scale"] = n0.contiguous()
            out[f"{module}.expert_dora_delta"] = torch.stack(rows, dim=0).contiguous()

    first = metas[0]
    knots = [{"display": k + 1, "expert": k, "label": s.label, "trigger": s.trigger, "axis": "artist"}
             for k, s in enumerate(sources)]
    packed_from = [{
        "file": os.path.basename(s.path),
        "sha256": sha256_file(s.path),
        "trigger": s.trigger,
        "label": s.label,
        "epoch": meta.get("ss_epoch", ""),
        "output_name": meta.get("ss_output_name", ""),
        "trained_on_sha256": meta.get("ss_new_sd_model_hash", ""),
        "modules": counts[k],
    } for k, (s, meta) in enumerate(zip(sources, metas))]
    stem = os.path.splitext(os.path.basename(out_abs))[0]
    cfg = {
        "version": 1,
        "axis": "artist",
        "artist": artist or stem,
        "triggers": [s.trigger for s in sources],
        "knots": knots,
        "strip_trigger": bool(strip_trigger),
        "separator": SEPARATOR,
        "unmatched_policy": "shared_only",
        "shared": {"algo": "lokr", "zero": True},
        "expert": {"algo": "packed"},
        "dora_mode": "per_expert",
        "dora_formula": "lycoris",
        "base_sha256": base_sha,
        "packed": True,
        "packed_from": packed_from,
    }
    network_args = {
        "algo": ALGO,
        "routed_triggers": ",".join(s.trigger for s in sources),
        "routed_labels": ",".join(s.label for s in sources),
        "routed_axis": "artist",
        "routed_artist": cfg["artist"],
        "routed_strip_trigger": str(bool(strip_trigger)),
        "routed_separator": SEPARATOR,
        "dora_mode": "per_expert",
        "routed_packed": "True",
        "dora_wd": "True",
        "wd_on_output": "True",
    }
    metadata = {
        "ss_saved_format": FORMAT,
        "ss_lycoris_algo": ALGO,
        "ss_routed_lokr": json.dumps(cfg, ensure_ascii=False, separators=(",", ":")),
        "ss_network_args": json.dumps(network_args, ensure_ascii=False),
        "ss_network_module": "lycoris.kohya",
        "ss_base_model_version": first.get("ss_base_model_version", "anima"),
        "ss_sd_model_name": first.get("ss_sd_model_name", ""),
        "ss_new_sd_model_hash": base_sha,
        "ss_output_name": stem,
        # lets LoRA pickers show the triggers (they read '@' tags from here); the inputs' own frequencies stay in them
        "ss_tag_frequency": json.dumps({"packed": {s.trigger: 1 for s in sources}}, ensure_ascii=False),
        "wd_on_output": "True",
        "modelspec.sai_model_spec": first.get("modelspec.sai_model_spec", "1.0.1"),
        "modelspec.architecture": first.get("modelspec.architecture", "anima-preview/lora"),
        "modelspec.implementation": first.get("modelspec.implementation", ""),
        "modelspec.title": stem,
        "modelspec.date": datetime.datetime.now().replace(microsecond=0).isoformat(),
    }
    _atomic_save_safetensors(out, out_abs, metadata)
    summary = {
        "out": out_abs,
        "experts": [{"trigger": s.trigger, "label": s.label, "modules": c, "magnitude_rows_below_1e-6": b}
                    for s, c, b in zip(sources, counts, below_floor)],
        "modules": len(modules),
        "tensors": len(out),
        "strip_trigger": bool(strip_trigger),
        "max_magnitude_roundtrip_error": max_roundtrip,
        "bytes": os.path.getsize(out_abs),
    }
    log(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def setup_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--base", required=True, help="base checkpoint the inputs were trained on (Anima .safetensors)")
    p.add_argument("--add", action="append", nargs="+", metavar="ARG", required=True,
                   help="PATH TRIGGER [LABEL]: one input file and its trigger word (repeat per input)")
    p.add_argument("--out", required=True, help="output routed-lokr .safetensors")
    p.add_argument("--artist", default="", help="name stored in the routing table (default: output file stem)")
    p.add_argument("--strip-trigger", action="store_true",
                   help="remove the trigger from the prompt before encoding (only for inputs trained without it)")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    args = setup_parser().parse_args(argv)
    sources = parse_add(args.add)
    return pack(sources, os.path.abspath(args.base), args.out, artist=args.artist,
                strip_trigger=args.strip_trigger, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
