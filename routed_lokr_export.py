"""Routed-LoKr (`algo=routed-lokr`) CPU export tool: single-point plain LoRA baking & additive slider bundle builder.

Reads a native `routed-lokr` `.safetensors` file (`ss_lycoris_algo="routed-lokr"`) and its training base checkpoint,
computes exact fp32 effective weights under the LyCORIS DoRA output-row formula (`||V||_row + eps`), and exports:

1) `--mode bake-point --pos <p> --rank <r>` (default `--pos 3.0 --rank 128`):
   Interpolates direction `V(p) = W0 + dW_S + (1 - tau) dW_k + tau dW_{k+1}` and magnitude
   `m(p) = m_S + (1 - tau) dm_k + tau dm_{k+1}` in fp32 along the era knots (A/B/C: `p in [1, 3]`)
   (`k = clamp(floor(p - 1), 0, K - 2)`, `tau = p - (k + 1)`), forms `dW_eff(p) = D_{m(p)}(V(p)) - W0`,
   and writes a standard Kohya/Forge/ComfyUI LoRA (`lora_up.weight`, `lora_down.weight`, `alpha = r`) via SVD
   (or uncompressed `<module>.diff` with `--format diff --save_precision float`).
   D/sketch is a separate selection: `--expert 3`, never interpolated as the next era.

2) `--mode slider-bundle --anchor_knot <1..K> --ranks <csv>` (default `--anchor_knot 3 --ranks 64,128`):
   Computes each expert's exact fp32 effective delta `dW_0^eff .. dW_{K-1}^eff`, takes `A = dW_{anchor}^eff`
   and residual directions `D_k = dW_k^eff - A` (`k != anchor`), SVD-compresses them, and writes a single
   `*.slider.safetensors` bundle (`ss_slider_version="1"`) compatible with `resolve_era_slider(meta, display, mix)`.

Runs only on CPU with the LyCORIS formula. Bundle loaders select sketch with `style="sketch"`.
Never overwrites an existing output file unless `--overwrite` is given.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

STAT_RANKS: Tuple[int, ...] = (32, 64, 128, 256)
BASE_PREFIXES: Tuple[str, ...] = ("net.", "model.diffusion_model.", "")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def category_of_lora_name(name: str) -> str:
    if "self_attn" in name or "cross_attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    if "adaln" in name:
        return "adaln"
    return "other"


def svd_lowrank(
    delta: torch.Tensor,
    rank: int,
    clamp_quantile: float = 0.0,
    stat_ranks: Sequence[int] = STAT_RANKS,
) -> Tuple[torch.Tensor, torch.Tensor, float, Dict[int, float]]:
    """Exact fp32 SVD truncation `delta [out, in] -> (up [out, r], down [r, in], energy_at_r, energy_by_rank)`."""
    U, S, Vh = torch.linalg.svd(delta.float(), full_matrices=False)
    r = max(1, min(int(rank), int(S.shape[0])))
    e = S.pow(2)
    etot = e.sum().clamp_min(1e-30)
    by_rank = {int(rk): float((e[: min(int(rk), S.shape[0])].sum() / etot).item()) for rk in stat_ranks}
    energy = float((e[:r].sum() / etot).item())
    sq = S[:r].sqrt()
    up = (U[:, :r] * sq.unsqueeze(0)).contiguous()
    down = (sq.unsqueeze(1) * Vh[:r]).contiguous()
    if clamp_quantile > 0:
        dist = torch.cat([up.flatten(), down.flatten()])
        hi = torch.quantile(dist.abs(), clamp_quantile)
        up = up.clamp(-hi, hi)
        down = down.clamp(-hi, hi)
    return up, down, energy, by_rank


def svd_multi_rank_from_decomp(
    U: torch.Tensor,
    S: torch.Tensor,
    Vh: torch.Tensor,
    rank: int,
    clamp_quantile: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Slice precomputed `(U, S, Vh)` to `rank` without running SVD a second time."""
    r = max(1, min(int(rank), int(S.shape[0])))
    e = S.pow(2)
    energy = float((e[:r].sum() / e.sum().clamp_min(1e-30)).item())
    sq = S[:r].sqrt()
    up = (U[:, :r] * sq.unsqueeze(0)).contiguous()
    down = (sq.unsqueeze(1) * Vh[:r]).contiguous()
    if clamp_quantile > 0:
        dist = torch.cat([up.flatten(), down.flatten()])
        hi = torch.quantile(dist.abs(), clamp_quantile)
        up = up.clamp(-hi, hi)
        down = down.clamp(-hi, hi)
    return up, down, energy


def build_base_weight_map(base_keys: Sequence[str]) -> Dict[str, str]:
    """Map `lora_unet_<path_with_underscores>` -> checkpoint key in `base_keys`."""
    base_map: Dict[str, str] = {}
    for k in base_keys:
        if not k.endswith(".weight"):
            continue
        for pfx in BASE_PREFIXES:
            if pfx and not k.startswith(pfx):
                continue
            body = k[len(pfx) : -len(".weight")]
            if not body:
                continue
            lora_key = "lora_unet_" + body.replace(".", "_")
            base_map.setdefault(lora_key, k)
            break
    return base_map


def collect_routed_modules(adapter_keys: Sequence[str]) -> List[str]:
    """Sorted list of `<prefix>` module names inside a `routed-lokr` state dict."""
    prefixes = set()
    marker_re = re.compile(r"^(?P<pfx>.+)\.(shared|experts|dora_scale|expert_dora_delta)(\.|$)")
    for k in adapter_keys:
        m = marker_re.match(k)
        if m:
            prefixes.add(m.group("pfx"))
    return sorted(prefixes)


def _branch_delta_fp32(handle, keys_set: set, branch_prefix: str, shape: Tuple[int, int], device: str) -> torch.Tensor:
    """Reconstruct dense fp32 `dW` of one `shared` or `experts.<e>` branch (LoKr full, LoKr factored, or LoRA)."""
    alpha_key = f"{branch_prefix}.alpha"
    alpha_val = float(handle.get_tensor(alpha_key).float().item()) if alpha_key in keys_set else None

    # Plain LoRA expert (`expert_algo=lora`)
    up_key = f"{branch_prefix}.lora_up.weight"
    down_key = f"{branch_prefix}.lora_down.weight"
    if up_key in keys_set or down_key in keys_set:
        if up_key not in keys_set or down_key not in keys_set:
            raise ValueError(f"{branch_prefix}: incomplete LoRA expert keys (need both lora_up.weight and lora_down.weight)")
        up = handle.get_tensor(up_key).to(device, torch.float32)
        down = handle.get_tensor(down_key).to(device, torch.float32)
        rank = int(down.shape[0])
        scale = (alpha_val / rank) if (alpha_val is not None and rank > 0) else 1.0
        delta = (up.reshape(shape[0], rank) @ down.reshape(rank, shape[1])) * scale
        return delta.reshape(shape)

    # LoKr branch (full or low-rank decomposed)
    w1_key = f"{branch_prefix}.lokr_w1"
    w1a_key, w1b_key = f"{branch_prefix}.lokr_w1_a", f"{branch_prefix}.lokr_w1_b"
    if w1_key in keys_set:
        w1 = handle.get_tensor(w1_key).to(device, torch.float32)
        full_w1 = True
        dim_from_w1 = None
    elif w1a_key in keys_set and w1b_key in keys_set:
        w1a = handle.get_tensor(w1a_key).to(device, torch.float32)
        w1b = handle.get_tensor(w1b_key).to(device, torch.float32)
        w1 = w1a @ w1b
        full_w1 = False
        dim_from_w1 = int(w1b.shape[0])
    else:
        raise ValueError(f"{branch_prefix}: missing lokr_w1 (or lokr_w1_a/b)")

    w2_key = f"{branch_prefix}.lokr_w2"
    w2a_key, w2b_key = f"{branch_prefix}.lokr_w2_a", f"{branch_prefix}.lokr_w2_b"
    if w2_key in keys_set:
        w2 = handle.get_tensor(w2_key).to(device, torch.float32)
        full_w2 = True
        dim_from_w2 = None
    elif w2a_key in keys_set and w2b_key in keys_set:
        w2a = handle.get_tensor(w2a_key).to(device, torch.float32)
        w2b = handle.get_tensor(w2b_key).to(device, torch.float32)
        w2 = w2a @ w2b
        full_w2 = False
        dim_from_w2 = int(w2b.shape[0])
    else:
        raise ValueError(f"{branch_prefix}: missing lokr_w2 (or lokr_w2_a/b)")

    dim = dim_from_w2 if dim_from_w2 is not None else dim_from_w1
    scale = 1.0 if (full_w1 and full_w2) else ((alpha_val / dim) if (alpha_val is not None and dim) else 1.0)
    kron = torch.kron(w1, w2)
    if kron.numel() != shape[0] * shape[1]:
        raise ValueError(f"{branch_prefix}: Kronecker shape {tuple(kron.shape)} does not match base {shape}")
    return kron.reshape(shape) * scale


def apply_dora_formula_fp32(
    w0: torch.Tensor,
    delta_total: torch.Tensor,
    m_eff: Optional[torch.Tensor],
    formula: str = "lycoris",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute `dW_eff = W_final - W0` in fp32 (and per-row relative norm mismatch vs `||W0||` when DoRA is active)."""
    if formula != "lycoris":
        raise ValueError("routed-lokr export requires formula='lycoris'")
    w0_f = w0.float()
    V = w0_f + delta_total.float()
    if m_eff is None:
        return V - w0_f, None
    m_f = m_eff.float()
    eps = torch.finfo(torch.float32).eps
    base_norm = torch.linalg.vector_norm(w0_f, dim=1, keepdim=True)
    calc_norm = torch.linalg.vector_norm(V, dim=1, keepdim=True)
    mismatch = ((base_norm - calc_norm).abs() / calc_norm.clamp_min(1e-12)).flatten()
    denom = calc_norm + eps
    W_final = V * (m_f / denom)
    return W_final - w0_f, mismatch


def interpolation_weights_for_pos(
    pos: float,
    num_experts: int,
    allow_extrapolate: bool = False,
) -> List[Tuple[int, float]]:
    """Map 1-based display position `p` (`1 .. num_experts`) to `[(k, 1 - tau), (k + 1, tau)]`."""
    if num_experts < 1:
        raise ValueError(f"num_experts must be >= 1, got {num_experts}")
    lo = 0.5 if allow_extrapolate else 1.0
    hi = (float(num_experts) + 0.5) if allow_extrapolate else float(num_experts)
    if not (lo <= float(pos) <= hi):
        raise ValueError(
            f"display position pos={pos} is outside allowed range [{lo:g}, {hi:g}]"
            f" (knots 1..{num_experts}; pass --allow_extrapolate for +-0.5)"
        )
    if num_experts == 1:
        return [(0, 1.0)]
    k = min(max(int(math.floor(float(pos) - 1.0)), 0), num_experts - 2)
    tau = float(pos) - float(k + 1)
    if abs(tau) <= 1e-12:
        return [(k, 1.0)]
    if abs(tau - 1.0) <= 1e-12:
        return [(k + 1, 1.0)]
    return [(k, 1.0 - tau), (k + 1, tau)]


def resolve_era_slider(
    meta: Dict[str, Any],
    display: float,
    mix: float = 1.0,
    allow_extrapolate: bool = False,
    style: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """Host-loader resolver contract (Plan v2 section 3.4(3)) for `*.slider.safetensors` bundles (`ss_slider_version="1"`).

    Returns `[(component_name, model_strength), ...]`. At `mix == 0`, returns `[]` (pure base model).
    For display `p` on `[k + 1, k + 2]` with `tau = p - (k + 1)`, returns:
      `W0 + g * A + g * ((1 - tau) D_k + tau D_{k+1})` (omitting `D_{anchor}` which is identically 0, and zero weights)."""
    version = str(meta.get("ss_slider_version", ""))
    if version != "1":
        raise ValueError(f"Unsupported slider bundle version: {version!r} (expected '1')")
    raw_knots = meta.get("ss_slider_knots")
    knots = json.loads(raw_knots) if isinstance(raw_knots, str) else list(raw_knots or [])
    if len(knots) < 2:
        raise ValueError("ss_slider_knots must define at least 2 knots")

    g = float(mix)
    if abs(g) <= 1e-12:
        return []

    if style is not None:
        selected = [kn for kn in knots if kn.get("axis") == "style" and
                    style in (kn.get("label"), kn.get("trigger"))]
        if len(selected) != 1:
            raise ValueError(f"Unknown standalone style: {style!r}")
        active_knots = [(selected[0], 1.0)]
    else:
        era_knots = [kn for kn in knots if kn.get("axis") != "style"]
        weights = interpolation_weights_for_pos(float(display), len(era_knots), allow_extrapolate=allow_extrapolate)
        active_knots = [(era_knots[idx], w) for idx, w in weights]
    out: List[Tuple[str, float]] = [("anchor", g)]
    for knot, w in active_knots:
        comp = knot.get("component")
        strength = g * float(w)
        if comp and abs(strength) > 1e-12:
            out.append((str(comp), strength))
    return out


def reconstruct_bundle_delta(
    bundle_sd: Dict[str, torch.Tensor],
    meta: Dict[str, Any],
    lora_name: str,
    display: float,
    mix: float = 1.0,
    allow_extrapolate: bool = False,
    style: Optional[str] = None,
) -> torch.Tensor:
    """Evaluate the effective fp32 weight delta of `lora_name` from an in-memory `*.slider.safetensors` bundle."""
    active = resolve_era_slider(meta, display, mix=mix, allow_extrapolate=allow_extrapolate, style=style)
    total: Optional[torch.Tensor] = None
    for comp, strength in active:
        up_key = f"{comp}.{lora_name}.lora_up.weight"
        down_key = f"{comp}.{lora_name}.lora_down.weight"
        alpha_key = f"{comp}.{lora_name}.alpha"
        if up_key not in bundle_sd:
            continue
        up = bundle_sd[up_key].float()
        down = bundle_sd[down_key].float()
        rank = int(down.shape[0])
        alpha = float(bundle_sd[alpha_key].float().item()) if alpha_key in bundle_sd else float(rank)
        term = (up @ down) * ((alpha / rank) * float(strength))
        total = term if total is None else (total + term)
    if total is None:
        # Infer shape from anchor tensor
        up = bundle_sd[f"anchor.{lora_name}.lora_up.weight"]
        down = bundle_sd[f"anchor.{lora_name}.lora_down.weight"]
        return torch.zeros((up.shape[0], down.shape[1]), dtype=torch.float32)
    return total


def _overlaps(target, sources):
    canonical = os.path.normcase(os.path.realpath(target))
    for path in sources:
        if path and (canonical == os.path.normcase(os.path.realpath(path)) or (
            os.path.exists(target) and os.path.exists(path) and os.path.samefile(target, path)
        )):
            return True
    return False


def _component_paths(bundle_path, out_dir, components, overwrite, protected=()):
    stem = os.path.splitext(os.path.basename(bundle_path))[0]
    if stem.endswith(".slider"):
        stem = stem[:-len(".slider")]
    targets = {}
    for comp in sorted(components):
        if not re.fullmatch(r"anchor|diff_[0-9]+", comp):
            raise ValueError(f"Invalid slider component name: {comp!r}")
        target = os.path.join(out_dir, f"{stem}_{comp}.safetensors")
        if _overlaps(target, [bundle_path, *protected, *targets.values()]):
            raise ValueError(f"Slider component would replace an input or another output: {target}")
        if os.path.isdir(target) or (os.path.exists(target) and not overwrite):
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")
        targets[comp] = target
    return targets


def export_bundle_components(bundle_path: str, out_dir: str, overwrite: bool = False) -> Dict[str, str]:
    """Validate all names first, then materialize only one component at a time."""
    with safe_open(bundle_path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        by_comp = {}
        for key in f.keys():
            comp, rest = key.split(".", 1)
            by_comp.setdefault(comp, {})[rest] = key
        targets = _component_paths(bundle_path, out_dir, by_comp, overwrite)
        for comp, target in targets.items():
            comp_meta = {
                "ss_v2": "False",
                "ss_base_model_version": meta.get("ss_base_model_version", "anima"),
                "ss_network_module": "networks.lora_anima",
                "ss_slider_parent": os.path.basename(bundle_path),
                "ss_slider_component": comp,
            }
            sd = {rest: f.get_tensor(key) for rest, key in by_comp[comp].items()}
            _atomic_save_safetensors(sd, target, comp_meta)
            del sd
    return targets


def _save_report(path, report):
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staged = os.path.join(tmp, "report.json")
        with open(staged, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        os.replace(staged, path)


def _atomic_save_safetensors(sd: Dict[str, torch.Tensor], out_path: str, metadata: Dict[str, str]) -> None:
    out_abs = os.path.abspath(out_path)
    parent = os.path.dirname(out_abs)
    os.makedirs(parent, exist_ok=True)
    str_meta = {str(k): str(v) for k, v in metadata.items()}
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staged = os.path.join(tmp, os.path.basename(out_abs))
        save_file(sd, staged, metadata=str_meta)
        # Re-open staged file to verify header and key count before committing
        with safe_open(staged, framework="pt", device="cpu") as check_f:
            if len(list(check_f.keys())) != len(sd):
                raise RuntimeError(f"Staged safetensors verification failed for {out_abs}")
        os.replace(staged, out_abs)


def _parse_routed_header(lora_meta: Dict[str, str], keys_set: set, modules: Sequence[str]) -> Dict[str, Any]:
    raw_cfg = lora_meta.get("ss_routed_lokr")
    if raw_cfg:
        cfg = json.loads(raw_cfg)
        return cfg
    # Fallback inference if loaded from a raw state_dict without metadata
    if not modules:
        raise ValueError("Adapter file contains no routed-lokr modules")
    m0 = modules[0]
    ex_ids = sorted(
        {
            int(k[len(m0) + len(".experts.") :].split(".", 1)[0])
            for k in keys_set
            if k.startswith(f"{m0}.experts.")
        }
    )
    K = len(ex_ids)
    return {
        "version": 1,
        "axis": "era",
        "artist": "",
        "triggers": [f"trigger_{i}" for i in range(K)],
        "knots": [{"display": i + 1, "expert": i, "label": f"expert_{i}"} for i in range(K)],
        "dora_mode": (
            "per_expert"
            if f"{m0}.expert_dora_delta" in keys_set
            else ("shared" if f"{m0}.dora_scale" in keys_set else "none")
        ),
        "dora_formula": "lycoris",
        "base_sha256": "",
    }


def _load_module_dora(
    handle, keys_set: set, prefix: str, out_dim: int, num_experts: int, device: str
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    ds_key = f"{prefix}.dora_scale"
    dm_key = f"{prefix}.expert_dora_delta"
    ds = handle.get_tensor(ds_key).to(device, torch.float32) if ds_key in keys_set else None
    dm = handle.get_tensor(dm_key).to(device, torch.float32) if dm_key in keys_set else None
    if ds is not None and tuple(ds.shape) != (out_dim, 1):
        raise ValueError(f"{ds_key}: expected shape ({out_dim}, 1), got {tuple(ds.shape)}")
    if dm is not None and tuple(dm.shape) != (num_experts, out_dim, 1):
        raise ValueError(f"{dm_key}: expected shape ({num_experts}, {out_dim}, 1), got {tuple(dm.shape)}")
    return ds, dm


def _validate_export(lora_path, base_path, out_path, device, formula, report_path, overwrite, clamp_quantile):
    if torch.device(device).type != "cpu":
        raise ValueError("routed-lokr export is CPU-only")
    if formula != "lycoris":
        raise ValueError("routed-lokr export requires formula='lycoris'")
    if not 0.0 <= clamp_quantile <= 1.0:
        raise ValueError("clamp_quantile must be between 0 and 1")
    if _overlaps(out_path, (lora_path, base_path)):
        raise ValueError("Output path must differ from input adapter and base paths")
    if report_path and _overlaps(report_path, (lora_path, base_path, out_path)):
        raise ValueError("The report path must differ from the adapter, base and exported weights")
    for kind, target in (("output", out_path), ("report", report_path)):
        if target and (os.path.isdir(target) or (os.path.exists(target) and not overwrite)):
            raise FileExistsError(f"Refusing to overwrite existing {kind} file: {target}")


def export_bake_point(
    lora_path: str,
    base_path: str,
    out_path: str,
    *,
    pos: float = 3.0,
    rank: int = 128,
    fmt: str = "lora",
    formula: str = "lycoris",
    save_precision: str = "fp16",
    clamp_quantile: float = 0.0,
    device: str = "cpu",
    allow_extrapolate: bool = False,
    shared_only: bool = False,
    ignore_base_hash: bool = False,
    overwrite: bool = False,
    report_path: Optional[str] = None,
    expert: Optional[int] = None,
) -> Dict[str, Any]:
    """Bake any fractional/integer era position `pos` (or `shared_only`) into a standard single LoRA (or `.diff`)."""
    _validate_export(lora_path, base_path, out_path, device, formula, report_path, overwrite, clamp_quantile)
    if rank < 1:
        raise ValueError("rank must be positive")
    if expert is not None and shared_only:
        raise ValueError("expert and shared_only are mutually exclusive")

    save_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "float": torch.float32}[save_precision]
    base_sha = sha256_file(base_path)

    with safe_open(lora_path, framework="pt", device="cpu") as fl, safe_open(base_path, framework="pt", device="cpu") as fb:
        lora_meta = fl.metadata() or {}
        keys_set = set(fl.keys())
        modules = collect_routed_modules(list(keys_set))
        if not modules:
            raise ValueError(f"{lora_path}: no routed-lokr modules (<prefix>.shared.*) found")
        rcfg = _parse_routed_header(lora_meta, keys_set, modules)
        expected_sha = str(rcfg.get("base_sha256") or "")
        if len(expected_sha) == 64 and not ignore_base_hash and expected_sha.lower() != base_sha.lower():
            raise ValueError(
                f"Base checkpoint SHA-256 mismatch: adapter expects {expected_sha}, got {base_sha} ({base_path})."
                " Pass --ignore_base_hash to override."
            )

        knots = rcfg.get("knots") or []
        num_experts = len(knots) if knots else len(rcfg.get("triggers") or ())
        if expert is not None:
            if not 0 <= expert < num_experts:
                raise ValueError(f"expert must be in 0..{num_experts - 1}")
            expert_weights = [(expert, 1.0)]
        elif shared_only:
            expert_weights = []
        else:
            era_experts = [int(kn.get("expert", i)) for i, kn in enumerate(knots) if kn.get("axis") != "style"]
            if not knots:
                era_experts = list(range(num_experts))
            expert_weights = [(era_experts[i], w) for i, w in interpolation_weights_for_pos(
                pos, len(era_experts), allow_extrapolate=allow_extrapolate)]

        base_map = build_base_weight_map(list(fb.keys()))
        missing = [m for m in modules if m not in base_map]
        if missing:
            raise ValueError(f"{len(missing)} routed-lokr modules have no matching 2-D Linear in base (e.g. {missing[:3]})")

        out_sd: Dict[str, torch.Tensor] = {}
        module_reports: List[Dict[str, Any]] = []
        energies: List[float] = []
        max_recon_rel = 0.0

        for m in modules:
            w0 = fb.get_tensor(base_map[m]).to(device, torch.float32)
            if w0.ndim != 2:
                raise ValueError(f"{m}: base tensor {base_map[m]} is not 2-D ({tuple(w0.shape)})")
            shape = (int(w0.shape[0]), int(w0.shape[1]))
            delta_s = _branch_delta_fp32(fl, keys_set, f"{m}.shared", shape, device)
            delta_total = delta_s.clone()
            for e_idx, w_e in expert_weights:
                delta_e = _branch_delta_fp32(fl, keys_set, f"{m}.experts.{e_idx}", shape, device)
                delta_total = delta_total + float(w_e) * delta_e

            ds, dm = _load_module_dora(fl, keys_set, m, shape[0], num_experts, device)
            m_eff: Optional[torch.Tensor] = None
            if ds is not None:
                m_eff = ds.clone()
                if dm is not None:
                    for e_idx, w_e in expert_weights:
                        m_eff = m_eff + float(w_e) * dm[e_idx]

            delta_eff, mism = apply_dora_formula_fp32(w0, delta_total, m_eff, formula=formula)
            if not bool(torch.isfinite(delta_eff).all()):
                raise ValueError(f"{m}: non-finite values in effective weight delta")

            if fmt == "diff":
                saved_diff = delta_eff.to(save_dtype).cpu().contiguous()
                out_sd[f"{m}.diff"] = saved_diff
                recon_err = float(
                    ((saved_diff.float() - delta_eff.cpu()).norm() / delta_eff.cpu().norm().clamp_min(1e-12)).item()
                )
                max_recon_rel = max(max_recon_rel, recon_err)
                energies.append(1.0)
                module_reports.append(
                    {
                        "module": m,
                        "category": category_of_lora_name(m),
                        "shape": list(shape),
                        "rank": "diff",
                        "energy": 1.0,
                        "post_cast_rel_error": round(recon_err, 6),
                    }
                )
            else:
                r = min(int(rank), shape[0], shape[1])
                up, down, energy, by_rank = svd_lowrank(delta_eff, r, clamp_quantile=clamp_quantile)
                up_saved = up.to(save_dtype).cpu().contiguous()
                down_saved = down.to(save_dtype).cpu().contiguous()
                out_sd[f"{m}.lora_up.weight"] = up_saved
                out_sd[f"{m}.lora_down.weight"] = down_saved
                out_sd[f"{m}.alpha"] = torch.tensor(float(r), dtype=torch.float32)

                recon = up_saved.float() @ down_saved.float()
                recon_err = float(((recon - delta_eff.cpu()).norm() / delta_eff.cpu().norm().clamp_min(1e-12)).item())
                max_recon_rel = max(max_recon_rel, recon_err)
                energies.append(energy)
                module_reports.append(
                    {
                        "module": m,
                        "category": category_of_lora_name(m),
                        "shape": list(shape),
                        "rank": r,
                        "energy": round(energy, 6),
                        "energy_by_rank": {str(k): round(v, 6) for k, v in by_rank.items()},
                        "post_cast_rel_error": round(recon_err, 6),
                        "dora_norm_mismatch_max": float(mism.max().item()) if mism is not None else 0.0,
                    }
                )

    title = os.path.splitext(os.path.basename(out_path))[0]
    summary = {
        "mode": "bake-point",
        "source": os.path.basename(lora_path),
        "base": os.path.basename(base_path),
        "base_sha256": base_sha,
        "pos": None if shared_only or expert is not None else float(pos),
        "expert": expert,
        "shared_only": bool(shared_only),
        "expert_weights": [{"expert": e, "weight": round(w, 6)} for e, w in expert_weights],
        "format": fmt,
        "formula": formula,
        "rank": int(rank) if fmt == "lora" else "diff",
        "save_precision": save_precision,
        "modules": len(modules),
        "mean_energy": round(sum(energies) / max(1, len(energies)), 6),
        "min_energy": round(min(energies) if energies else 1.0, 6),
        "max_post_cast_rel_error": round(max_recon_rel, 6),
    }
    metadata = {
        "ss_v2": "False",
        "ss_base_model_version": lora_meta.get("ss_base_model_version", "anima"),
        "ss_network_module": "networks.lora_anima" if fmt == "lora" else "lycoris.kohya",
        "ss_network_dim": str(rank) if fmt == "lora" else "full",
        "ss_network_alpha": str(float(rank)) if fmt == "lora" else "1.0",
        "ss_network_args": "{}",
        "ss_sd_model_name": lora_meta.get("ss_sd_model_name", os.path.basename(base_path)),
        "ss_output_name": title,
        "modelspec.sai_model_spec": "1.0.1",
        "modelspec.architecture": "anima-preview/lora",
        "modelspec.title": title,
        "modelspec.date": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "ss_routed_export": json.dumps(summary, ensure_ascii=False, separators=(",", ":")),
    }
    _atomic_save_safetensors(out_sd, out_path, metadata)

    full_report = {**summary, "per_module": module_reports}
    _save_report(report_path, full_report)
    return full_report


def _select_bundle_ranks(
    ranks: Sequence[int],
    anchor_rank: Optional[int],
    diff_rank: Optional[int],
) -> Tuple[int, int]:
    ordered = sorted({int(r) for r in ranks if int(r) >= 1})
    if not ordered:
        ordered = [64, 128]
    if anchor_rank is not None and diff_rank is not None:
        return int(anchor_rank), int(diff_rank)
    if len(ordered) == 1:
        r0 = ordered[0]
        return int(anchor_rank or r0), int(diff_rank or r0)
    if len(ordered) == 2:
        # `--ranks 64,128` convention (Plan v2 3.4): 64 for residual era diffs D_k, 128 for shared+center anchor A
        return int(anchor_rank or ordered[1]), int(diff_rank or ordered[0])
    return int(anchor_rank or ordered[-1]), int(diff_rank or ordered[-1])


def export_slider_bundle(
    lora_path: str,
    base_path: str,
    out_path: str,
    *,
    anchor_knot: int = 3,
    ranks: Sequence[int] = (64, 128),
    anchor_rank: Optional[int] = None,
    diff_rank: Optional[int] = None,
    formula: str = "lycoris",
    save_precision: str = "fp16",
    clamp_quantile: float = 0.0,
    device: str = "cpu",
    ignore_base_hash: bool = False,
    overwrite: bool = False,
    report_path: Optional[str] = None,
    export_components_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert a native `routed-lokr` file into an additive `*.slider.safetensors` bundle (`A` + `D_k = dW_k^eff - A`)."""
    _validate_export(lora_path, base_path, out_path, device, formula, report_path, overwrite, clamp_quantile)
    if any(int(r) < 1 for r in ranks) or any(r is not None and r < 1 for r in (anchor_rank, diff_rank)):
        raise ValueError("ranks must be positive")

    save_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "float": torch.float32}[save_precision]
    sel_anchor_rank, sel_diff_rank = _select_bundle_ranks(ranks, anchor_rank, diff_rank)
    cand_ranks = sorted(set(STAT_RANKS).union(int(r) for r in ranks if int(r) >= 1).union({sel_anchor_rank, sel_diff_rank}))
    base_sha = sha256_file(base_path)
    lora_sha = sha256_file(lora_path)

    with safe_open(lora_path, framework="pt", device="cpu") as fl, safe_open(base_path, framework="pt", device="cpu") as fb:
        lora_meta = fl.metadata() or {}
        keys_set = set(fl.keys())
        modules = collect_routed_modules(list(keys_set))
        if not modules:
            raise ValueError(f"{lora_path}: no routed-lokr modules (<prefix>.shared.*) found")
        rcfg = _parse_routed_header(lora_meta, keys_set, modules)
        expected_sha = str(rcfg.get("base_sha256") or "")
        if len(expected_sha) == 64 and not ignore_base_hash and expected_sha.lower() != base_sha.lower():
            raise ValueError(
                f"Base checkpoint SHA-256 mismatch: adapter expects {expected_sha}, got {base_sha} ({base_path})."
                " Pass --ignore_base_hash to override."
            )

        knots_in = rcfg.get("knots") or [
            {"display": i + 1, "expert": i, "label": f"expert_{i}"}
            for i in range(len(rcfg.get("triggers") or ()))
        ]
        num_experts = len(knots_in)
        if not (1 <= int(anchor_knot) <= num_experts):
            raise ValueError(f"--anchor_knot={anchor_knot} must be in 1..{num_experts}")
        anchor_idx = int(anchor_knot) - 1

        base_map = build_base_weight_map(list(fb.keys()))
        missing = [m for m in modules if m not in base_map]
        if missing:
            raise ValueError(f"{len(missing)} routed-lokr modules have no matching 2-D Linear in base (e.g. {missing[:3]})")

        bundle_sd: Dict[str, torch.Tensor] = {}
        comp_names = ["anchor"] + [f"diff_{k}" for k in range(num_experts) if k != anchor_idx]
        if export_components_dir:
            _component_paths(out_path, export_components_dir, comp_names, overwrite, (lora_path, base_path, report_path))
        comp_energies: Dict[str, List[float]] = {c: [] for c in comp_names}
        comp_rank_curves: Dict[str, Dict[int, List[float]]] = {
            c: {rk: [] for rk in cand_ranks} for c in comp_names
        }
        comp_recon_errs: Dict[str, List[float]] = {c: [] for c in comp_names}
        module_reports: List[Dict[str, Any]] = []

        for m in modules:
            w0 = fb.get_tensor(base_map[m]).to(device, torch.float32)
            if w0.ndim != 2:
                raise ValueError(f"{m}: base tensor {base_map[m]} is not 2-D ({tuple(w0.shape)})")
            shape = (int(w0.shape[0]), int(w0.shape[1]))
            delta_s = _branch_delta_fp32(fl, keys_set, f"{m}.shared", shape, device)
            ds, dm = _load_module_dora(fl, keys_set, m, shape[0], num_experts, device)

            eff_deltas: List[torch.Tensor] = []
            for k in range(num_experts):
                delta_k = delta_s + _branch_delta_fp32(fl, keys_set, f"{m}.experts.{k}", shape, device)
                m_k = (ds + dm[k]) if (ds is not None and dm is not None) else ds
                dw_eff, _ = apply_dora_formula_fp32(w0, delta_k, m_k, formula=formula)
                if not bool(torch.isfinite(dw_eff).all()):
                    raise ValueError(f"{m} (expert {k}): non-finite effective delta")
                eff_deltas.append(dw_eff)

            A = eff_deltas[anchor_idx]
            targets: List[Tuple[str, torch.Tensor, int]] = [("anchor", A, sel_anchor_rank)]
            for k in range(num_experts):
                if k != anchor_idx:
                    targets.append((f"diff_{k}", eff_deltas[k] - A, sel_diff_rank))

            mod_entry: Dict[str, Any] = {"module": m, "category": category_of_lora_name(m), "shape": list(shape), "components": {}}
            for cname, mat, target_r in targets:
                U, S, Vh = torch.linalg.svd(mat.float(), full_matrices=False)
                e = S.pow(2)
                etot = e.sum().clamp_min(1e-30)
                for rk in cand_ranks:
                    comp_rank_curves[cname][rk].append(float((e[: min(rk, S.shape[0])].sum() / etot).item()))
                r_use = max(1, min(int(target_r), int(S.shape[0])))
                up, down, energy = svd_multi_rank_from_decomp(U, S, Vh, r_use, clamp_quantile=clamp_quantile)
                up_s = up.to(save_dtype).cpu().contiguous()
                down_s = down.to(save_dtype).cpu().contiguous()
                bundle_sd[f"{cname}.{m}.lora_up.weight"] = up_s
                bundle_sd[f"{cname}.{m}.lora_down.weight"] = down_s
                bundle_sd[f"{cname}.{m}.alpha"] = torch.tensor(float(r_use), dtype=torch.float32)

                recon = up_s.float() @ down_s.float()
                denom = mat.cpu().norm().clamp_min(1e-12)
                rel_err = 0.0 if float(mat.cpu().abs().max().item()) == 0.0 else float(((recon - mat.cpu()).norm() / denom).item())
                comp_energies[cname].append(energy)
                comp_recon_errs[cname].append(rel_err)
                mod_entry["components"][cname] = {
                    "rank": r_use,
                    "energy": round(energy, 6),
                    "post_cast_rel_error": round(rel_err, 6),
                }
            module_reports.append(mod_entry)

    slider_knots = []
    for k, kn in enumerate(knots_in):
        slider_knots.append(
            {
                "display": int(kn.get("display", k + 1)),
                "expert": k,
                "value": k - anchor_idx,
                "label": str(kn.get("label", f"expert_{k}")),
                "axis": kn.get("axis", rcfg.get("axis", "era")),
                "trigger": kn.get("trigger", ""),
                "component": None if k == anchor_idx else f"diff_{k}",
            }
        )

    components_meta: Dict[str, Any] = {}
    for cname in comp_names:
        es = comp_energies[cname]
        errs = comp_recon_errs[cname]
        components_meta[cname] = {
            "rank": sel_anchor_rank if cname == "anchor" else sel_diff_rank,
            "role": "anchor" if cname == "anchor" else "residual_diff",
            "expert": anchor_idx if cname == "anchor" else int(cname.split("_", 1)[1]),
            "mean_energy": round(sum(es) / max(1, len(es)), 6),
            "min_energy": round(min(es) if es else 1.0, 6),
            "max_post_cast_rel_error": round(max(errs) if errs else 0.0, 6),
            "energy_curve_mean": {
                str(rk): round(sum(vals) / max(1, len(vals)), 6)
                for rk, vals in comp_rank_curves[cname].items()
            },
        }

    axis_name = str(rcfg.get("axis", "era"))
    artist_name = str(rcfg.get("artist", ""))
    metadata = {
        "ss_slider_version": "1",
        "ss_slider_axis": axis_name,
        "ss_slider_mode": "piecewise",
        "ss_slider_artist": artist_name,
        "ss_slider_anchor_knot": str(anchor_knot),
        "ss_slider_knots": json.dumps(slider_knots, ensure_ascii=False, separators=(",", ":")),
        "ss_slider_components": json.dumps(components_meta, ensure_ascii=False, separators=(",", ":")),
        "ss_slider_base_sha256": base_sha,
        "ss_slider_sources": json.dumps(
            {"routed_lokr": os.path.basename(lora_path), "routed_lokr_sha256": lora_sha, "triggers": rcfg.get("triggers", [])},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "ss_slider_merge": json.dumps(
            {"formula": formula, "compute_dtype": "fp32", "save_precision": save_precision},
            separators=(",", ":"),
        ),
        "ss_base_model_version": lora_meta.get("ss_base_model_version", "anima"),
    }
    _atomic_save_safetensors(bundle_sd, out_path, metadata)

    exported_files: Dict[str, str] = {}
    if export_components_dir:
        exported_files = export_bundle_components(out_path, export_components_dir, overwrite=overwrite)

    full_report = {
        "mode": "slider-bundle",
        "source": os.path.basename(lora_path),
        "source_sha256": lora_sha,
        "base": os.path.basename(base_path),
        "base_sha256": base_sha,
        "out": out_path,
        "anchor_knot": int(anchor_knot),
        "anchor_rank": sel_anchor_rank,
        "diff_rank": sel_diff_rank,
        "formula": formula,
        "save_precision": save_precision,
        "modules": len(modules),
        "knots": slider_knots,
        "components": components_meta,
        "exported_component_files": exported_files,
        "per_module": module_reports,
    }
    _save_report(report_path, full_report)
    return full_report


def setup_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["bake-point", "slider-bundle"], help="Export mode")
    ap.add_argument("--lora", required=True, help="Input native routed-lokr .safetensors file")
    ap.add_argument("--base", required=True, help="Training base checkpoint .safetensors file")
    ap.add_argument("--out", required=True, help="Output .safetensors path")
    ap.add_argument("--pos", type=float, default=3.0, help="1-based era position (default A/B/C: 1..3; excludes sketch)")
    ap.add_argument("--expert", type=int, default=None, help="Bake one expert by 0-based id (3 = standalone sketch)")
    ap.add_argument("--shared_only", action="store_true", help="Bake only the shared adapter dW_S + m_S (bake-point)")
    ap.add_argument("--allow_extrapolate", action="store_true", help="Allow +-0.5 extrapolation outside [1, K]")
    ap.add_argument("--rank", type=int, default=128, help="SVD LoRA rank for --mode bake-point (default 128)")
    ap.add_argument("--format", choices=["lora", "diff"], default="lora", help="bake-point format: lora (SVD) or diff (lossless)")
    ap.add_argument("--anchor_knot", type=int, default=3, help="1-based anchor knot index for --mode slider-bundle (default 3)")
    ap.add_argument("--ranks", type=str, default="64,128", help="Comma-separated ranks for slider-bundle, e.g. '64,128' (diff,anchor)")
    ap.add_argument("--anchor_rank", type=int, default=None, help="Explicit override for anchor rank in slider-bundle")
    ap.add_argument("--diff_rank", type=int, default=None, help="Explicit override for residual diff rank in slider-bundle")
    ap.add_argument("--export_components_dir", type=str, default=None, help="Optional folder to also unpack standalone component LoRAs")
    ap.add_argument("--formula", choices=["lycoris"], default="lycoris", help="DoRA normaliser: ||V||_row")
    ap.add_argument("--clamp_quantile", type=float, default=0.0, help="Optional quantile clamp on SVD factors (0 = off)")
    ap.add_argument("--device", choices=["cpu"], default="cpu", help="CPU export only")
    ap.add_argument("--save_precision", choices=["fp16", "bf16", "float"], default="fp16", help="Output factor dtype (default: fp16)")
    ap.add_argument("--ignore_base_hash", action="store_true", help="Skip base_sha256 header match check")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing --out file")
    ap.add_argument("--report", type=str, default=None, help="Optional path to write JSON extraction/energy report")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = setup_parser()
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.mode == "bake-point":
        report = export_bake_point(
            args.lora,
            args.base,
            args.out,
            pos=args.pos,
            rank=args.rank,
            fmt=args.format,
            formula=args.formula,
            save_precision=args.save_precision,
            clamp_quantile=args.clamp_quantile,
            device=args.device,
            allow_extrapolate=args.allow_extrapolate,
            shared_only=args.shared_only,
            ignore_base_hash=args.ignore_base_hash,
            overwrite=args.overwrite,
            report_path=args.report,
            expert=args.expert,
        )
        print(
            f"[bake-point] saved {args.out} in {time.time() - t0:.1f}s | pos={report['pos']}"
            f" modules={report['modules']} mean_energy={report['mean_energy']:.4f}"
            f" min_energy={report['min_energy']:.4f} max_rel_err={report['max_post_cast_rel_error']:.5f}"
        )
        return report

    parsed_ranks = [int(s.strip()) for s in args.ranks.split(",") if s.strip()]
    report = export_slider_bundle(
        args.lora,
        args.base,
        args.out,
        anchor_knot=args.anchor_knot,
        ranks=parsed_ranks,
        anchor_rank=args.anchor_rank,
        diff_rank=args.diff_rank,
        formula=args.formula,
        save_precision=args.save_precision,
        clamp_quantile=args.clamp_quantile,
        device=args.device,
        ignore_base_hash=args.ignore_base_hash,
        overwrite=args.overwrite,
        report_path=args.report,
        export_components_dir=args.export_components_dir,
    )
    print(
        f"[slider-bundle] saved {args.out} in {time.time() - t0:.1f}s | anchor_knot={report['anchor_knot']}"
        f" ranks=(anchor={report['anchor_rank']}, diff={report['diff_rank']}) modules={report['modules']}"
    )
    for cname, cinfo in report["components"].items():
        print(
            f"  {cname:10s} r={cinfo['rank']:3d} mean_energy={cinfo['mean_energy']:.4f}"
            f" min_energy={cinfo['min_energy']:.4f} max_rel_err={cinfo['max_post_cast_rel_error']:.5f}"
        )
    return report


if __name__ == "__main__":
    main()
