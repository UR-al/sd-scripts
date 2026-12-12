# Routed-LoKr (network_args algo=routed-lokr; part of the LyCORIS fixed paths, on by default, not with --lycoris_stock):
# Shared LoKr adapter + K deterministic hard-routed expert adapters (low-rank LoKr or plain LoRA) + output-axis DoRA
# normalization over the combined direction V_e = W0 + dW_S + dW_e with m_e = m_S + delta_m_e.
#
# LyCORIS in site-packages is untouched: lycoris_algo_fixes.apply_module_patches() registers "routed-lokr" in
# lycoris.wrapper.network_module_dict in memory. algo=lokr and algo=tsm-lokr are not changed by anything in this file.
#
# Math per adapted Linear (base weight W0 [out, in], multiplier mu):
#   dW_S = scale_S * kron(w1_S, w2_S)                   (shared LoKr; w2_S starts at 0 -> dW_S = 0 at step 0)
#   dW_e = scale_e * kron(w1_e, w2_e)  or  scale_e * (up_e @ down_e)   for routed expert e in 0..K-1 (0 for e = -1)
#          (w2_b,e / w2_e / up_e starts at 0 -> dW_e = 0 at step 0)
#   V_e  = W0 + dW_S + dW_e                             (promoted to fp32; fp64 in fp64 precision tests)
#   m_e  = m_S + delta_m_e                              (m_S = ||W0||_row fp32, delta_m_e starts at 0 fp32)
#   D_e  = V_e * (m_e / (||V_e||_row + eps))            (dora_wd=True, wd_on_output=True; else D_e = V_e)
#   W_eff(mu) = W0 + mu * (D_e - W0)                    (mu = 0 runs the base layer exactly; mu = 1 is D_e)
#
# Saved keys per module (<prefix> = lora_unet_blocks_<i>_...):
#   <prefix>.shared.lokr_w1 (or _a/_b), .lokr_w2 (or _a/_b), .alpha
#   <prefix>.experts.<e>.lokr_w1, .lokr_w2_a, .lokr_w2_b (or .lokr_w2), .alpha
#       (or .lora_up.weight, .lora_down.weight, .alpha when expert_algo=lora)
#   <prefix>.dora_scale ([out, 1], fp32), <prefix>.expert_dora_delta ([K, out, 1], fp32)

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from library.elementwise_compile import ElementwiseChains
from library.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

ALGO = "routed-lokr"
SAVED_FORMAT = "routed-lokr-native"
METADATA_CONFIG_KEY = "ss_routed_lokr"
FORMAT_VERSION = 1

DEFAULT_TRIGGERS: Tuple[str, ...] = ("era_a", "era_b", "era_c", "doodle")
DEFAULT_LABELS: Tuple[str, ...] = ("~2021-09", "2021-10~2025-04", "2025-05~", "sketch")

_TRUE = ("true", "1", "yes", "on")
_FALSE = ("false", "0", "no", "off", "none", "")
_FLOATS = (torch.float32, torch.bfloat16, torch.float16, torch.float64)


def _err(en: str, ko: str) -> ValueError:
    return ValueError(f"routed-lokr: {en} / routed-lokr: {ko}")


def _bool(kw: dict, key: str, default: bool) -> bool:
    if key not in kw or kw[key] is None:
        return default
    v = kw[key]
    if isinstance(v, str):
        s = v.strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        raise _err(f"{key}={v!r} is not a boolean", f"{key}={v!r} 는 참/거짓 값이 아닙니다")
    return bool(v)


def _int(kw: dict, key: str, default: Optional[int]) -> Optional[int]:
    if key not in kw or kw[key] is None or (isinstance(kw[key], str) and kw[key].strip().lower() in ("", "none")):
        return default
    try:
        return int(float(kw[key]))
    except (TypeError, ValueError):
        raise _err(f"{key}={kw[key]!r} is not an integer", f"{key}={kw[key]!r} 는 정수가 아닙니다") from None


def _float_opt(kw: dict, key: str, default: Optional[float] = None) -> Optional[float]:
    if key not in kw or kw[key] is None or (isinstance(kw[key], str) and kw[key].strip().lower() in ("", "none")):
        return default
    try:
        return float(kw[key])
    except (TypeError, ValueError):
        raise _err(f"{key}={kw[key]!r} is not a number", f"{key}={kw[key]!r} 는 숫자가 아닙니다") from None


def _float(kw: dict, key: str, default: float) -> float:
    res = _float_opt(kw, key, default)
    return default if res is None else res


def _csv_tuple(raw: Any, key: str) -> Optional[Tuple[str, ...]]:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
            text = text[1:-1]
        items = tuple(s.strip().strip("'\"") for s in text.split(",") if s.strip().strip("'\""))
    elif isinstance(raw, (list, tuple)):
        items = tuple(str(s).strip() for s in raw if str(s).strip())
    else:
        raise _err(f"{key}={raw!r}: expected comma-separated strings", f"{key}={raw!r}: 쉼표로 구분된 문자열이어야 합니다")
    return items


# ======================================================================================================================
# configuration (network_args)
# ======================================================================================================================


@dataclass(frozen=True)
class RoutedLokrConfig:
    triggers: Tuple[str, ...] = DEFAULT_TRIGGERS
    labels: Tuple[str, ...] = DEFAULT_LABELS
    axis: str = "era"
    artist: str = ""
    strip_trigger: bool = True
    unmatched_policy: str = "error"  # "error", "shared_only" or "skip" (drop trigger-less images at dataset load)
    separator: str = "|||"
    shared_factor: int = 4
    shared_full_matrix: bool = True
    shared_decompose_both: bool = False
    shared_dim: int = 10000
    shared_alpha: float = 10000.0
    expert_algo: str = "lokr"  # "lokr" or "lora"
    expert_factor: int = 8
    expert_full_matrix: bool = False
    expert_decompose_both: bool = False
    expert_dim: int = 32
    expert_alpha: float = 32.0
    dora: bool = True
    wd_on_output: bool = True
    dora_mode: str = "per_expert"  # "per_expert" or "shared"
    shared_lr: Optional[float] = None
    expert_lr: Optional[float] = None
    expert_lr_ratio: float = 0.5
    # append mode (routed_parent=<routed-lokr file>, library/routed_lokr_append.py): experts 0..frozen_experts-1 are the
    # parent's (not built in memory, copied byte-exact at save), the shared branch and DoRA magnitudes are the parent's
    # and frozen; only the new experts frozen_experts..K-1 train.
    parent_path: str = ""
    frozen_experts: int = 0
    # shared from a plain LoKr (routed_shared_from=<LyCORIS LoKr+DoRA file>, library/routed_lokr_shared_from.py): the
    # file's LoKr factors and dora_scale are the shared branch and m_S, frozen; every expert trains.
    shared_from_path: str = ""
    # routed_group_steps (library/routed_group_steps.py): every optimizer step is gradient_accumulation_steps
    # micro-batches of one route; routed_expert_ratio (needs it): one weight per trainable expert, the extra
    # "boost" windows train that expert only (shared branch and dora_scale get no gradient)
    group_steps: bool = False
    expert_ratio: Optional[Tuple[float, ...]] = None
    # routed_expert_cap (needs routed_group_steps or routed_async_accum): one int per trainable expert, the most base
    # windows the expert gets in one epoch (0 = no cap); a capped expert trains on a rotating subset of its rows
    # (library/routed_group_steps.py)
    expert_cap: Optional[Tuple[int, ...]] = None
    # routed_expert_cap_rows (needs routed_group_steps or routed_async_accum): row/image-unit cap per trainable expert
    # (0 = no cap); converted to ceil(rows / group) windows so changing G_expert preserves image exposure per epoch.
    expert_cap_rows: Optional[Tuple[int, ...]] = None
    # routed_async_accum (library/routed_async_accum.py): mixed-route micro-step stream with per-branch async gradient
    # accumulation (shared steps every G_shared mixed images; each expert steps only when G_expert of its own images
    # accumulate), optional automatic early shared freeze, and per-group local LR warmup.
    async_accum: bool = False
    shared_accum: Optional[int] = None
    expert_accum: Optional[int] = None
    shared_freeze_steps: int = 0
    shared_freeze_epoch: int = 0
    local_warmup_steps: int = 0
    shared_order: str = "stratified"  # async Phase 1: original jitter, or "balanced" base windows

    @property
    def num_experts(self) -> int:
        return len(self.triggers)

    @property
    def trainable_experts(self) -> Tuple[int, ...]:
        return tuple(range(int(self.frozen_experts), self.num_experts))

    def is_frozen_expert(self, expert_id: int) -> bool:
        return 0 <= int(expert_id) < int(self.frozen_experts)

    @property
    def shared_frozen(self) -> bool:
        """The shared branch and m_S are loaded from a file and frozen (routed_parent or routed_shared_from)."""
        return bool(self.parent_path or self.shared_from_path)


_UNSUPPORTED_TRUE = (
    "bypass_mode", "use_scalar", "use_tucker", "use_cp", "use_conv_cp", "unbalanced_factorization",
    "rs_lora", "orthogonalize", "orthogonal_init", "nora", "nora_init", "torch_compile",
    "weight_noise_dynamic_sigma",
    "routed_stratified_loader",
)
_UNSUPPORTED_SET = ("svd_segment", "init_weights", "ggpo_beta", "ggpo_sigma", "weight_noise_sigma")
_UNSUPPORTED_POSITIVE = ("dropout", "rank_dropout", "module_dropout")


def parse_config(kw: dict) -> RoutedLokrConfig:
    """Validated RoutedLokrConfig from raw network_args (strings or typed values). Raises bilingual ValueError."""
    for key in _UNSUPPORTED_TRUE:
        if _bool(kw, key, False):
            raise _err(f"{key}=True is not supported", f"{key}=True 는 지원하지 않습니다")
    if "disable_conv_cp" in kw and not _bool(kw, "disable_conv_cp", True):
        raise _err("disable_conv_cp=False (Tucker) is not supported", "disable_conv_cp=False(Tucker) 는 지원하지 않습니다")
    for key in _UNSUPPORTED_SET:
        v = kw.get(key)
        if v is not None and not (isinstance(v, str) and v.strip().lower() in ("", "none")):
            raise _err(f"{key} is not supported", f"{key} 는 지원하지 않습니다")
    for key in _UNSUPPORTED_POSITIVE:
        if _float(kw, key, 0.0) > 0:
            raise _err(f"{key} > 0 is not supported (routed-lokr uses deterministic routing without dropout)",
                       f"{key} > 0 은 지원하지 않습니다(routed-lokr 는 드롭아웃을 쓰지 않습니다)")

    parent_path = str(kw.get("routed_parent", "") or "").strip().strip("'\"")
    if parent_path.lower() == "none":
        parent_path = ""
    shared_from = str(kw.get("routed_shared_from", "") or "").strip().strip("'\"")
    if shared_from.lower() == "none":
        shared_from = ""
    if parent_path and shared_from:
        raise _err("routed_shared_from and routed_parent cannot be combined (routed_parent already brings its own shared"
                   " branch)",
                   "routed_shared_from 와 routed_parent 는 함께 쓸 수 없습니다(routed_parent 가 이미 공통 가지를 가져옴)")

    triggers = _csv_tuple(kw.get("routed_triggers", kw.get("triggers")), "routed_triggers")
    if parent_path:
        # append mode: routed_triggers lists only the NEW triggers; the parent's come first (merged below)
        if not triggers:
            raise _err("routed_parent needs the new triggers in routed_triggers (the parent's are read from the file)",
                       "routed_parent 를 쓰면 routed_triggers 에 새 트리거만 적어야 합니다(부모 트리거는 파일에서 읽음)")
    else:
        if triggers is None:
            triggers = DEFAULT_TRIGGERS
        if len(triggers) < 2:
            raise _err(f"routed_triggers={list(triggers)}: need at least 2 triggers",
                       f"routed_triggers={list(triggers)}: 트리거가 최소 2개 이상 필요합니다")
    if len(set(triggers)) != len(triggers):
        raise _err(f"routed_triggers={list(triggers)}: duplicate triggers are not allowed",
                   f"routed_triggers={list(triggers)}: 중복된 트리거가 있습니다")

    labels = _csv_tuple(kw.get("routed_labels", kw.get("labels")), "routed_labels")
    if labels is None and parent_path:
        labels_given = False
        labels = tuple(f"expert_{i}" for i in range(len(triggers)))  # renumbered after the parent's below
    elif labels is None:
        labels_given = False
        labels = DEFAULT_LABELS if len(triggers) == len(DEFAULT_LABELS) else tuple(f"expert_{i}" for i in range(len(triggers)))
    else:
        labels_given = True
    if len(labels) != len(triggers):
        raise _err(f"routed_labels has {len(labels)} entries, expected {len(triggers)} (matching triggers)",
                   f"routed_labels 개수({len(labels)})가 트리거 개수({len(triggers)})와 다릅니다")

    axis = str(kw.get("routed_axis", "era") or "era").strip()
    artist = str(kw.get("routed_artist", "") or "").strip()
    if artist and artist in triggers:
        raise _err(f"routed_artist={artist!r} cannot also be one of routed_triggers",
                   f"공통 작가 토큰({artist!r})은 라우팅 트리거와 겹칠 수 없습니다")

    strip_trigger = _bool(kw, "routed_strip_trigger", True)
    unmatched = str(kw.get("routed_unmatched", kw.get("unmatched_policy", "error")) or "error").strip().lower()
    if unmatched not in ("error", "shared_only", "skip"):
        raise _err(f"routed_unmatched={unmatched!r}: use 'error', 'shared_only' or 'skip'",
                   f"routed_unmatched={unmatched!r}: 'error', 'shared_only', 'skip' 만 쓸 수 있습니다")
    separator = str(kw.get("routed_separator", "|||"))

    base_factor = _int(kw, "factor", 4)
    shared_factor = _int(kw, "shared_factor", base_factor)
    shared_full_matrix = _bool(kw, "shared_full_matrix", _bool(kw, "full_matrix", True))
    shared_decompose_both = _bool(kw, "shared_decompose_both", _bool(kw, "decompose_both", False))
    shared_dim = _int(kw, "shared_dim", 10000)
    shared_alpha = _float(kw, "shared_alpha", float(shared_dim))
    if shared_factor == 0 or shared_factor < -1:
        raise _err(f"shared_factor={shared_factor}: use -1 or a positive integer",
                   f"shared_factor={shared_factor}: -1 또는 양의 정수만 쓸 수 있습니다")
    if shared_dim < 1:
        raise _err(f"shared_dim={shared_dim}: must be >= 1", f"shared_dim={shared_dim}: 1 이상이어야 합니다")

    expert_algo = str(kw.get("expert_algo", "lokr") or "lokr").strip().lower()
    if expert_algo not in ("lokr", "lora"):
        raise _err(f"expert_algo={expert_algo!r}: use 'lokr' or 'lora'",
                   f"expert_algo={expert_algo!r}: 'lokr' 또는 'lora' 만 쓸 수 있습니다")
    expert_factor = _int(kw, "expert_factor", 8)
    if expert_algo == "lokr" and (expert_factor == 0 or expert_factor < -1):
        raise _err(f"expert_factor={expert_factor}: use -1 or a positive integer",
                   f"expert_factor={expert_factor}: -1 또는 양의 정수만 쓸 수 있습니다")
    expert_full_matrix = _bool(kw, "expert_full_matrix", False)
    expert_decompose_both = _bool(kw, "expert_decompose_both", False)
    default_expert_dim = 32 if expert_algo == "lokr" else 24
    expert_dim = _int(kw, "expert_dim", default_expert_dim)
    if expert_dim is None or expert_dim < 1:
        raise _err(f"expert_dim={expert_dim}: must be >= 1", f"expert_dim={expert_dim}: 1 이상이어야 합니다")
    expert_alpha = _float(kw, "expert_alpha", float(expert_dim))
    if expert_alpha <= 0:
        raise _err(f"expert_alpha={expert_alpha}: must be > 0", f"expert_alpha={expert_alpha}: 0보다 커야 합니다")

    dora = _bool(kw, "dora_wd", True)
    wd_on_output = _bool(kw, "wd_on_output", True)
    if dora and not wd_on_output:
        raise _err("wd_on_output=False is not supported (routed-lokr normalises output rows)",
                   "wd_on_output=False 는 지원하지 않습니다(출력 행 정규화 전용)")
    dora_mode = str(kw.get("dora_mode", "per_expert") or "per_expert").strip().lower()
    if dora_mode not in ("per_expert", "shared"):
        raise _err(f"dora_mode={dora_mode!r}: use 'per_expert' or 'shared'",
                   f"dora_mode={dora_mode!r}: 'per_expert' 또는 'shared' 만 쓸 수 있습니다")

    shared_lr = _float_opt(kw, "shared_lr", None)
    expert_lr = _float_opt(kw, "expert_lr", None)
    expert_lr_ratio = _float(kw, "expert_lr_ratio", 0.5)
    if shared_lr is not None and shared_lr <= 0:
        raise _err(f"shared_lr={shared_lr}: must be > 0", f"shared_lr={shared_lr}: 0보다 커야 합니다")
    if expert_lr is not None and expert_lr <= 0:
        raise _err(f"expert_lr={expert_lr}: must be > 0", f"expert_lr={expert_lr}: 0보다 커야 합니다")
    if expert_lr_ratio <= 0:
        raise _err(f"expert_lr_ratio={expert_lr_ratio}: must be > 0", f"expert_lr_ratio={expert_lr_ratio}: 0보다 커야 합니다")

    group_steps = _bool(kw, "routed_group_steps", False)
    async_accum = _bool(kw, "routed_async_accum", False)
    if group_steps and async_accum:
        raise _err(
            "routed_async_accum=true cannot be combined with routed_group_steps=true (choose one step mode)",
            "routed_async_accum=true 는 routed_group_steps=true 와 함께 쓸 수 없습니다(둘 중 하나만 선택하세요)",
        )

    shared_order = str(kw.get("routed_shared_order", "stratified")).strip().lower()
    if shared_order not in ("stratified", "balanced"):
        raise _err(
            f"routed_shared_order={shared_order!r}: use 'stratified' or 'balanced'",
            f"routed_shared_order={shared_order!r}: 'stratified' 또는 'balanced' 만 쓸 수 있습니다",
        )
    if "routed_shared_order" in kw and not async_accum:
        raise _err(
            "routed_shared_order needs routed_async_accum=true",
            "routed_shared_order 는 routed_async_accum=true 와 함께만 쓸 수 있습니다",
        )
    shared_accum = _int(kw, "routed_shared_accum", None)
    if shared_accum is not None:
        if not async_accum:
            raise _err(
                "routed_shared_accum needs routed_async_accum=true",
                "routed_shared_accum 는 routed_async_accum=true 와 함께만 쓸 수 있습니다",
            )
        if shared_accum < 1:
            raise _err(
                f"routed_shared_accum={shared_accum}: must be >= 1",
                f"routed_shared_accum={shared_accum}: 1 이상이어야 합니다",
            )

    expert_accum = _int(kw, "routed_expert_accum", None)
    if expert_accum is not None:
        if not async_accum:
            raise _err(
                "routed_expert_accum needs routed_async_accum=true",
                "routed_expert_accum 는 routed_async_accum=true 와 함께만 쓸 수 있습니다",
            )
        if expert_accum < 1:
            raise _err(
                f"routed_expert_accum={expert_accum}: must be >= 1",
                f"routed_expert_accum={expert_accum}: 1 이상이어야 합니다",
            )

    shared_freeze_steps = _int(kw, "routed_shared_freeze_steps", 0) or 0
    shared_freeze_epoch = _int(kw, "routed_shared_freeze_epoch", 0) or 0
    if shared_freeze_steps < 0:
        raise _err(
            f"routed_shared_freeze_steps={shared_freeze_steps}: must be >= 0",
            f"routed_shared_freeze_steps={shared_freeze_steps}: 0 이상이어야 합니다",
        )
    if shared_freeze_epoch < 0:
        raise _err(
            f"routed_shared_freeze_epoch={shared_freeze_epoch}: must be >= 0",
            f"routed_shared_freeze_epoch={shared_freeze_epoch}: 0 이상이어야 합니다",
        )
    if shared_freeze_steps > 0 and shared_freeze_epoch > 0:
        raise _err(
            "specify at most one of routed_shared_freeze_steps and routed_shared_freeze_epoch",
            "routed_shared_freeze_steps 와 routed_shared_freeze_epoch 는 둘 중 하나만 지정할 수 있습니다",
        )
    if (shared_freeze_steps > 0 or shared_freeze_epoch > 0) and (parent_path or shared_from):
        raise _err(
            "routed_shared_freeze_steps/epoch cannot be used with routed_parent or routed_shared_from"
            " (the shared branch is already frozen)",
            "routed_shared_freeze_steps/epoch 는 routed_parent / routed_shared_from 과 함께 쓸 수 없습니다"
            "(공통 브랜치가 이미 동결 상태입니다)",
        )

    local_warmup_steps = _int(kw, "routed_local_warmup_steps", 0) or 0
    if local_warmup_steps < 0:
        raise _err(
            f"routed_local_warmup_steps={local_warmup_steps}: must be >= 0",
            f"routed_local_warmup_steps={local_warmup_steps}: 0 이상이어야 합니다",
        )
    if local_warmup_steps > 0 and not async_accum:
        raise _err(
            "routed_local_warmup_steps needs routed_async_accum=true",
            "routed_local_warmup_steps 는 routed_async_accum=true 와 함께만 쓸 수 있습니다",
        )

    raw_ratio = kw.get("routed_expert_ratio")
    tokens: List[str] = []
    if isinstance(raw_ratio, str):
        text = raw_ratio.strip()
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
            text = text[1:-1]
        if text.strip() and text.strip().lower() != "none":
            tokens = [s.strip().strip("'\"") for s in text.split(",")]
    elif isinstance(raw_ratio, (list, tuple)):
        tokens = [str(s).strip() for s in raw_ratio]
    if any(not t for t in tokens):
        raise _err(f"routed_expert_ratio={raw_ratio!r}: an empty weight (e.g. '1,,2' or a trailing comma)",
                   f"routed_expert_ratio={raw_ratio!r}: 빈 가중치가 있습니다(예: '1,,2' 또는 끝의 쉼표)")
    ratio_items = _csv_tuple(raw_ratio, "routed_expert_ratio")
    expert_ratio: Optional[Tuple[float, ...]] = None
    if ratio_items is not None and not (len(ratio_items) == 1 and ratio_items[0].lower() == "none"):
        try:
            expert_ratio = tuple(float(s) for s in ratio_items)
        except ValueError:
            raise _err(f"routed_expert_ratio={kw.get('routed_expert_ratio')!r}: expected comma-separated numbers",
                       f"routed_expert_ratio={kw.get('routed_expert_ratio')!r}: 쉼표로 구분된 숫자여야 합니다") from None
        if not all(math.isfinite(w) and w > 0 for w in expert_ratio):
            raise _err(f"routed_expert_ratio={list(expert_ratio)}: every weight must be a finite number > 0",
                       f"routed_expert_ratio={list(expert_ratio)}: 모든 가중치는 0보다 큰 유한한 수여야 합니다")
        if not (group_steps or async_accum):
            raise _err("routed_expert_ratio needs routed_group_steps=true (or routed_async_accum=true; the ratio is counted in grouped steps)",
                       "routed_expert_ratio 는 routed_group_steps=true 또는 routed_async_accum=true 와 함께만 쓸 수 있습니다(비율을 묶음 스텝으로 셉니다)")

    raw_cap = kw.get("routed_expert_cap")
    cap_tokens: List[str] = []  # the same token rules as routed_expert_ratio: quotes stripped, str or list
    if isinstance(raw_cap, str):
        text = raw_cap.strip()
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
            text = text[1:-1]
        if text.strip() and text.strip().lower() != "none":
            cap_tokens = [s.strip().strip("'\"") for s in text.split(",")]
    elif isinstance(raw_cap, (list, tuple)):
        cap_tokens = [str(s).strip().strip("'\"") for s in raw_cap]
    if any(not t for t in cap_tokens):
        raise _err(f"routed_expert_cap={raw_cap!r}: an empty value (e.g. '70,,70' or a trailing comma)",
                   f"routed_expert_cap={raw_cap!r}: 빈 값이 있습니다(예: '70,,70' 또는 끝의 쉼표)")
    cap_items = _csv_tuple(raw_cap, "routed_expert_cap")
    expert_cap: Optional[Tuple[int, ...]] = None
    # routed_expert_cap_rows (needs routed_group_steps or routed_async_accum): row/image-unit cap per trainable expert
    # (0 = no cap); converted to ceil(rows / group) windows so changing G_expert preserves image exposure per epoch.
    expert_cap_rows: Optional[Tuple[int, ...]] = None
    if cap_items is not None and not (len(cap_items) == 1 and cap_items[0].lower() == "none"):
        try:
            expert_cap = tuple(int(s) for s in cap_items)
        except ValueError:
            raise _err(f"routed_expert_cap={raw_cap!r}: expected comma-separated whole numbers (0 = no cap)",
                       f"routed_expert_cap={raw_cap!r}: 쉼표로 구분된 정수여야 합니다(0 = 상한 없음)") from None
        if any(c < 0 for c in expert_cap):
            raise _err(f"routed_expert_cap={list(expert_cap)}: every value must be >= 0 (0 = no cap)",
                       f"routed_expert_cap={list(expert_cap)}: 모든 값은 0 이상이어야 합니다(0 = 상한 없음)")
        if not any(expert_cap):
            expert_cap = None  # all 0: no cap anywhere, the same as leaving the key out (also without group steps)
        elif not (group_steps or async_accum):
            raise _err("routed_expert_cap needs routed_group_steps=true (or routed_async_accum=true; the cap is counted in grouped steps)",
                       "routed_expert_cap 는 routed_group_steps=true 또는 routed_async_accum=true 와 함께만 쓸 수 있습니다(상한을 묶음 스텝으로 셉니다)")

    raw_cap_rows = kw.get("routed_expert_cap_rows")
    cap_rows_tokens: List[str] = []
    if isinstance(raw_cap_rows, str):
        text = raw_cap_rows.strip()
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
            text = text[1:-1]
        if text.strip() and text.strip().lower() != "none":
            cap_rows_tokens = [s.strip().strip("'\"") for s in text.split(",")]
    elif isinstance(raw_cap_rows, (list, tuple)):
        cap_rows_tokens = [str(s).strip().strip("'\"") for s in raw_cap_rows]
    if any(not t for t in cap_rows_tokens):
        raise _err(f"routed_expert_cap_rows={raw_cap_rows!r}: an empty value (e.g. '700,,700' or a trailing comma)",
                   f"routed_expert_cap_rows={raw_cap_rows!r}: 빈 값이 있습니다(예: '700,,700' 또는 끝의 쉼표)")
    cap_rows_items = _csv_tuple(raw_cap_rows, "routed_expert_cap_rows")
    expert_cap_rows: Optional[Tuple[int, ...]] = None
    if cap_rows_items is not None and not (len(cap_rows_items) == 1 and cap_rows_items[0].lower() == "none"):
        try:
            expert_cap_rows = tuple(int(s) for s in cap_rows_items)
        except ValueError:
            raise _err(f"routed_expert_cap_rows={raw_cap_rows!r}: expected comma-separated whole numbers (0 = no cap)",
                       f"routed_expert_cap_rows={raw_cap_rows!r}: 쉼표로 구분된 정수여야 합니다(0 = 상한 없음)") from None
        if any(c < 0 for c in expert_cap_rows):
            raise _err(f"routed_expert_cap_rows={list(expert_cap_rows)}: every value must be >= 0 (0 = no cap)",
                       f"routed_expert_cap_rows={list(expert_cap_rows)}: 모든 값은 0 이상이어야 합니다(0 = 상한 없음)")
        if not any(expert_cap_rows):
            expert_cap_rows = None
        else:
            if not (group_steps or async_accum):
                raise _err(
                    "routed_expert_cap_rows needs routed_group_steps=true (or routed_async_accum=true)",
                    "routed_expert_cap_rows 는 routed_group_steps=true 또는 routed_async_accum=true 와 함께만 쓸 수 있습니다",
                )
            if expert_cap is not None:
                raise _err(
                    "specify at most one of routed_expert_cap (windows) and routed_expert_cap_rows (rows/images)",
                    "routed_expert_cap(묶음 수) 과 routed_expert_cap_rows(장수) 는 둘 중 하나만 지정할 수 있습니다",
                )

    values: Dict[str, Any] = dict(
        triggers=triggers,
        labels=labels,
        axis=axis,
        artist=artist,
        strip_trigger=strip_trigger,
        unmatched_policy=unmatched,
        separator=separator,
        shared_factor=int(shared_factor),
        shared_full_matrix=shared_full_matrix,
        shared_decompose_both=shared_decompose_both,
        shared_dim=int(shared_dim),
        shared_alpha=float(shared_alpha),
        expert_algo=expert_algo,
        expert_factor=int(expert_factor),
        expert_full_matrix=expert_full_matrix,
        expert_decompose_both=expert_decompose_both,
        expert_dim=int(expert_dim),
        expert_alpha=float(expert_alpha),
        dora=dora,
        wd_on_output=wd_on_output,
        dora_mode=dora_mode,
        shared_lr=shared_lr,
        expert_lr=expert_lr,
        expert_lr_ratio=float(expert_lr_ratio),
        group_steps=group_steps,
        expert_ratio=expert_ratio,
        expert_cap=expert_cap,
        expert_cap_rows=expert_cap_rows,
        async_accum=async_accum,
        shared_order=shared_order,
        shared_accum=shared_accum,
        expert_accum=expert_accum,
        shared_freeze_steps=int(shared_freeze_steps),
        shared_freeze_epoch=int(shared_freeze_epoch),
        local_warmup_steps=int(local_warmup_steps),
    )
    if parent_path:
        from library import routed_lokr_append

        values = routed_lokr_append.merge_parent_config(kw, values, parent_path, labels_given=labels_given)
        if values["artist"] and values["artist"] in values["triggers"]:
            raise _err(f"routed_artist={values['artist']!r} cannot also be one of routed_triggers",
                       f"공통 작가 토큰({values['artist']!r})은 라우팅 트리거와 겹칠 수 없습니다")
    if shared_from:
        from library import routed_lokr_shared_from

        values = routed_lokr_shared_from.merge_shared_from_config(kw, values, shared_from)
    if expert_ratio is not None:
        trainable = list(values["triggers"][int(values.get("frozen_experts", 0) or 0):])
        if len(expert_ratio) != len(trainable):
            raise _err(f"routed_expert_ratio has {len(expert_ratio)} weights, expected {len(trainable)}: one per trainable"
                       f" expert {trainable}" + (" (append mode: the parent's frozen experts are not counted)"
                                                  if values.get("frozen_experts") else ""),
                       f"routed_expert_ratio 의 가중치 개수({len(expert_ratio)})가 학습하는 전문가 수({len(trainable)},"
                       f" {trainable})와 다릅니다" + (" (추가 학습: 얼린 부모 전문가는 세지 않음)"
                                                   if values.get("frozen_experts") else ""))
    if expert_cap is not None:
        trainable = list(values["triggers"][int(values.get("frozen_experts", 0) or 0):])
        if len(expert_cap) != len(trainable):
            raise _err(f"routed_expert_cap has {len(expert_cap)} values, expected {len(trainable)}: one per trainable"
                       f" expert {trainable}" + (" (append mode: the parent's frozen experts are not counted)"
                                                  if values.get("frozen_experts") else ""),
                       f"routed_expert_cap 의 값 개수({len(expert_cap)})가 학습하는 전문가 수({len(trainable)},"
                       f" {trainable})와 다릅니다" + (" (추가 학습: 얼린 부모 전문가는 세지 않음)"
                                                   if values.get("frozen_experts") else ""))
    if expert_cap_rows is not None:
        trainable = list(values["triggers"][int(values.get("frozen_experts", 0) or 0):])
        if len(expert_cap_rows) != len(trainable):
            raise _err(f"routed_expert_cap_rows has {len(expert_cap_rows)} values, expected {len(trainable)}: one per trainable"
                       f" expert {trainable}" + (" (append mode: the parent's frozen experts are not counted)"
                                                  if values.get("frozen_experts") else ""),
                       f"routed_expert_cap_rows 의 값 개수({len(expert_cap_rows)})가 학습하는 전문가 수({len(trainable)},"
                       f" {trainable})와 다릅니다" + (" (추가 학습: 얼린 부모 전문가는 세지 않음)"
                                                   if values.get("frozen_experts") else ""))
    return RoutedLokrConfig(**values)


ACTIVE_CONFIG: Optional[RoutedLokrConfig] = None


def set_active_config(cfg: Optional[RoutedLokrConfig]) -> None:
    global ACTIVE_CONFIG
    ACTIVE_CONFIG = cfg


def config_from_args(args) -> Optional[RoutedLokrConfig]:
    """Parse RoutedLokrConfig from trainer CLI/TOML args when network_module is LyCORIS and algo=routed-lokr."""
    if getattr(args, "lycoris_stock", False):
        return None
    if not str(getattr(args, "network_module", "") or "").startswith("lycoris"):
        return None
    raw: Dict[str, Any] = {}
    for item in getattr(args, "network_args", None) or []:
        if isinstance(item, str) and "=" in item:
            k, v = item.split("=", 1)
            raw[k.strip()] = v.strip()
    if str(raw.get("algo", "") or "").strip().lower() != ALGO:
        return None
    return parse_config(raw)


# ======================================================================================================================
# caption trigger parser & stripper
# ======================================================================================================================


def parse_caption_trigger(
    caption: str,
    cfg: RoutedLokrConfig,
    *,
    path: str = "<caption>",
    sep_override: Optional[str] = None,
    tag_sep: str = ",",
    allow_unmatched: Optional[bool] = None,
) -> Tuple[int, str]:
    """Inspect the fixed head before the first `|||`, resolve exact routing trigger -> expert index in 0..K-1 (or -1
    when unmatched is allowed), and optionally strip ONLY the routing trigger while keeping shared tags like the artist tag.

    Non-empty lines in a multi-line caption are variants: each must have the same single trigger, even when a
    single-line unmatched caption is allowed. Preserve blank lines and strip the trigger from every variant.
    Raises ValueError with `path` when a variant has missing, multiple, or conflicting triggers."""
    text = caption or ""
    lines = text.splitlines(keepends=True)
    if len(lines) > 1:
        route = None
        stripped_lines = []
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                stripped_lines.append(line)
                continue
            body = line.rstrip("\r\n")
            expert_id, stripped = parse_caption_trigger(
                body, cfg, path=f"{path} (line {line_number})", sep_override=sep_override,
                tag_sep=tag_sep, allow_unmatched=False,
            )
            if route is not None and expert_id != route:
                raise _err(
                    f"conflicting routing triggers in {path} (line {line_number}): expected {cfg.triggers[route]!r},"
                    f" got {cfg.triggers[expert_id]!r}",
                    f"{path}: {line_number}번째 줄의 라우팅 트리거가 다른 줄과 다릅니다",
                )
            route = expert_id
            stripped_lines.append(stripped + line[len(body):])
        if route is not None:
            return route, "".join(stripped_lines)
    sep = sep_override if (sep_override is not None and sep_override != "") else cfg.separator
    tag_sep = tag_sep or ","
    if sep and sep in text:
        head, tail = text.split(sep, 1)
        has_sep = True
    else:
        head, tail = text, ""
        has_sep = False

    tokens = [t.strip() for t in head.split(tag_sep) if t.strip()]
    trig_map = {tr: idx for idx, tr in enumerate(cfg.triggers)}
    matched = [(tok, trig_map[tok]) for tok in tokens if tok in trig_map]

    if len(matched) >= 2:
        found = [m[0] for m in matched]
        raise _err(
            f"multiple routing triggers {found} before {sep!r} in {path}",
            f"{path}: {sep!r} 앞에 라우팅 트리거가 2개 이상({found}) 매칭됐습니다",
        )
    if len(matched) == 0:
        can_unmatch = (cfg.unmatched_policy in ("shared_only", "skip")) if allow_unmatched is None else bool(allow_unmatched)
        if can_unmatch:
            return -1, text
        raise _err(
            f"no routing trigger (expected one of {list(cfg.triggers)} before {sep!r}) in {path}",
            f"{path}: {sep!r} 앞에 라우팅 트리거({list(cfg.triggers)})가 하나도 없습니다",
        )

    trig_tok, expert_id = matched[0]
    if not cfg.strip_trigger:
        return expert_id, text

    kept = [tok for tok in tokens if tok != trig_tok]
    joiner = f"{tag_sep} " if not tag_sep.endswith(" ") else tag_sep
    new_head = joiner.join(kept)
    if has_sep:
        tail_clean = tail.lstrip(" ")
        tail_part = f" {tail_clean}" if tail_clean else ""
        if new_head:
            stripped = f"{new_head} {sep}{tail_part}"
        else:
            stripped = f"{sep}{tail_part}"
    else:
        stripped = new_head
    return expert_id, stripped


def resolve_dataset_route_triggers(dataset_group: Any, cfg: RoutedLokrConfig) -> Dict[str, int]:
    """Validate and resolve `info.route_expert_id` (and strip the trigger from `info.caption` in memory when
    `cfg.strip_trigger` is True) across every dataset in `dataset_group`. Collects up to 20 bad files before raising."""
    datasets = getattr(dataset_group, "datasets", None) or [dataset_group]
    counts: Counter = Counter()
    errors: List[str] = []
    seen_infos: set = set()
    skip = cfg.unmatched_policy == "skip"
    skipped_infos: set = set()
    skipped_rows = 0  # with repeats
    drops: List[Tuple[Any, Any, List[Any]]] = []  # (dataset, its image source, image keys without a trigger)

    for ds in datasets:
        src = getattr(ds, "dreambooth_dataset_delegate", None) or ds
        image_data = getattr(src, "image_data", None) or {}
        image_to_subset = getattr(src, "image_to_subset", None) or {}
        drop_keys: List[Any] = []
        for image_key, info in image_data.items():
            if id(info) in seen_infos:
                if id(info) in skipped_infos:
                    drop_keys.append(image_key)
                continue
            seen_infos.add(id(info))
            subset = image_to_subset.get(image_key)
            sep_override = getattr(subset, "keep_tokens_separator", None) if subset is not None else None
            tag_sep = getattr(subset, "caption_separator", ",") if subset is not None else ","
            file_label = getattr(info, "absolute_path", None) or str(image_key)
            try:
                expert_id, stripped = parse_caption_trigger(
                    getattr(info, "caption", "") or "",
                    cfg,
                    path=file_label,
                    sep_override=sep_override or cfg.separator,
                    tag_sep=tag_sep or ",",
                )
            except ValueError as exc:
                if len(errors) < 20:
                    errors.append(str(exc))
                continue
            if cfg.is_frozen_expert(expert_id):
                # append mode: the parent's experts are frozen and not even built, so these images would train nothing
                if len(errors) < 20:
                    errors.append(str(_err(
                        f"{file_label}: trigger {cfg.triggers[expert_id]!r} belongs to the frozen parent file"
                        f" (this run trains only {list(cfg.triggers[cfg.frozen_experts:])}); move the image out of the dataset",
                        f"{file_label}: 트리거 {cfg.triggers[expert_id]!r} 는 얼린 부모 파일의 작가입니다"
                        f"(이번 학습은 {list(cfg.triggers[cfg.frozen_experts:])} 만). 이 그림을 데이터셋에서 빼세요",
                    )))
                continue
            if expert_id < 0 and skip:
                # routed_unmatched=skip: the image leaves the dataset below (no route, nothing trains on it)
                skipped_infos.add(id(info))
                skipped_rows += int(getattr(info, "num_repeats", 1) or 1)
                drop_keys.append(image_key)
                continue

            info.route_expert_id = expert_id
            if cfg.strip_trigger and stripped != info.caption:
                info.caption = stripped
                # Refresh derived caption fields if any caller pre-built them before resolving routes.
                if getattr(info, "cache_caption", None) is not None and subset is not None and hasattr(src, "process_caption_canonical"):
                    info.cache_caption = src.process_caption_canonical(subset, info.caption)
                if getattr(info, "caption_variants", None) is not None:
                    info.caption_variants = None
            key_name = cfg.triggers[expert_id] if expert_id >= 0 else "shared_only"
            counts[key_name] += 1
        if drop_keys:
            drops.append((ds, src, drop_keys))

    if errors:
        joined = "\n  ".join(errors)
        raise ValueError(f"routed-lokr caption trigger check failed ({len(errors)} error(s)):\n  {joined}")

    summary = {tr: int(counts.get(tr, 0)) for tr in cfg.triggers}
    if counts.get("shared_only"):
        summary["shared_only"] = int(counts["shared_only"])
    if skipped_infos:
        _drop_unmatched_rows(dataset_group, drops)
        summary["skipped"] = len(skipped_infos)
        logger.info(
            f"routed-lokr: routed_unmatched=skip - {len(skipped_infos)} images ({skipped_rows} rows with repeats) without"
            f" a routing trigger were removed from the dataset (buckets rebuilt) / 라우팅 트리거가 없는 그림"
            f" {len(skipped_infos)}개(반복 포함 {skipped_rows}행)를 데이터셋에서 뺐습니다(버킷 다시 만듦)"
        )
    logger.info(
        f"routed-lokr: resolved triggers on {sum(v for k, v in summary.items() if k != 'skipped')} images: {summary}"
        f" (strip_trigger={cfg.strip_trigger})"
    )
    return summary


def _drop_unmatched_rows(dataset_group: Any, drops: Sequence[Tuple[Any, Any, List[Any]]]) -> None:
    """routed_unmatched=skip: remove the rows from each dataset (image counts, subset counts), rebuild the buckets of
    datasets that already built them, and refresh the dataset group's index."""
    for ds, src, keys in drops:
        image_data = src.image_data
        image_to_subset = getattr(src, "image_to_subset", None)
        for key in keys:
            info = image_data.pop(key, None)
            if info is None:
                continue
            subset = image_to_subset.pop(key, None) if isinstance(image_to_subset, dict) else None
            repeats = int(getattr(info, "num_repeats", 1) or 1)
            attr = ("num_reg_images" if getattr(info, "is_reg", False)
                    else "num_val_images" if getattr(info, "is_val", False) else "num_train_images")
            if isinstance(getattr(src, attr, None), int):
                setattr(src, attr, max(0, getattr(src, attr) - repeats))
            if subset is not None and isinstance(getattr(subset, "img_count", None), int):
                subset.img_count = max(0, subset.img_count - 1)
        if not image_data:
            raise _err("routed_unmatched=skip removed every image of a dataset (no caption has a routing trigger)",
                       "routed_unmatched=skip 으로 데이터셋의 모든 그림이 빠졌습니다(라우팅 트리거가 있는 캡션이 없음)")
        if hasattr(src, "buckets_indices") and hasattr(ds, "make_buckets"):
            manager = getattr(src, "bucket_manager", None)
            if manager is not None:  # make_buckets reuses an existing manager and appends to its bucket lists
                for bucket in manager.buckets:
                    bucket.clear()
            ds.make_buckets()
        if ds is not src:
            for attr in ("num_train_images", "num_reg_images", "num_val_images"):
                if hasattr(src, attr):
                    setattr(ds, attr, getattr(src, attr))
    group_datasets = getattr(dataset_group, "datasets", None)
    if group_datasets and hasattr(dataset_group, "cumulative_sizes"):
        dataset_group.cumulative_sizes = torch.utils.data.ConcatDataset.cumsum(group_datasets)
        if hasattr(dataset_group, "image_data"):
            dataset_group.image_data = {}
            for d in group_datasets:
                dataset_group.image_data.update(d.image_data)
        for attr in ("num_train_images", "num_reg_images", "num_val_images"):
            if hasattr(dataset_group, attr):
                setattr(dataset_group, attr, sum(int(getattr(d, attr, 0) or 0) for d in group_datasets))


# ======================================================================================================================
# math & branches
# ======================================================================================================================


def kron4(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """torch.kron(w1 [a, c], w2 [b, d]) -> [a*b, c*d] as one broadcast multiply (bit-identical, fuses under compile)."""
    a, c = w1.shape
    b, d = w2.shape
    return (w1[:, None, :, None] * w2[None, :, None, :]).reshape(a * b, c * d)


def _rebuild_routed_lokr(W0, delta_s, delta_e, m_s, dm_e, eps, mu: float, out_dtype):
    """Merged weight W0 + mu * (D_{m_e}(W0 + delta_s + delta_e) - W0), cast to out_dtype."""
    delta = delta_s.float() if delta_s.dtype in (torch.float16, torch.bfloat16) else delta_s
    if delta_e is not None:
        delta = delta + delta_e.to(delta.dtype)
    V = W0 + delta  # bf16/fp16 + fp32 -> exact fp32 upcast; fp64 stays fp64
    if m_s is not None:
        m_e = m_s if dm_e is None else (m_s + dm_e)
        norm = torch.linalg.vector_norm(V, dim=1, keepdim=True) + eps
        D = V * (m_e.to(V.dtype) / norm)
    else:
        D = V
    if mu != 1.0:
        D = W0 + mu * (D - W0)
    return D.to(out_dtype)


_ROUTED_REBUILD = ElementwiseChains("Routed-LoKr+DoRA weight rebuild", rebuild=_rebuild_routed_lokr)


def enable_compiled_rebuild(enabled: bool) -> None:
    _ROUTED_REBUILD.enable(enabled)


class SharedLokrBranch(nn.Module):
    """LoKr branch (shared or expert): LyCORIS' parameter names, full/low-rank rule, scale, and .alpha buffer."""

    def __init__(
        self,
        out_dim: int,
        in_dim: int,
        factor: int,
        lora_dim: int,
        alpha: float,
        decompose_both: bool,
        full_matrix: bool,
        lora_name: str = "",
    ):
        super().__init__()
        from lycoris.modules.lokr import factorization_with_warning

        a, b = factorization_with_warning(out_dim, factor, lora_name, "output")
        c, d = factorization_with_warning(in_dim, factor, lora_name, "input")
        self.factor_shape = ((a, b), (c, d))
        self.use_w1 = not (decompose_both and lora_dim < max(a, c) / 2 and not full_matrix)
        self.use_w2 = bool(full_matrix or lora_dim >= max(b, d) / 2)
        if self.use_w1:
            self.lokr_w1 = nn.Parameter(torch.empty(a, c))
            nn.init.kaiming_uniform_(self.lokr_w1, a=math.sqrt(5))
        else:
            self.lokr_w1_a = nn.Parameter(torch.empty(a, lora_dim))
            self.lokr_w1_b = nn.Parameter(torch.empty(lora_dim, c))
            nn.init.kaiming_uniform_(self.lokr_w1_a, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.lokr_w1_b, a=math.sqrt(5))
        if self.use_w2:
            self.lokr_w2 = nn.Parameter(torch.zeros(b, d))
        else:
            self.lokr_w2_a = nn.Parameter(torch.empty(b, lora_dim))
            self.lokr_w2_b = nn.Parameter(torch.zeros(lora_dim, d))
            nn.init.kaiming_uniform_(self.lokr_w2_a, a=math.sqrt(5))
        all_full = bool(self.use_w1 and self.use_w2)
        self.lora_dim = int(lora_dim)
        self.scale = 1.0 if all_full else float(alpha) / float(lora_dim)
        stored_alpha = float(lora_dim) if all_full else float(alpha)
        self.register_buffer("alpha", torch.tensor(stored_alpha, dtype=torch.float32))
        self.register_load_state_dict_post_hook(self._refresh_scale)

    def _refresh_scale(self, module, incompatible_keys):
        self.scale = 1.0 if (self.use_w1 and self.use_w2) else float(self.alpha) / self.lora_dim

    def factors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w1 = self.lokr_w1 if self.use_w1 else self.lokr_w1_a @ self.lokr_w1_b
        w2 = self.lokr_w2 if self.use_w2 else self.lokr_w2_a @ self.lokr_w2_b
        return w1, w2

    def delta_weight(self) -> torch.Tensor:
        w1, w2 = self.factors()
        d = kron4(w1, w2)
        return d * self.scale if self.scale != 1.0 else d


LokrExpert = SharedLokrBranch


class LoraExpert(nn.Module):
    """Standard low-rank LoRA expert branch (`expert_algo=lora`): `.lora_up.weight`, `.lora_down.weight`, `.alpha`."""

    def __init__(self, out_dim: int, in_dim: int, lora_dim: int, alpha: float):
        super().__init__()
        self.lora_down = nn.Linear(in_dim, lora_dim, bias=False)
        self.lora_up = nn.Linear(lora_dim, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.scale = float(alpha) / float(lora_dim)
        self.register_buffer("alpha", torch.tensor(float(alpha), dtype=torch.float32))
        self.register_load_state_dict_post_hook(self._refresh_scale)

    def _refresh_scale(self, module, incompatible_keys):
        self.scale = float(self.alpha) / self.lora_down.out_features

    def delta_weight(self) -> torch.Tensor:
        d = self.lora_up.weight @ self.lora_down.weight
        return d * self.scale if self.scale != 1.0 else d


class ParentExpertStub(nn.Module):
    """Placeholder for a parent expert in append mode (routed_parent): no parameters or buffers, so the parent's experts
    take no memory and never reach the optimizer; their tensors are copied from the parent file at save."""

    def __init__(self, expert_id: int, lora_name: str = ""):
        super().__init__()
        self.expert_id = int(expert_id)
        self.lora_name = lora_name

    def delta_weight(self) -> torch.Tensor:
        raise RuntimeError(
            f"{self.lora_name}: expert {self.expert_id} belongs to the frozen parent file (routed_parent) and is not loaded"
            f" in this append run; route only the new experts"
            f" / {self.lora_name}: 전문가 {self.expert_id} 는 얼린 부모 파일 것이라 이번 추가 학습에서는 불러오지 않습니다."
            f" 새 전문가로만 라우팅하세요"
        )


def is_parent_stub(branch: nn.Module) -> bool:
    return isinstance(branch, ParentExpertStub)


def first_trained_expert(module) -> int:
    """Index of the first expert built in memory (0 normally, frozen_experts in append mode)."""
    return int(getattr(module.cfg, "frozen_experts", 0) or 0)


def _bilingual_not_implemented(what: str) -> NotImplementedError:
    return NotImplementedError(
        f"routed-lokr: {what} has no single static weight (the weight depends on the routed expert;"
        f" use routed_lokr_export.py to bake a point or slider bundle)"
        f" / routed-lokr: {what} 는 전문가에 따라 가중치가 달라 단일 정적 가중치로 합칠 수 없습니다"
        f"(routed_lokr_export.py 를 사용하세요)"
    )


class RoutedLokrModule:  # replaced below by _define_module() (LycorisBaseModule is imported lazily)
    pass


def _state_dict_pack_expert_dora(module, destination, prefix, local_metadata):
    """Pack ParameterList `expert_dora_delta.{0..K-1}` ([out, 1] each) into `<prefix>expert_dora_delta` ([K, out, 1])."""
    deltas = getattr(module, "expert_dora_delta", None)
    if deltas is None:
        return destination
    key_list = [f"{prefix}expert_dora_delta.{e}" for e in range(len(deltas))]
    if all(k in destination for k in key_list):
        tensors = [destination.pop(k) for k in key_list]
        destination[f"{prefix}expert_dora_delta"] = torch.stack(tensors, dim=0)
    return destination


def _load_state_dict_unpack_expert_dora(
    module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
):
    """Unpack `<prefix>expert_dora_delta` ([K, out, 1]) back into `expert_dora_delta.{0..K-1}` before parameter copy."""
    deltas = getattr(module, "expert_dora_delta", None)
    packed_key = f"{prefix}expert_dora_delta"
    if deltas is None or packed_key not in state_dict:
        return
    packed = state_dict.pop(packed_key)
    if packed.ndim != 3 or packed.shape[0] != len(deltas):
        error_msgs.append(
            f"{prefix}expert_dora_delta: expected shape ({len(deltas)}, {module.out_dim}, 1), got {tuple(packed.shape)}"
        )
        return
    for e, row in enumerate(packed.unbind(0)):
        state_dict[f"{prefix}expert_dora_delta.{e}"] = row


def _define_module():
    from lycoris.modules.base import LycorisBaseModule

    class _RoutedLokrModule(LycorisBaseModule):
        name = ALGO
        support_module = {"linear"}
        weight_list = []
        weight_list_det = []
        _routed_family = True

        def __init__(
            self,
            lora_name,
            org_module: nn.Module,
            multiplier=1.0,
            lora_dim=4,
            alpha=1,
            dropout=0.0,
            rank_dropout=0.0,
            module_dropout=0.0,
            use_tucker=False,
            **kwargs,
        ):
            cfg = ACTIVE_CONFIG
            if cfg is None:
                raise ValueError(
                    "routed-lokr modules are built only by the fixed LyCORIS paths (library/lycoris_algo_fixes.py,"
                    " default; not with --lycoris_stock) with network_args algo=routed-lokr"
                    " / routed-lokr 모듈은 고친 LyCORIS 경로(library/lycoris_algo_fixes.py, 기본값; --lycoris_stock 불가)와"
                    " algo=routed-lokr 로만 만들 수 있습니다"
                )
            super().__init__(lora_name, org_module, multiplier, 0.0, 0.0, 0.0, False, False)
            if self.module_type != "linear":
                raise ValueError(
                    f"{lora_name}: routed-lokr supports Linear layers only ({self.module_type})"
                    f" / routed-lokr 는 Linear 레이어만 지원합니다"
                )
            self.cfg = cfg
            out_dim, in_dim = int(org_module.out_features), int(org_module.in_features)
            self.in_dim, self.out_dim, self.isconv = in_dim, out_dim, False
            self.shape = (out_dim, in_dim)
            self.mask_group_id = 0
            self.num_experts = cfg.num_experts
            self.lora_dim = int(lora_dim)
            if isinstance(alpha, torch.Tensor):
                alpha = float(alpha.detach().float())
            alpha_f = float(lora_dim) if alpha is None or alpha == 0 else float(alpha)

            # 1) Shared LoKr branch (trains on every sample)
            s_dim = cfg.shared_dim
            s_alpha = cfg.shared_alpha
            self.shared = SharedLokrBranch(
                out_dim,
                in_dim,
                cfg.shared_factor,
                s_dim,
                s_alpha,
                cfg.shared_decompose_both,
                cfg.shared_full_matrix,
                f"{lora_name}.shared",
            )

            # 2) K routed expert branches (only active expert enters forward/backward graph)
            self.experts = nn.ModuleList()
            for e in range(self.num_experts):
                if cfg.is_frozen_expert(e):
                    self.experts.append(ParentExpertStub(e, f"{lora_name}.experts.{e}"))
                    continue
                if cfg.expert_algo == "lokr":
                    branch: nn.Module = LokrExpert(
                        out_dim,
                        in_dim,
                        cfg.expert_factor,
                        cfg.expert_dim,
                        cfg.expert_alpha,
                        cfg.expert_decompose_both,
                        cfg.expert_full_matrix,
                        f"{lora_name}.experts.{e}",
                    )
                else:
                    branch = LoraExpert(out_dim, in_dim, cfg.expert_dim, cfg.expert_alpha)
                self.experts.append(branch)

            # Non-persistent module-level buffers for LyCORIS base helpers; saved keys carry per-branch .alpha
            self.register_buffer("alpha", torch.tensor(alpha_f, dtype=torch.float32), persistent=False)
            self.register_buffer("scalar", torch.tensor(1.0, dtype=torch.float32), persistent=False)

            # 3) DoRA magnitude: shared m_S ([out, 1] fp32, ||W0||_row) + optional per-expert residual delta_m_e (0 fp32)
            # Stored as a ParameterList of K independent [out, 1] Parameters in memory so unselected experts have
            # `p.grad is None` and belong to separate CAME parameter groups; packed to `[K, out, 1]` in state_dict.
            self.wd = bool(cfg.dora)
            self.wd_on_output = True
            if self.wd:
                w = org_module.weight.detach().cpu().clone().float()
                self._dora_norm_dims = (1,)
                self.register_buffer("_dora_eps", torch.tensor(torch.finfo(torch.float32).eps), persistent=False)
                self.dora_scale = nn.Parameter(torch.linalg.vector_norm(w, dim=1, keepdim=True).float())
                self.dora_scale._is_dora_scale = True
                if cfg.dora_mode == "per_expert":
                    deltas = []
                    for _ in range(self.num_experts):
                        dm = nn.Parameter(torch.zeros(out_dim, 1, dtype=torch.float32))
                        dm._is_dora_scale = True
                        deltas.append(dm)
                    self.expert_dora_delta: Optional[nn.ParameterList] = nn.ParameterList(deltas)
                else:
                    self.expert_dora_delta = None
            else:
                self.dora_scale = None
                self.expert_dora_delta = None

            self._warned_no_route = False
            self._shared_frozen_runtime = False
            self._register_state_dict_hook(_state_dict_pack_expert_dora)
            self._register_load_state_dict_pre_hook(_load_state_dict_unpack_expert_dora, with_module=True)

        def _apply(self, fn, recurse=True):
            # Preserve the original fp32 values, not a float() of already rounded half values.
            protected = set()
            if self.wd:
                magnitudes = [self.dora_scale, *(self.expert_dora_delta or ())]
                protected.update(id(p) for p in magnitudes)
                protected.update(id(p.grad) for p in magnitudes if p.grad is not None)
                protected.add(id(self._dora_eps))

            def keep_magnitude_precision(tensor):
                converted = fn(tensor)
                if id(tensor) in protected and converted.dtype in (torch.float16, torch.bfloat16):
                    return tensor.to(device=converted.device, dtype=torch.float32)
                return converted

            return super()._apply(keep_magnitude_precision, recurse=recurse)

        # ------------------------------------------------------------------------------------------- routing

        def _route_ids(self) -> Tuple[int, ...]:
            if torch.compiler.is_compiling():
                hx = self.__dict__.get("_hx_route")
                if hx is not None:
                    return (int(hx),)
            from library import lycoris_algo_fixes as laf

            ids = laf.get_route_experts(self.mask_group_id)
            if ids is not None:
                return ids
            if self.training and torch.is_grad_enabled():
                raise RuntimeError(
                    f"{self.lora_name}: routed-lokr forward without routed expert ids; call"
                    " lycoris_algo_fixes.set_route_experts before forward"
                    " / routed-lokr: 라우팅 전문가 인덱스 없이 학습 forward 가 호출됐습니다(set_route_experts 훅이 필요합니다)"
                )
            if not self._warned_no_route:
                self._warned_no_route = True
                logger.warning(f"routed-lokr {self.lora_name}: no routed expert set; using shared adapter only (-1)")
            return (-1,)

        def _expert_only(self) -> bool:
            """routed_expert_ratio boost window (set with the route by lycoris_algo_fixes.set_route_experts, hoisted as
            `_hx_xonly` under block compile like `_hx_route`; kept until after the checkpointed backward)."""
            if torch.compiler.is_compiling():
                hx = self.__dict__.get("_hx_xonly")
                if hx is not None:
                    return bool(hx)
            from library import lycoris_algo_fixes as laf

            return laf.get_route_expert_only(self.mask_group_id)

        def _base_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            if torch.compiler.is_compiling() and not (args or kwargs):
                w = self.get_org_weight_for_compute(x.device)
                if w is not None and w.dtype in _FLOATS:
                    return F.linear(x, w, self.get_org_bias_for_compute(x.device))
            return self.org_forward(x, *args, **kwargs)

        # ------------------------------------------------------------------------------------------- forward

        def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            mu = float(self._multiplier)
            if mu == 0.0:
                return self._base_forward(x, *args, **kwargs)

            ids = self._route_ids()
            device_type = x.device.type
            autocast = torch.is_autocast_enabled(device_type)
            if autocast:
                out_dtype = torch.get_autocast_dtype(device_type)
            else:
                out_dtype = self._cached_dtype
                x = x.to(self._cached_dtype)

            W0 = self.get_org_weight_for_compute(x.device).detach()
            bias = self.get_org_bias_for_compute(x.device)
            if bias is not None:
                bias = bias.to(x.dtype)

            if len(ids) > 1 and (x.dim() < 2 or x.shape[0] != len(ids)):
                raise RuntimeError(
                    f"{self.lora_name}: {len(ids)} routed expert ids for a batch of {x.shape[0] if x.dim() else 0} rows"
                    f" / 전문가 인덱스 개수({len(ids)})와 배치 행 수({x.shape[0] if x.dim() else 0})가 다릅니다"
                )
            # A scalar route broadcasts; an explicit per-row route must match even when homogeneous.
            if len(ids) == 1 or len(set(ids)) == 1:
                return self._forward_expert(x, W0, bias, ids[0], mu, out_dtype)

            # Group only active experts; absent experts never enter the autograd graph.
            groups: Dict[int, List[int]] = {}
            for row, e in enumerate(ids):
                groups.setdefault(int(e), []).append(row)

            # Build shared delta once across all active expert groups in this mixed batch
            no_shared_grad = self._shared_frozen_runtime or not any(p.requires_grad for p in self.shared.parameters())
            if no_shared_grad:
                with torch.no_grad():
                    delta_s = self.shared.delta_weight()
            else:
                delta_s = self.shared.delta_weight()
            outs: List[torch.Tensor] = []
            order: List[int] = []
            for e, rows in groups.items():
                if rows == list(range(rows[0], rows[0] + len(rows))):
                    xs = x.narrow(0, rows[0], len(rows))
                else:
                    xs = x.index_select(0, torch.tensor(rows, dtype=torch.long, device=x.device))
                outs.append(self._forward_expert(xs, W0, bias, e, mu, out_dtype, delta_s=delta_s))
                order.extend(rows)

            out = torch.cat(outs, dim=0)
            inv = [0] * len(order)
            for pos, r in enumerate(order):
                inv[r] = pos
            if inv != list(range(len(inv))):
                out = out.index_select(0, torch.tensor(inv, dtype=torch.long, device=out.device))
            return out

        def _forward_expert(
            self,
            x: torch.Tensor,
            W0: torch.Tensor,
            bias: Optional[torch.Tensor],
            expert_id: int,
            mu: float,
            out_dtype: torch.dtype,
            delta_s: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if not (-1 <= expert_id < self.num_experts):
                raise RuntimeError(
                    f"{self.lora_name}: expert_id={expert_id} out of range [-1, {self.num_experts - 1}]"
                    f" / 전문가 번호 {expert_id} 가 허용 범위 [-1, {self.num_experts - 1}] 밖입니다"
                )
            expert_only = expert_id >= 0 and self._expert_only()
            no_shared_grad = (
                expert_only
                or self._shared_frozen_runtime
                or not any(p.requires_grad for p in self.shared.parameters())
            )
            if delta_s is None:
                if no_shared_grad:
                    # boost window or frozen shared branch: shared participates in forward without building an autograd
                    # graph (grad stays None, zero persistent VRAM cache); the active expert trains as usual
                    with torch.no_grad():
                        delta_s = self.shared.delta_weight()
                else:
                    delta_s = self.shared.delta_weight()
            elif no_shared_grad:
                delta_s = delta_s.detach()
            delta_e = self.experts[expert_id].delta_weight() if expert_id >= 0 else None
            m_s = self.dora_scale if self.wd else None
            if m_s is not None and (no_shared_grad or not m_s.requires_grad):
                m_s = m_s.detach()  # dora_scale: no gradient on a boost window or when shared is frozen
            dm_e = (
                self.expert_dora_delta[expert_id]
                if (self.wd and self.expert_dora_delta is not None and expert_id >= 0)
                else None
            )
            eps = self._dora_eps if self.wd else None
            W = _ROUTED_REBUILD.get(x)["rebuild"](W0, delta_s, delta_e, m_s, dm_e, eps, mu, out_dtype)
            return F.linear(x, W, bias)

        def effective_weight_for_expert(
            self,
            expert_id: int,
            multiplier: float = 1.0,
            device: Optional[torch.device] = None,
            compute_dtype: torch.dtype = torch.float32,
        ) -> torch.Tensor:
            """Exact fp32/fp64 merged weight W_e^eff(mu) for inspection / round-trip verification."""
            dev = device or self.shared.alpha.device
            W0 = self.get_org_weight_for_compute(dev).detach().to(compute_dtype)
            delta_s = self.shared.delta_weight().to(dev, compute_dtype)
            delta_e = self.experts[expert_id].delta_weight().to(dev, compute_dtype) if expert_id >= 0 else None
            if self.wd:
                m_s = self.dora_scale.to(dev, compute_dtype)
                dm_e = (
                    self.expert_dora_delta[expert_id].to(dev, compute_dtype)
                    if (self.expert_dora_delta is not None and expert_id >= 0)
                    else None
                )
                eps = float(torch.finfo(torch.float32).eps)
            else:
                m_s = dm_e = eps = None
            return _rebuild_routed_lokr(W0, delta_s, delta_e, m_s, dm_e, eps, float(multiplier), compute_dtype)

        # ------------------------------------------------------------------------------- static weight API

        def get_diff_weight(self, multiplier=1, shape=None, device=None):
            raise _bilingual_not_implemented("get_diff_weight")

        def get_merged_weight(self, multiplier=1, shape=None, device=None):
            raise _bilingual_not_implemented("get_merged_weight")

        def merge_to(self, multiplier=1.0):
            raise _bilingual_not_implemented("merge_to")

        @torch.no_grad()
        def apply_max_norm(self, max_norm, device=None):
            raise _bilingual_not_implemented("apply_max_norm (scale_weight_norms)")

        @classmethod
        def make_module_from_state_dict(cls, lora_name, orig_module, *weights):
            raise _bilingual_not_implemented("make_module_from_state_dict (dim_from_weights / merge tools)")

        def bypass_forward(self, x, scale=1):
            raise _bilingual_not_implemented("bypass_forward")

    _RoutedLokrModule.__name__ = "RoutedLokrModule"
    _RoutedLokrModule.__qualname__ = "RoutedLokrModule"
    return _RoutedLokrModule


def get_module_class():
    """The RoutedLokrModule class (a LycorisBaseModule subclass, built on first use)."""
    global RoutedLokrModule
    if not isinstance(RoutedLokrModule, type) or not getattr(RoutedLokrModule, "_routed_family", False):
        RoutedLokrModule = _define_module()
    return RoutedLokrModule


def is_routed_lokr(module) -> bool:
    return type(module).__name__ == "RoutedLokrModule" and getattr(module, "_routed_family", False)


# ======================================================================================================================
# metadata & size summary
# ======================================================================================================================


def metadata_json(module, base_sha256: str = "") -> str:
    cfg: RoutedLokrConfig = module.cfg
    knots = [
        {"display": i + 1, "expert": i, "label": cfg.labels[i], "trigger": cfg.triggers[i],
         "axis": "style" if cfg.axis == "era" and cfg.triggers[i] == "doodle" else cfg.axis}
        for i in range(cfg.num_experts)
    ]
    shared_meta = {
        "algo": "lokr",
        "factor": int(cfg.shared_factor),
        "full_matrix": bool(cfg.shared_full_matrix),
        "decompose_both": bool(cfg.shared_decompose_both),
        "dim": int(cfg.shared_dim),
        "alpha": float(module.shared.alpha.detach().float()),
    }
    first = module.experts[first_trained_expert(module)]  # append mode: experts before it are parent placeholders
    if cfg.expert_algo == "lokr":
        expert_meta: Dict[str, Any] = {
            "algo": "lokr",
            "factor": int(cfg.expert_factor),
            "full_matrix": bool(cfg.expert_full_matrix),
            "decompose_both": bool(cfg.expert_decompose_both),
            "dim": int(cfg.expert_dim),
            "alpha": float(first.alpha.detach().float()),
        }
    else:
        expert_meta = {
            "algo": "lora",
            "dim": int(cfg.expert_dim),
            "alpha": float(first.alpha.detach().float()),
        }
    dora_mode = cfg.dora_mode if cfg.dora else "none"
    return json.dumps(
        {
            "version": FORMAT_VERSION,
            "axis": cfg.axis,
            "artist": cfg.artist,
            "triggers": list(cfg.triggers),
            "knots": knots,
            "strip_trigger": bool(cfg.strip_trigger),
            "unmatched_policy": cfg.unmatched_policy,
            "shared": shared_meta,
            "expert": expert_meta,
            "dora_mode": dora_mode,
            "dora_formula": "lycoris" if cfg.dora else "none",
            "base_sha256": str(base_sha256 or ""),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def size_summary(modules: Sequence[nn.Module]) -> dict:
    """Parameter counts and byte sizes across shared, experts, and DoRA magnitudes."""
    if not modules:
        return {}
    shared_params = sum(p.numel() for m in modules for p in m.shared.parameters())
    first = first_trained_expert(modules[0])  # append mode: parent experts are placeholders without parameters
    one_expert = (
        sum(p.numel() for m in modules for p in m.experts[first].parameters()) if len(modules[0].experts) > first else 0
    )
    all_experts = sum(p.numel() for m in modules for ex in m.experts for p in ex.parameters())
    dora_params = sum(
        (m.dora_scale.numel() if m.dora_scale is not None else 0)
        + sum(p.numel() for p in (m.expert_dora_delta or ()))
        for m in modules
    )
    total = shared_params + all_experts + dora_params
    gib = 1 / 2**30
    file_bytes = (shared_params + all_experts) * 2 + dora_params * 4
    return {
        "modules": len(modules),
        "num_experts": int(modules[0].num_experts),
        "shared_params": shared_params,
        "expert_params_each": one_expert,
        "experts_params_total": all_experts,
        "dora_params": dora_params,
        "total_params": total,
        "weights_fp32_gib": round(total * 4 * gib, 3),
        "file_fp16_gib": round(file_bytes * gib, 3),
    }


def as_dict(cfg: RoutedLokrConfig) -> dict:
    return asdict(cfg)


# ======================================================================================================================
# runtime shared freeze & exact branch Frobenius norms (routed_async_accum / routed_shared_freeze_*)
# ======================================================================================================================


def freeze_shared_branch(modules: Sequence[nn.Module]) -> int:
    """Freeze `m.shared` and `m.dora_scale` in-place across all RoutedLokrModules (`requires_grad_(False)`, `.grad = None`,
    `_shared_frozen_runtime = True`) without allocating any merged weight cache (+0 B VRAM). Returns the number of
    parameter tensors transitioned from requires_grad=True to False."""
    frozen = 0
    for m in modules:
        m._shared_frozen_runtime = True
        for p in m.shared.parameters():
            if p.requires_grad:
                frozen += 1
            p.requires_grad_(False)
            p.grad = None
        if getattr(m, "dora_scale", None) is not None:
            if m.dora_scale.requires_grad:
                frozen += 1
            m.dora_scale.requires_grad_(False)
            m.dora_scale.grad = None
    return frozen


def refreeze_runtime_shared(modules: Sequence[nn.Module]) -> int:
    """Re-apply `requires_grad_(False)` on any RoutedLokrModule already frozen via `freeze_shared_branch`, guarding
    against LycorisNetwork.requires_grad_(True) calls."""
    refrozen = 0
    for m in modules:
        if not getattr(m, "_shared_frozen_runtime", False):
            continue
        for p in m.shared.parameters():
            if p.requires_grad:
                refrozen += 1
            p.requires_grad_(False)
            p.grad = None
        if getattr(m, "dora_scale", None) is not None:
            if m.dora_scale.requires_grad:
                refrozen += 1
            m.dora_scale.requires_grad_(False)
            m.dora_scale.grad = None
    return refrozen


def is_shared_frozen(modules: Sequence[nn.Module]) -> bool:
    """True when `modules` is non-empty and every module's shared branch (and dora_scale, if present) is frozen."""
    if not modules:
        return False
    for m in modules:
        if getattr(m, "_shared_frozen_runtime", False):
            continue
        if any(p.requires_grad for p in m.shared.parameters()):
            return False
        if getattr(m, "dora_scale", None) is not None and m.dora_scale.requires_grad:
            return False
    return True


def _branch_delta_sq_norm(branch: nn.Module) -> float:
    """Exact ||delta_weight||_F^2 in fp32 without materializing the [out, in] matrix:
      - LoKr: ||s * (w1 (x) w2)||_F^2 = s^2 * ||w1||_F^2 * ||w2||_F^2
      - LoRA: ||s * (U @ D)||_F^2     = s^2 * tr((U^T U) (D D^T))"""
    if isinstance(branch, SharedLokrBranch):
        w1, w2 = branch.factors()
        n1 = float(w1.detach().float().pow(2).sum().item())
        n2 = float(w2.detach().float().pow(2).sum().item())
        s = float(branch.scale)
        return (s * s) * n1 * n2
    if isinstance(branch, LoraExpert):
        u = branch.lora_up.weight.detach().float()
        d = branch.lora_down.weight.detach().float()
        utu = u.transpose(0, 1) @ u
        ddt = d @ d.transpose(0, 1)
        s = float(branch.scale)
        return (s * s) * max(0.0, float((utu * ddt).sum().item()))
    delta = branch.delta_weight().detach().float()
    return float(delta.pow(2).sum().item())


@torch.no_grad()
def branch_norms_summary(modules: Sequence[nn.Module]) -> Dict[str, float]:
    """Global Frobenius norms sqrt(sum_m ||dW_m||_F^2) for `shared` and each built expert `expert_0..K-1`."""
    if not modules:
        return {}
    sq_shared = 0.0
    num_experts = int(modules[0].num_experts)
    sq_experts: Dict[int, float] = {
        e: 0.0 for e in range(num_experts) if not is_parent_stub(modules[0].experts[e])
    }
    for m in modules:
        sq_shared += _branch_delta_sq_norm(m.shared)
        for e in sq_experts:
            if not is_parent_stub(m.experts[e]):
                sq_experts[e] += _branch_delta_sq_norm(m.experts[e])
    out: Dict[str, float] = {"shared": math.sqrt(max(0.0, sq_shared))}
    for e in sorted(sq_experts):
        out[f"expert_{e}"] = math.sqrt(max(0.0, sq_experts[e]))
    return out
