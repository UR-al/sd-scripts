# Routed-LoKr v2 async per-branch gradient accumulation, automatic early shared freeze, and per-group local LR warmup
# (network_args routed_async_accum=true, routed_shared_accum=N, routed_expert_accum=M, routed_shared_order=balanced,
#  routed_shared_freeze_epoch=E / routed_shared_freeze_steps=S, routed_local_warmup_steps=W).
#
# Phase 1 (while shared branch trains):
#   - Each epoch is planned per route in duplicate-avoiding windows of G_expert (supporting routed_expert_cap,
#     routed_expert_cap_rows, and routed_expert_ratio expert-only boost windows via library/routed_group_steps.py),
#     then ordered across routes via stratified window-round-robin (`interleave_route_windows`) so each expert runs
#     its G_expert window contiguously, immediately steps, and frees p.grad = None -> AT MOST ONE expert ever holds
#     p.grad in VRAM (+0 B extra expert grad vs routed_group_steps; net -1.05..-1.45 GiB VRAM with shared_factor=8).
#   - Optional routed_shared_order=balanced redistributes only base windows within the same epoch budget.
#   - Every micro-step has batch_size=1 (single route -> --anima_block_compile stays 100% compiled and cache-local).
#   - Shared accumulates across multiple artists' windows (default G_shared = max(grad_accum, K_trainable * G_expert))
#     using stashed saved-grad isolation (only ~165 MiB at shared_factor=8) so multi-window shared accumulation is
#     immune to mid-window GradScaler changes and fp16 inf/nan; active expert accumulates in-place (0 B stash) and
#     unscales once on window completion. Ready groups step together in at most one raw_optimizer.step() call while
#     non-ready groups have p.grad swapped to None (their CAME group['step'] stays frozen via _ensure_routed_step_hooks).
#
# Phase 2 (optional, after routed_shared_freeze_epoch or routed_shared_freeze_steps; default OFF):
#   - shared.* and dora_scale are frozen in-place (requires_grad_(False) + torch.no_grad(), +0 B extra persistent VRAM).
#   - From the next epoch boundary onward, RoutedAsyncSampler emits contiguous G_expert route windows directly.

from __future__ import annotations

import json
import logging
import os
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from library import routed_group_steps as rgs
from library import routed_lokr

logger = logging.getLogger(__name__)

SHARED_TARGET = "shared"
STATE_JSON_FILE = "routed_async_state.json"
STATE_GRADS_FILE = "routed_async_grads.safetensors"
METADATA_KEYS = (
    "ss_routed_async_accum",
    "ss_routed_shared_accum",
    "ss_routed_expert_accum",
    "ss_routed_shared_freeze_epoch",
    "ss_routed_shared_freeze_steps",
    "ss_routed_local_warmup_steps",
    "ss_routed_expert_ratio",
    "ss_routed_group_windows",
)


def _err(en: str, ko: str) -> ValueError:
    return ValueError(f"routed_async_accum: {en} / routed_async_accum: {ko}")


def effective_shared_accum(cfg: Any, grad_accum_base: int) -> int:
    val = getattr(cfg, "shared_accum", None)
    if val is not None:
        return int(val)
    g_ex = effective_expert_accum(cfg, grad_accum_base)
    k_train = max(1, len(getattr(cfg, "trainable_experts", ()) or ()))
    return max(int(grad_accum_base), k_train * g_ex)


def effective_expert_accum(cfg: Any, grad_accum_base: int) -> int:
    val = getattr(cfg, "expert_accum", None)
    return int(val) if val is not None else int(grad_accum_base)


def has_shared_freeze(cfg: Any) -> bool:
    if cfg is None:
        return False
    return int(getattr(cfg, "shared_freeze_steps", 0) or 0) > 0 or int(getattr(cfg, "shared_freeze_epoch", 0) or 0) > 0


def compile_variants(counts: Mapping[int, rgs.RouteCount], cfg: Any) -> int:
    """Upper bound on distinct single-route Block graph variants per token band under --anima_block_compile.
    When shared auto-freezes mid-run, dynamo traces Phase 1 (trainable shared + optional boost) and Phase 2 (frozen
    shared, where boost windows reuse the base frozen-shared graph)."""
    if (
        bool(getattr(cfg, "shared_frozen", False))
        or bool(getattr(cfg, "shared_from_path", ""))
        or int(getattr(cfg, "frozen_experts", 0) or 0) > 0
    ):
        return len(counts)
    boost_variants = sum(1 for c in counts.values() if c.boost)
    phase1 = len(counts) + boost_variants
    if has_shared_freeze(cfg):
        return phase1 + len(counts)
    return phase1


# ======================================================================================================================
# start-up argument & optimizer validation
# ======================================================================================================================


def check_args(
    args: Any,
    dataset_group: Any,
    cfg: Any,
    num_processes: Optional[int] = None,
    seed_given: Optional[bool] = None,
) -> None:
    """Start-up validation for routed_async_accum (bilingual ValueError)."""
    if not getattr(cfg, "async_accum", False):
        return
    if seed_given is not None and not seed_given:
        raise _err(
            "needs a fixed seed (seed = N, not empty / -1): the epoch plan and resume order depend on it",
            "고정 seed 가 필요합니다(seed = N, 비우거나 -1 이면 안 됨). 에폭 순서와 재개 위치를 seed 로 계산합니다",
        )
    if int(getattr(args, "step_rows", 0) or 0) > 0:
        raise _err(
            "--step_rows cannot be combined with routed_async_accum",
            "--step_rows 는 routed_async_accum 과 함께 쓸 수 없습니다",
        )
    if int(getattr(args, "batch_loss_norm_rows", 0) or 0) > 0:
        raise _err(
            "--batch_loss_norm_rows cannot be combined with routed_async_accum",
            "--batch_loss_norm_rows 는 routed_async_accum 과 함께 쓸 수 없습니다",
        )
    if getattr(args, "dataset_class", None):
        raise _err(
            "--dataset_class is not supported (the bucket batch list is needed)",
            "--dataset_class 는 지원하지 않습니다(버킷 배치 목록이 필요합니다)",
        )
    if num_processes is not None and int(num_processes) > 1:
        raise _err(
            f"runs on a single process, got {num_processes}",
            f"단일 프로세스에서만 동작합니다(현재 {num_processes}개)",
        )
    if int(getattr(cfg, "local_warmup_steps", 0) or 0) > 0:
        global_warmup = getattr(args, "lr_warmup_steps", 0) or 0
        try:
            has_global_warmup = float(global_warmup) > 0.0
        except (TypeError, ValueError):
            has_global_warmup = True
        if has_global_warmup:
            raise _err(
                f"routed_local_warmup_steps={cfg.local_warmup_steps} cannot be combined with --lr_warmup_steps={global_warmup}"
                " (double warmup; set lr_warmup_steps = 0)",
                f"routed_local_warmup_steps={cfg.local_warmup_steps} 는 --lr_warmup_steps={global_warmup} 와 함께 쓸 수"
                " 없습니다(이중 워밍업 방지를 위해 lr_warmup_steps = 0 으로 두세요)",
            )
    if getattr(args, "scale_weight_norms", None):
        raise _err(
            "cannot be combined with --scale_weight_norms (it rescales non-stepping experts and frozen shared weights)",
            "--scale_weight_norms 와 함께 쓸 수 없습니다(스텝하지 않는 전문가와 동결 공통 가중치까지 변형합니다)",
        )
    sigma = rgs._network_arg(args, "weight_noise_sigma")
    try:
        noisy = sigma is not None and float(sigma) > 0
    except ValueError:
        noisy = True
    if noisy:
        raise _err(
            f"cannot be combined with weight_noise_sigma={sigma} (noise reaches non-stepping / frozen branches)",
            f"weight_noise_sigma={sigma} 와 함께 쓸 수 없습니다(스텝하지 않는 브랜치에도 노이즈가 들어갑니다)",
        )
    for n, (_ds, src) in enumerate(rgs._sources(dataset_group)):
        if getattr(src, "has_resolution_jitter", False):
            raise _err(
                f"dataset {n}: resolution jitter resamples the batch list every epoch; switch it off",
                f"데이터셋 {n}: 해상도 지터는 매 에폭 배치 목록을 다시 뽑으므로 쓸 수 없습니다",
            )
        bs = int(getattr(src, "batch_size", 1) or 1)
        indices = getattr(src, "all_buckets_indices", None) or getattr(src, "buckets_indices", None)
        if indices is None or getattr(src, "batch_buckets", None) is None:
            raise _err(f"dataset {n} has no bucket batch list", f"데이터셋 {n} 에 버킷 배치 목록이 없습니다")
        sizes = sorted({int(bi.bucket_batch_size) for bi in indices} | {bs})
        if sizes != [1]:
            raise _err(
                f"dataset {n}: every batch size must be 1 (dataset / subset batch_size), got {sizes}",
                f"데이터셋 {n}: 모든 배치 크기가 1 이어야 합니다(dataset / subset batch_size, 현재 {sizes})",
            )
    if (
        seed_given is not None
        and getattr(cfg, "expert_cap", None) is not None
        and getattr(cfg, "expert_cap_rows", None) is None
    ):
        g_base = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
        g_ex = effective_expert_accum(cfg, g_base)
        if g_ex != g_base:
            logger.warning(
                f"routed_async_accum: routed_expert_cap={list(cfg.expert_cap)} is counted in G_expert={g_ex}-row"
                f" windows (not grad_accum={g_base}); per-epoch image counts scale by {g_ex}/{g_base}. Use"
                f" routed_expert_cap_rows to cap by image count instead / routed_expert_cap 은 G_expert={g_ex}장"
                f" 묶음 단위이므로 에폭당 이미지 수가 {g_ex}/{g_base} 배로 바뀝니다. 장수 기준 상한은"
                " routed_expert_cap_rows 를 쓰세요"
            )


def check_optimizer(optimizer: Any, cfg: Any) -> None:
    """Refuse step_func or Schedule-Free group-counter optimizers when async accumulation or shared auto-freeze is used."""
    if not (getattr(cfg, "async_accum", False) or has_shared_freeze(cfg)):
        return
    raw = getattr(optimizer, "optimizer", optimizer)
    name = type(raw).__name__
    if callable(getattr(raw, "step_func", None)):
        raise _err(
            f"cannot be used with {name}: it is stepped by step_func, so non-stepping / frozen groups' counters would"
            " advance; use an optimizer stepped by step() (e.g. CAME, AdamW)",
            f"{name} 와 함께 쓸 수 없습니다(step_func 로 진행해서 대기·동결 그룹 카운터가 올라갑니다)."
            " step() 으로 진행하는 옵티마이저(CAME, AdamW 등)를 쓰세요",
        )
    counters = sorted({k for g in getattr(raw, "param_groups", ()) for k in rgs.GROUP_COUNTERS if k in g})
    if counters:
        raise _err(
            f"cannot be used with {name}: its parameter groups keep counters {counters} that advance on skipped groups"
            " (only 'step' is frozen)",
            f"{name} 와 함께 쓸 수 없습니다(그룹 카운터 {counters} 가 대기·동결 그룹에서도 올라갑니다. 'step' 만 고정합니다)",
        )


# ======================================================================================================================
# summary & metadata
# ======================================================================================================================


def summary_lines(counts: Mapping[int, rgs.RouteCount], cfg: Any, grad_accum_base: int) -> List[str]:
    g_shared = effective_shared_accum(cfg, grad_accum_base)
    g_expert = effective_expert_accum(cfg, grad_accum_base)
    total_expert_steps = rgs.steps_per_epoch(counts)
    base = sum(c.base for c in counts.values())
    boost = sum(c.boost for c in counts.values())
    total_rows = total_expert_steps * g_expert
    freeze_desc_en = "off (trains all epochs)"
    freeze_desc_ko = "끔(전 에폭 학습)"
    if int(getattr(cfg, "frozen_experts", 0) or 0) > 0:
        freeze_desc_en = "frozen from start (routed_parent)"
        freeze_desc_ko = "시작부터 동결(routed_parent)"
    elif getattr(cfg, "shared_from_path", ""):
        freeze_desc_en = "frozen from start (routed_shared_from)"
        freeze_desc_ko = "시작부터 동결(routed_shared_from)"
    elif int(getattr(cfg, "shared_freeze_epoch", 0) or 0) > 0:
        freeze_desc_en = f"after epoch {cfg.shared_freeze_epoch} (+0 B VRAM)"
        freeze_desc_ko = f"{cfg.shared_freeze_epoch}에폭 완료 후 동결(추가 VRAM 0B)"
    elif int(getattr(cfg, "shared_freeze_steps", 0) or 0) > 0:
        freeze_desc_en = f"after {cfg.shared_freeze_steps} shared steps (+0 B VRAM)"
        freeze_desc_ko = f"공통 {cfg.shared_freeze_steps}스텝 직후 동결(추가 VRAM 0B)"

    lines = [
        f"routed_async_accum: shared accum={g_shared}, expert accum={g_expert} (loop grad_accum={int(grad_accum_base)});"
        f" shared freeze={freeze_desc_en}; local_warmup_steps={int(getattr(cfg, 'local_warmup_steps', 0) or 0)}"
        f" / 비동기 누적: 공통 {g_shared}장, 전문가 {g_expert}장; 공통 동결={freeze_desc_ko};"
        f" 로컬 워밍업={int(getattr(cfg, 'local_warmup_steps', 0) or 0)}",
    ]
    if getattr(cfg, "shared_order", "stratified") == "balanced":
        lines.append(
            "routed_shared_order=balanced: balance base windows while shared trains, keep boost slots fixed"
            " / 공통 학습 중 기본 묶음을 경로별로 분산합니다. 부스트 위치는 유지합니다."
        )
    ratio = getattr(cfg, "expert_ratio", None)
    if ratio is not None:
        lines.append(
            f"routed_expert_ratio: {','.join(f'{w:g}' for w in ratio)} for experts"
            f" {[rgs.route_label(cfg, e) for e in cfg.trainable_experts]}; boost rows train the expert only"
            " / 부스트 행은 전문가만 학습(공통·dora_scale 누적 제외)"
        )
    if getattr(cfg, "expert_cap_rows", None) is not None:
        eff = rgs.effective_expert_cap(cfg, g_expert) or ()
        lines.append(
            f"routed_expert_cap_rows: {','.join(str(int(c)) for c in cfg.expert_cap_rows)} rows (0 = no cap ->"
            f" {','.join(str(int(w)) for w in eff)} windows at G_expert={g_expert}); rotating subset per epoch"
            " / 장수 기준 상한: 에폭마다 행을 돌아가며 일부만 씁니다"
        )
    elif getattr(cfg, "expert_cap", None) is not None:
        lines.append(
            f"routed_expert_cap: {','.join(str(int(c)) for c in cfg.expert_cap)} (0 = no cap); rotating subset per epoch"
            " / 상한 걸린 전문가는 에폭마다 행을 돌아가며 일부만 씁니다"
        )
        if g_expert != int(grad_accum_base):
            lines.append(
                f"  WARNING: routed_expert_cap counts G_expert={g_expert}-row windows (vs grad_accum={int(grad_accum_base)});"
                " use routed_expert_cap_rows to keep image exposure fixed / 경고: routed_expert_cap 은 G_expert 묶음 단위입니다."
                " 장수 유지는 routed_expert_cap_rows 를 쓰세요"
            )
    for r, c in counts.items():
        name = rgs.route_label(cfg, r)
        labels = tuple(getattr(cfg, "labels", ()) or ())
        if 0 <= r < len(labels) and labels[r] and labels[r] != name:
            name = f"{name} ({labels[r]})"
        if c.capped_from:
            per = c.rows / (c.base * g_expert)
            lines.append(
                f"  route {r:>2} {name}: {c.rows} rows -> base {c.base} (capped from {c.capped_from}, {per:.2f} ep/pass)"
                f" + boost {c.boost} = {c.windows} expert steps ({c.windows * g_expert} rows/epoch)"
                f" / {c.rows}장 -> 기본 {c.base}(상한, 원래 {c.capped_from}) + 부스트 {c.boost} = 전문가 {c.windows}스텝"
            )
        else:
            lines.append(
                f"  route {r:>2} {name}: {c.rows} rows -> base {c.base} (+{c.top_up} top-up) + boost {c.boost}"
                f" = {c.windows} expert steps ({c.windows * g_expert} rows/epoch)"
                f" / {c.rows}장 -> 기본 {c.base}(채움 {c.top_up}장) + 부스트 {c.boost} = 전문가 {c.windows}스텝"
            )
    lines.append(
        f"  expert steps per epoch: {total_expert_steps} (base {base} + boost {boost});"
        f" micro-batches per epoch: {total_rows} / 에폭당 전문가 총 스텝: {total_expert_steps}, 마이크로배치: {total_rows}"
    )
    return lines


def metadata(
    counts: Mapping[int, rgs.RouteCount],
    cfg: Any,
    grad_accum_base: int,
    seed: Optional[int] = None,
) -> Dict[str, str]:
    g_shared = effective_shared_accum(cfg, grad_accum_base)
    g_expert = effective_expert_accum(cfg, grad_accum_base)
    ratio = getattr(cfg, "expert_ratio", None)
    windows = {
        rgs.route_label(cfg, r): {
            "route": r,
            "rows": c.rows,
            "base": c.base,
            "top_up": c.top_up,
            "boost": c.boost,
            "steps": c.windows,
            **({"capped_from": c.capped_from} if c.capped_from else {}),
        }
        for r, c in counts.items()
    }
    info: Dict[str, Any] = {
        "mode": "async_accum",
        "shared_accum": g_shared,
        "expert_accum": g_expert,
        "loop_grad_accum": int(grad_accum_base),
        "expert_steps_per_epoch": rgs.steps_per_epoch(counts),
        "micro_batches_per_epoch": rgs.steps_per_epoch(counts) * g_expert,
    }
    if getattr(cfg, "shared_order", "stratified") == "balanced":
        info["shared_order"] = "balanced"
    if getattr(cfg, "expert_cap_rows", None) is not None:
        info["expert_cap_rows"] = [int(c) for c in cfg.expert_cap_rows]
    eff_cap = rgs.effective_expert_cap(cfg, g_expert)
    if eff_cap is not None:
        info["expert_cap"] = [int(c) for c in eff_cap]
    if seed is not None:
        info["seed"] = int(seed)
    info["routes"] = windows
    return {
        "ss_routed_async_accum": "true",
        "ss_routed_shared_accum": str(g_shared),
        "ss_routed_expert_accum": str(g_expert),
        "ss_routed_shared_freeze_epoch": str(int(getattr(cfg, "shared_freeze_epoch", 0) or 0)),
        "ss_routed_shared_freeze_steps": str(int(getattr(cfg, "shared_freeze_steps", 0) or 0)),
        "ss_routed_local_warmup_steps": str(int(getattr(cfg, "local_warmup_steps", 0) or 0)),
        "ss_routed_expert_ratio": "" if ratio is None else ",".join(f"{w:g}" for w in ratio),
        "ss_routed_group_windows": json.dumps(info, ensure_ascii=False, separators=(",", ":")),
    }


# ======================================================================================================================
# Phase 1 interleaved / Phase 2 contiguous-window hybrid sampler
# ======================================================================================================================


def interleave_route_windows(windows: Sequence[rgs.Window], seed: int, epoch: int) -> List[rgs.Window]:
    """Order each route's `G_expert` windows across routes via stratified random jitter (`A, C, B, ...`) while keeping
    every single Window contiguous (`G_expert` consecutive rows of one route). Each expert steps and frees `.grad`
    immediately at the end of its window (<= 1 expert grad in VRAM at all times), while `shared` accumulates an
    unbiased multi-artist average across consecutive routes' windows."""
    by_route: Dict[int, List[rgs.Window]] = {}
    for w in windows:
        by_route.setdefault(int(w.route), []).append(w)
    if len(by_route) <= 1:
        return list(windows)

    rng = random.Random(f"routed_async_window_interleave:{int(seed)}:{int(epoch)}")
    keyed: List[Tuple[float, float, int, int, rgs.Window]] = []
    for r in sorted(by_route):
        wlist = by_route[r]
        inv_m = 1.0 / float(len(wlist))
        for j, w in enumerate(wlist):
            # 0 <= u < 0.999999 ensures (j + u)/M_r < (j + 1 + 0)/M_r strictly in float64, preserving per-route order
            u = rng.random() * 0.999999
            tie = rng.random()
            keyed.append(((float(j) + u) * inv_m, tie, r, j, w))
    keyed.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))
    return [entry[4] for entry in keyed]


def balance_base_windows(
    ordered: Sequence[rgs.Window], seed: int, epoch: int, expert_group: int, shared_group: int
) -> List[rgs.Window]:
    """Spread each route's base windows across shared updates without moving boost slots.

    Plan from the epoch number, independent of loader prefetch and skipped batches on resume.
    The boundaries are nominal: an overflow can delay the actual shared update.
    """
    if shared_group <= expert_group:
        return list(ordered)
    queues: Dict[int, Deque[rgs.Window]] = defaultdict(deque)
    for w in ordered:
        if not w.expert_only:
            queues[w.route].append(w)
    if len(queues) < 2:
        return list(ordered)

    # At slot j, serve the route furthest below its cumulative quota. Integer
    # deficits and a fixed per-seed tie order keep equal routes spaced across epochs.
    counts = {r: len(q) for r, q in queues.items()}
    total = sum(counts.values())
    rng = random.Random(f"fairshare:{seed}")
    tie = {r: rng.random() for r in sorted(counts)}
    served = dict.fromkeys(counts, 0)
    slots = []
    for j in range(1, total + 1):
        remaining = (r for r in counts if served[r] < counts[r])
        route = max(remaining, key=lambda r: (j * counts[r] - total * served[r], tie[r]))
        slots.append(route)
        served[route] += 1

    # Shuffle only whole slots inside a shared update. For non-divisible
    # accumulation sizes the window straddling a boundary stays in its slot.
    rng = random.Random(f"within:{seed}:{epoch}")
    previous_rows = max(0, epoch - 1) * total * expert_group
    start = 0
    while start < total:
        offset = (previous_rows + start * expert_group) % shared_group
        fit = (shared_group - offset) // expert_group
        stop = min(total, start + max(1, fit))
        block = slots[start:stop]
        rng.shuffle(block)
        slots[start:stop] = block
        start = stop

    routes = iter(slots)
    return [w if w.expert_only else queues[next(routes)].popleft() for w in ordered]


def interleave_windows(windows: Sequence[rgs.Window], seed: int, epoch: int) -> List[Tuple[int, int, bool]]:
    """Row-level stratified interleaving helper (kept for diagnostics); RoutedAsyncSampler uses
    `interleave_route_windows` so at most one expert holds `.grad` in VRAM at any micro-step."""
    by_route: Dict[int, List[Tuple[int, int, bool]]] = {}
    for w in windows:
        seq = by_route.setdefault(int(w.route), [])
        for idx in w.rows:
            seq.append((int(idx), int(w.route), bool(w.expert_only)))
    if len(by_route) <= 1:
        return rgs.flatten(windows)

    rng = random.Random(f"routed_async_interleave:{int(seed)}:{int(epoch)}")
    keyed: List[Tuple[float, float, int, int, Tuple[int, int, bool]]] = []
    for r in sorted(by_route):
        seq = by_route[r]
        n_r = len(seq)
        inv_n = 1.0 / float(n_r)
        for j, item in enumerate(seq):
            u = rng.random() * 0.999999
            tie = rng.random()
            keyed.append(((float(j) + u) * inv_n, tie, r, j, item))
    keyed.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))
    return [entry[4] for entry in keyed]


class RoutedAsyncSampler(torch.utils.data.Sampler):
    """DataLoader sampler (batch_size=1, shuffle=False) yielding `(index, route, expert_only, image_key)` tuples.

    - Phase 1 (`shared_frozen=False`): yields stratified window-round-robin across routes (`interleave_route_windows`),
      where every `G_expert` slice is a contiguous single-route window (so <= 1 expert `.grad` ever resides in VRAM)
      while consecutive windows mix artists evenly for multi-window `shared` accumulation.
    - Phase 2 (`shared_frozen=True` at epoch start): yields shuffled contiguous `G_expert` route windows directly.
    - `len(sampler)` is constant (`steps_per_epoch(counts) * G_expert`) across all epochs and phases."""

    def __init__(
        self,
        dataset_group: Any,
        cfg: Any,
        grad_accum_base: int,
        seed: int,
        epoch_value: Any,
        shared_frozen: bool = False,
    ):
        self.dataset_group = dataset_group
        self.cfg = cfg
        self.grad_accum_base = int(grad_accum_base)
        self.group = effective_expert_accum(cfg, grad_accum_base)
        self.shared_group = effective_shared_accum(cfg, grad_accum_base)
        self.seed = int(seed or 0)
        self.epoch_value = epoch_value
        self.ratio = getattr(cfg, "expert_ratio", None)
        self.cap = rgs.effective_expert_cap(cfg, self.group)
        self.trainable = tuple(cfg.trainable_experts)
        self.shared_frozen = (
            bool(shared_frozen)
            or bool(getattr(cfg, "shared_frozen", False))
            or bool(getattr(cfg, "shared_from_path", ""))
            or int(getattr(cfg, "frozen_experts", 0) or 0) > 0
        )
        if epoch_value is not None and hasattr(dataset_group, "attach_epoch_value"):
            dataset_group.attach_epoch_value(epoch_value)
        self._shadow = rgs._ShadowLayout(dataset_group)
        routes = rgs.index_routes(self._shadow)
        self.counts = rgs.window_counts(
            {r: len(v) for r, v in rgs.rows_by_route(routes).items()},
            self.group,
            self.ratio,
            self.trainable,
            self.cap,
        )
        self._len = rgs.steps_per_epoch(self.counts) * self.group
        self.last_epoch: Optional[int] = None
        self.last_windows: List[rgs.Window] = []
        self.last_ordered_windows: List[rgs.Window] = []
        self.last_keys: List[str] = []
        self.last_phase_contiguous: bool = self.shared_frozen

    def __len__(self) -> int:
        return self._len

    def set_shared_frozen(self, frozen: bool) -> None:
        self.shared_frozen = (
            bool(frozen)
            or bool(getattr(self.cfg, "shared_frozen", False))
            or bool(getattr(self.cfg, "shared_from_path", ""))
            or int(getattr(self.cfg, "frozen_experts", 0) or 0) > 0
        )

    def plan_windows(self, epoch: int) -> List[rgs.Window]:
        self._shadow.set_current_epoch(int(epoch))
        rows = rgs._layout_rows(self._shadow)
        layout = [(k, r) for _, k, r in rows]
        windows = rgs.plan_epoch(
            rgs.rows_by_route([r for _, r in layout]),
            self.group,
            self.seed,
            int(epoch),
            self.ratio,
            self.trainable,
            self.cap,
            [(n, k) for n, k, _ in rows] if self.cap is not None else None,
        )
        if len(windows) * self.group != self._len:
            raise RuntimeError(
                f"routed_async_accum: epoch {epoch} planned {len(windows)} windows, expected {self._len // self.group}"
                f" / 에폭 {epoch} 의 계획된 묶음 수가 시작 시점과 다릅니다"
            )
        self.last_epoch = int(epoch)
        self.last_windows = windows
        self.last_keys = [k for k, _ in layout]
        return windows

    def plan_items(self, epoch: int) -> List[Tuple[int, int, bool, str]]:
        windows = self.plan_windows(epoch)
        keys = self.last_keys
        self.last_phase_contiguous = bool(self.shared_frozen)
        ordered = list(windows) if self.shared_frozen else interleave_route_windows(windows, self.seed, int(epoch))
        if not self.shared_frozen and getattr(self.cfg, "shared_order", "stratified") == "balanced":
            ordered = balance_base_windows(ordered, self.seed, int(epoch), self.group, self.shared_group)
        self.last_ordered_windows = ordered
        flat = rgs.flatten(ordered)
        return [(i, r, x, keys[i]) for i, r, x in flat]

    def __iter__(self) -> Iterator[Tuple[int, int, bool, str]]:
        epoch = int(self.epoch_value.value) if self.epoch_value is not None else 0
        return iter(self.plan_items(epoch))


# ======================================================================================================================
# fresh-grad inf-safe async accumulator, CAME selective stepper, local warmup & state hooks
# ======================================================================================================================


@dataclass(frozen=True)
class StepOutcome:
    overflow: bool
    stepped: Tuple[str, ...]
    frozen_shared_now: bool


def _parse_route_ids(route_ids: Any) -> Tuple[int, ...]:
    if route_ids is None:
        return (rgs.SHARED_ROUTE,)
    if isinstance(route_ids, int):
        return (int(route_ids),)
    if isinstance(route_ids, torch.Tensor):
        return tuple(int(v) for v in route_ids.detach().cpu().reshape(-1).tolist())
    return tuple(int(v) for v in route_ids)


def _group_target_name(group_name: str) -> Optional[str]:
    if group_name in ("unet_shared", "unet_shared_dora"):
        return SHARED_TARGET
    if group_name.startswith("unet_expert_"):
        tail = group_name[len("unet_expert_") :]
        if tail.endswith("_dora"):
            tail = tail[: -len("_dora")]
        if tail.isdigit():
            return f"expert_{int(tail)}"
    return None


def _set_group_lr_inplace(group: dict, value: float) -> None:
    lr = group.get("lr")
    if isinstance(lr, torch.Tensor):
        lr.fill_(float(value))
    else:
        group["lr"] = float(value)


def _has_non_finite(grads: Sequence[torch.Tensor]) -> bool:
    """Fast non-mutating check for any inf/nan across `grads` (uses fused AMP kernel with inv_scale=1.0 on fp16/fp32)."""
    if not grads:
        return False
    buckets: Dict[Tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
    for g in grads:
        buckets.setdefault((g.device, g.dtype), []).append(g)
    for (dev, dt), gs in buckets.items():
        if dt in (torch.float16, torch.float32):
            found_inf = torch.zeros((), device=dev, dtype=torch.float32)
            inv_scale = torch.ones((), device=dev, dtype=torch.float32)
            torch._amp_foreach_non_finite_check_and_unscale_(gs, found_inf, inv_scale)
            if float(found_inf.item()) != 0.0:
                return True
        else:
            if not bool(torch.stack([torch.isfinite(g).all() for g in gs]).all().item()):
                return True
    return False


def _check_and_scale_fresh_grads(grads: Sequence[torch.Tensor], alpha: float) -> bool:
    """Check finiteness and multiply `grads` in-place by `alpha`. Returns True if ALL elements are finite, False on any
    inf/nan (using fused `_amp_foreach_non_finite_check_and_unscale_` for fp16/fp32)."""
    if not grads:
        return True
    buckets: Dict[Tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
    for g in grads:
        buckets.setdefault((g.device, g.dtype), []).append(g)
    for (dev, dt), gs in buckets.items():
        if dt in (torch.float16, torch.float32):
            found_inf = torch.zeros((), device=dev, dtype=torch.float32)
            inv_scale = torch.tensor(float(alpha), device=dev, dtype=torch.float32)
            torch._amp_foreach_non_finite_check_and_unscale_(gs, found_inf, inv_scale)
            if float(found_inf.item()) != 0.0:
                return False
        else:
            if not bool(torch.stack([torch.isfinite(g).all() for g in gs]).all().item()):
                return False
            if alpha != 1.0:
                torch._foreach_mul_(gs, float(alpha))
    return True


def _merge_fresh_into_saved(params: Sequence[nn.Parameter], saved: Mapping[int, Optional[torch.Tensor]]) -> None:
    """Add already-scaled `p.grad` (`fresh`) into `saved[id(p)]` in-place where `saved` exists, using `_foreach_add_`."""
    add_buckets: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
    to_restore: List[Tuple[nn.Parameter, torch.Tensor]] = []
    for p in params:
        prev = saved.get(id(p))
        fresh = p.grad
        if prev is not None and fresh is not None:
            pair = add_buckets.setdefault((prev.device, prev.dtype), ([], []))
            pair[0].append(prev)
            pair[1].append(fresh if fresh.dtype == prev.dtype else fresh.to(prev.dtype))
            to_restore.append((p, prev))
        elif prev is not None:
            p.grad = prev
        # else: prev is None -> p.grad already holds scaled `fresh` (or None)
    for prevs, freshs in add_buckets.values():
        torch._foreach_add_(prevs, freshs)
    for p, prev in to_restore:
        p.grad = prev


def _update_grad_scaler(scaler: Any, *, found_inf: bool) -> None:
    if scaler is None or not scaler.is_enabled():
        return
    # Ensure lazy _scale / _growth_tracker tensors exist
    if getattr(scaler, "_scale", None) is None:
        _ = scaler.get_scale()
    scale_t = getattr(scaler, "_scale", None)
    tracker_t = getattr(scaler, "_growth_tracker", None)
    if scale_t is not None and tracker_t is not None:
        inf_t = torch.tensor(1.0 if found_inf else 0.0, device=scale_t.device, dtype=torch.float32)
        torch._amp_update_scale_(
            scale_t,
            tracker_t,
            inf_t,
            scaler.get_growth_factor(),
            scaler.get_backoff_factor(),
            scaler.get_growth_interval(),
        )
    elif found_inf:
        cur = float(scaler.get_scale())
        scaler.update(cur * float(scaler.get_backoff_factor()))


class RoutedAsyncController:
    """Manages per-branch async gradient accumulation, inf-safe AMP unscaling, selective single-call optimizer stepping,
    per-group local LR warmup, automatic early shared freeze, epoch metrics, and --save_state / --resume persistence."""

    def __init__(
        self,
        network: nn.Module,
        optimizer: Any,
        cfg: routed_lokr.RoutedLokrConfig,
        grad_accum_base: int,
        sampler: Optional[RoutedAsyncSampler] = None,
        log: Any = logger,
    ):
        from library import lycoris_algo_fixes as laf

        self.network = network
        self.modules = laf._routed_lokr_modules(network)
        self.raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        # Suppress false PyTorch LRScheduler warning when global lr_scheduler steps before the first async target hits G_t
        self.raw_optimizer._opt_called = True
        self.cfg = cfg
        self.grad_accum_base = int(grad_accum_base)
        self.g_shared = effective_shared_accum(cfg, grad_accum_base)
        self.g_expert = effective_expert_accum(cfg, grad_accum_base)
        self.sampler = sampler
        self.logger = log

        laf._ensure_routed_step_hooks()
        laf._register_expert_only_step_freeze(self.modules)

        self.target_groups: Dict[str, List[dict]] = {}
        self.target_params: Dict[str, List[nn.Parameter]] = {}
        self.refresh_optimizer_groups()

        self.target_window: Dict[str, int] = {
            t: (self.g_shared if t == SHARED_TARGET else self.g_expert) for t in self.target_params
        }
        self.acc_count: Dict[str, int] = {t: 0 for t in self.target_params}
        self.local_step: Dict[str, int] = {t: 0 for t in self.target_params}
        self.epoch_overflows: Dict[str, int] = {t: 0 for t in self.target_params}
        self.total_overflows: int = 0
        self.expert_accum_scale: Dict[str, float] = {}
        self._last_scaler: Any = getattr(optimizer, "scaler", None)
        self.last_effective_lr: Dict[str, float] = {}
        self.shared_frozen: bool = routed_lokr.is_shared_frozen(self.modules)
        if self.sampler is not None:
            self.sampler.set_shared_frozen(self.shared_frozen)

        self._pending_active: List[str] = []
        self._pending_saved: Dict[int, Optional[torch.Tensor]] = {}

    def refresh_optimizer_groups(self) -> None:
        """Bind (or re-bind after `optimizer.load_state_dict` on `--resume`) live `param_groups` dicts to targets."""
        target_groups: Dict[str, List[dict]] = {}
        target_params: Dict[str, List[nn.Parameter]] = {}
        seen_params: Dict[str, set] = {}
        for grp in getattr(self.raw_optimizer, "param_groups", ()):
            gname = str(grp.get("name") or grp.get("lr_description") or "")
            target = _group_target_name(gname)
            if target is None:
                raise _err(
                    f"unexpected non-routed optimizer group {gname!r} (set train_norm=False and remove module_algo_map)",
                    f"라우팅되지 않는 옵티마이저 그룹({gname!r})이 있습니다(train_norm=False, module_algo_map 제거 필요)",
                )
            target_groups.setdefault(target, []).append(grp)
            plist = target_params.setdefault(target, [])
            pseen = seen_params.setdefault(target, set())
            for p in grp.get("params") or ():
                if id(p) not in pseen:
                    pseen.add(id(p))
                    plist.append(p)
        self.target_groups = target_groups
        self.target_params = target_params

    def before_micro_step(self, route_ids: Any, expert_only: bool = False, optimizer: Any = None) -> None:
        """Prepare active targets before `backward()`:
          - `shared`: stash accumulated `p.grad` aside (`saved`, ~165 MiB at shared_factor=8) so multi-window shared
            accumulation is immune to mid-window GradScaler changes and fp16 inf/nan.
          - `expert_e`: accumulate IN-PLACE inside `p.grad` (0 B extra stash buffer!), rescaling only if an active
            GradScaler changed scale mid-window."""
        ids = _parse_route_ids(route_ids)
        expert_only = bool(expert_only)
        active: List[str] = []
        if (
            SHARED_TARGET in self.target_params
            and not self.shared_frozen
            and not (expert_only and all(r >= 0 for r in ids))
        ):
            active.append(SHARED_TARGET)
        for e in sorted({int(r) for r in ids if int(r) >= 0}):
            t = f"expert_{e}"
            if t in self.target_params:
                active.append(t)

        saved: Dict[int, Optional[torch.Tensor]] = {}
        if SHARED_TARGET in active:
            for p in self.target_params[SHARED_TARGET]:
                saved[id(p)] = p.grad
                p.grad = None

        scaler = getattr(optimizer, "scaler", None) if optimizer is not None else self._last_scaler
        if scaler is not None and scaler.is_enabled():
            self._last_scaler = scaler
            cur_scale = float(scaler.get_scale())
            if cur_scale > 0.0:
                for t in active:
                    if t == SHARED_TARGET or self.acc_count.get(t, 0) <= 0:
                        continue
                    prev_scale = float(self.expert_accum_scale.get(t, cur_scale))
                    if prev_scale > 0.0 and cur_scale != prev_scale:
                        grads_e = [p.grad for p in self.target_params[t] if p.grad is not None]
                        if grads_e:
                            torch._foreach_mul_(grads_e, cur_scale / prev_scale)
                        self.expert_accum_scale[t] = cur_scale

        self._pending_active = active
        self._pending_saved = saved

    def _discard_expert_grads(self, target: str, *, failed_row: bool) -> None:
        # For experts epoch_overflows counts discarded *rows*, including any
        # partial window that was accumulated before the non-finite backward.
        self.epoch_overflows[target] += self.acc_count[target] + int(failed_row)
        for p in self.target_params[target]:
            p.grad = None
        self.acc_count[target] = 0
        self.expert_accum_scale.pop(target, None)

    def _align_after_overflow(self, target: str) -> None:
        # Dropped rows still occupy slots in the sampler's contiguous expert window.
        # Clear its incomplete tail at the planned boundary. Older resumes can have
        # already passed it, in which case the mixed partial cannot be separated.
        window = self.target_window[target]
        dropped = self.epoch_overflows[target] % window
        if dropped and dropped + self.acc_count[target] >= window:
            self._discard_expert_grads(target, failed_row=False)

    def after_micro_step(self, optimizer: Any, max_grad_norm: float = 0.0) -> StepOutcome:
        """Validate finiteness, merge `shared` fresh grad into `saved`, advance in-place `expert_e` accumulation,
        unscale ready experts once, step ready targets in one `raw_optimizer.step()` call, and check step-freeze."""
        active = self._pending_active
        saved = self._pending_saved
        self._pending_active = []
        self._pending_saved = {}
        if not active:
            return StepOutcome(overflow=False, stepped=(), frozen_shared_now=False)

        scaler = getattr(optimizer, "scaler", None)
        if scaler is not None:
            self._last_scaler = scaler
        scaler_enabled = bool(scaler is not None and scaler.is_enabled())
        scale = float(scaler.get_scale()) if scaler_enabled else 1.0
        if scale <= 0.0:
            scale = 1.0

        # 1) Check finiteness across all active targets BEFORE touching `saved`
        shared_ok = True
        if SHARED_TARGET in active:
            fresh_s = [p.grad for p in self.target_params[SHARED_TARGET] if p.grad is not None]
            alpha_s = float(self.grad_accum_base) / (scale * float(self.target_window[SHARED_TARGET]))
            shared_ok = _check_and_scale_fresh_grads(fresh_s, alpha_s)

        experts_ok = True
        if shared_ok:
            for t in active:
                if t == SHARED_TARGET:
                    continue
                grads_e = [p.grad for p in self.target_params[t] if p.grad is not None]
                if _has_non_finite(grads_e):
                    experts_ok = False
                    break

        if not (shared_ok and experts_ok):
            if SHARED_TARGET in active:
                for p in self.target_params[SHARED_TARGET]:
                    p.grad = saved.get(id(p))
                self.epoch_overflows[SHARED_TARGET] = self.epoch_overflows.get(SHARED_TARGET, 0) + 1
            for t in active:
                if t == SHARED_TARGET:
                    continue
                self._discard_expert_grads(t, failed_row=True)
            self.total_overflows += 1
            if scaler_enabled:
                _update_grad_scaler(scaler, found_inf=True)
            return StepOutcome(overflow=True, stepped=(), frozen_shared_now=False)

        # 2) Merge clean scaled `shared` fresh grad into `saved` and advance in-place `expert_e` counters
        if SHARED_TARGET in active:
            _merge_fresh_into_saved(self.target_params[SHARED_TARGET], saved)
            self.acc_count[SHARED_TARGET] += 1
        for t in active:
            if t == SHARED_TARGET:
                continue
            if self.acc_count[t] == 0:
                self.expert_accum_scale[t] = scale
            self.acc_count[t] += 1
            if self.epoch_overflows[t]:
                self._align_after_overflow(t)
            if self.acc_count[t] >= self.target_window[t]:
                used_scale = float(self.expert_accum_scale.pop(t, scale))
                alpha_e = float(self.grad_accum_base) / (used_scale * float(self.target_window[t]))
                grads_e = [p.grad for p in self.target_params[t] if p.grad is not None]
                if grads_e and alpha_e != 1.0:
                    torch._foreach_mul_(grads_e, alpha_e)

        ready = [t for t in active if self.acc_count[t] >= self.target_window[t]]
        if not ready:
            return StepOutcome(overflow=False, stepped=(), frozen_shared_now=False)

        # 3) Clip each ready target independently (matching grouped single-expert clipping)
        clip_val = float(max_grad_norm or 0.0)
        if clip_val > 0.0:
            for t in ready:
                params_t = [p for p in self.target_params[t] if p.grad is not None]
                if params_t:
                    torch.nn.utils.clip_grad_norm_(params_t, clip_val)

        # 4) Pointer-swap non-ready accumulated grads to None so raw_optimizer.step() skips them cleanly
        ready_set = set(ready)
        stashed_non_ready: List[Tuple[nn.Parameter, torch.Tensor]] = []
        for t, params in self.target_params.items():
            if t in ready_set:
                continue
            for p in params:
                if p.grad is not None:
                    stashed_non_ready.append((p, p.grad))
                    p.grad = None

        # 5) Apply per-target local warmup LR scale in-place (.fill_() keeps tensor identity for CAME compile_step)
        saved_lrs: List[Tuple[dict, float]] = []
        warmup = int(getattr(self.cfg, "local_warmup_steps", 0) or 0)
        for t in ready:
            w_scale = min(1.0, float(self.local_step[t] + 1) / float(warmup)) if warmup > 0 else 1.0
            for grp in self.target_groups[t]:
                lr_obj = grp.get("lr")
                cur_lr = float(lr_obj.detach().item()) if isinstance(lr_obj, torch.Tensor) else float(lr_obj)
                eff_lr = cur_lr * w_scale
                self.last_effective_lr[t] = eff_lr
                if warmup > 0 and w_scale != 1.0:
                    saved_lrs.append((grp, cur_lr))
                    _set_group_lr_inplace(grp, eff_lr)

        try:
            self.raw_optimizer.step()
        finally:
            for grp, cur_lr in saved_lrs:
                _set_group_lr_inplace(grp, cur_lr)
            for t in ready:
                for p in self.target_params[t]:
                    p.grad = None
                self.acc_count[t] = 0
                self.expert_accum_scale.pop(t, None)
                self.local_step[t] += 1
            for p, g in stashed_non_ready:
                p.grad = g

        # Tick GradScaler growth only at clean expert window boundaries so in-place expert grads keep constant scale
        if scaler_enabled and all(self.acc_count[k] == 0 for k in self.target_params if k != SHARED_TARGET):
            _update_grad_scaler(scaler, found_inf=False)

        frozen_now = False
        freeze_steps = int(getattr(self.cfg, "shared_freeze_steps", 0) or 0)
        if not self.shared_frozen and freeze_steps > 0 and self.local_step.get(SHARED_TARGET, 0) >= freeze_steps:
            self.freeze_shared(
                reason=f"shared local_step={self.local_step[SHARED_TARGET]} >= routed_shared_freeze_steps={freeze_steps}"
            )
            frozen_now = True

        return StepOutcome(overflow=False, stepped=tuple(ready), frozen_shared_now=frozen_now)

    def freeze_shared(self, reason: str = "") -> int:
        """Freeze `shared.*` and `dora_scale` in-place (+0 B VRAM) and discard any partial shared gradient."""
        frozen_tensors = routed_lokr.freeze_shared_branch(self.modules)
        for p in self.target_params.get(SHARED_TARGET, ()):
            p.grad = None
        if SHARED_TARGET in self.acc_count:
            self.acc_count[SHARED_TARGET] = 0
        was_frozen = self.shared_frozen
        self.shared_frozen = True
        if not was_frozen:
            note = f" ({reason})" if reason else ""
            self.logger.info(
                f"routed_async_accum: froze shared branch + dora_scale ({frozen_tensors} tensors, +0 B VRAM){note}"
                f" / 공통 브랜치 및 dora_scale 동결 완료({frozen_tensors}개 텐서, 추가 VRAM 0B){note}"
            )
        return frozen_tensors

    def on_epoch_end(self, epoch_1based: int) -> Dict[str, float]:
        """Verify expert acc_count == 0 invariant, apply epoch-based shared freeze, sync Phase 2 sampler, and log norms."""
        for e in self.cfg.trainable_experts:
            t = f"expert_{e}"
            if t not in self.target_params:
                continue
            rem = int(self.acc_count.get(t, 0))
            ovf = int(self.epoch_overflows.get(t, 0))
            g_ex = int(self.target_window[t])
            if rem != 0:
                if ovf == 0 or (rem + ovf) % g_ex != 0:
                    raise RuntimeError(
                        f"routed_async_accum: {t} ended epoch {epoch_1based} with acc_count={rem}/{g_ex}"
                        f" (overflows={ovf}) / {t} 가 에폭 {epoch_1based} 끝에서 자투리 누적({rem}/{g_ex})이 남았습니다"
                    )
                for p in self.target_params[t]:
                    p.grad = None
                self.acc_count[t] = 0
                self.expert_accum_scale.pop(t, None)
                self.logger.info(
                    f"routed_async_accum: {t} cleared {rem}/{g_ex} partial grad left by {ovf} fp16 overflow(s)"
                    f" to re-align epoch {epoch_1based} boundary"
                )
        for t in self.epoch_overflows:
            self.epoch_overflows[t] = 0

        freeze_ep = int(getattr(self.cfg, "shared_freeze_epoch", 0) or 0)
        if not self.shared_frozen and freeze_ep > 0 and int(epoch_1based) >= freeze_ep:
            self.freeze_shared(reason=f"epoch {epoch_1based} >= routed_shared_freeze_epoch={freeze_ep}")

        if self.sampler is not None:
            self.sampler.set_shared_frozen(self.shared_frozen)

        norms = routed_lokr.branch_norms_summary(self.modules)
        step_parts = [f"S={self.local_step.get(SHARED_TARGET, 0)}"]
        norm_parts = [f"|S|={norms.get('shared', 0.0):.3f}"]
        metrics: Dict[str, float] = {
            "routed/shared_frozen": 1.0 if self.shared_frozen else 0.0,
            "routed/steps_shared": float(self.local_step.get(SHARED_TARGET, 0)),
            "routed/norm_shared": float(norms.get("shared", 0.0)),
        }
        for e in self.cfg.trainable_experts:
            label = rgs.route_label(self.cfg, e)
            st = int(self.local_step.get(f"expert_{e}", 0))
            nm = float(norms.get(f"expert_{e}", 0.0))
            step_parts.append(f"{label}={st}")
            norm_parts.append(f"|{label}|={nm:.3f}")
            metrics[f"routed/steps_expert_{e}"] = float(st)
            metrics[f"routed/norm_expert_{e}"] = nm

        self.logger.info(
            f"routed_async_accum epoch {epoch_1based}: shared_frozen={self.shared_frozen},"
            f" steps=({', '.join(step_parts)}), norms=({', '.join(norm_parts)})"
        )
        return metrics

    def _accumulating_param_ids(self) -> set:
        return {
            id(p) for t, cnt in self.acc_count.items() if cnt > 0 for p in self.target_params[t]
        }

    def _balanced_plan(self) -> Optional[dict]:
        """Inputs needed to replay balanced slots when skipping already-consumed batches."""
        if getattr(self.cfg, "shared_order", "stratified") != "balanced":
            return None
        plan = {
            "version": 1,
            "shared_accum": self.g_shared,
            "expert_accum": self.g_expert,
            "loop_accum": self.grad_accum_base,
        }
        if self.sampler is not None:
            plan["seed"] = self.sampler.seed
            plan["routes"] = [
                [rgs.route_label(self.cfg, r), c.rows, c.base, c.boost]
                for r, c in sorted(self.sampler.counts.items())
            ]
        return plan

    def save_state(self, output_dir: str) -> None:
        """Persist `routed_async_state.json` and any non-zero partial accumulated gradients (`routed_async_grads.safetensors`)."""
        os.makedirs(output_dir, exist_ok=True)
        state = {
            "version": 1,
            "shared_frozen": bool(self.shared_frozen),
            "sampler_shared_frozen": bool(self.sampler.shared_frozen) if self.sampler is not None else bool(self.shared_frozen),
            "acc_count": {k: int(v) for k, v in self.acc_count.items()},
            "local_step": {k: int(v) for k, v in self.local_step.items()},
            "epoch_overflows": {k: int(v) for k, v in self.epoch_overflows.items()},
            "total_overflows": int(self.total_overflows),
            "expert_accum_scale": {k: float(v) for k, v in self.expert_accum_scale.items()},
        }
        plan = self._balanced_plan()
        if plan is not None:
            state["balanced_plan"] = plan
        json_path = os.path.join(output_dir, STATE_JSON_FILE)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

        active_param_ids = self._accumulating_param_ids()
        grad_tensors: Dict[str, torch.Tensor] = {}
        if active_param_ids:
            for name, p in self.network.named_parameters():
                if id(p) in active_param_ids and p.grad is not None:
                    grad_tensors[name] = p.grad.detach().cpu().contiguous()

        grads_path = os.path.join(output_dir, STATE_GRADS_FILE)
        if grad_tensors:
            save_file(grad_tensors, grads_path)
        elif os.path.exists(grads_path):
            os.remove(grads_path)
        self.logger.info(
            f"routed_async_accum: saved state to {json_path} (shared_frozen={self.shared_frozen},"
            f" saved_partial_grads={len(grad_tensors)})"
        )

    def load_state(self, input_dir: str) -> bool:
        """Restore controller state and any partial accumulated gradients from `input_dir`. Returns True if loaded."""
        json_path = os.path.join(input_dir, STATE_JSON_FILE)
        if not os.path.exists(json_path):
            return False
        with open(json_path, "r", encoding="utf-8") as f:
            state = json.load(f)

        # Legacy states used the stratified order. Phase 2 uses the same direct
        # order for both policies, even when the shared branch froze mid-run.
        if not state.get("sampler_shared_frozen", False) and state.get("balanced_plan") != self._balanced_plan():
            raise _err(
                "cannot replay the saved windows: restore routed_shared_order, seed, accumulation sizes and route counts",
                "저장된 묶음 순서를 재현할 수 없습니다. routed_shared_order, seed, 누적 크기와 라우트 구성을 복원하세요",
            )

        for k, v in (state.get("acc_count") or {}).items():
            if k in self.acc_count:
                self.acc_count[k] = int(v)
        for k, v in (state.get("local_step") or {}).items():
            if k in self.local_step:
                self.local_step[k] = int(v)
        for k, v in (state.get("epoch_overflows") or {}).items():
            if k in self.epoch_overflows:
                self.epoch_overflows[k] = int(v)
        self.total_overflows = int(state.get("total_overflows", 0))
        self.expert_accum_scale = {
            k: float(v) for k, v in (state.get("expert_accum_scale") or {}).items() if k in self.target_params
        }

        for params in self.target_params.values():
            for p in params:
                p.grad = None

        self.shared_frozen = bool(state.get("shared_frozen", False))
        if self.shared_frozen:
            routed_lokr.freeze_shared_branch(self.modules)
            if SHARED_TARGET in self.acc_count:
                self.acc_count[SHARED_TARGET] = 0
        if self.sampler is not None:
            self.sampler.set_shared_frozen(bool(state.get("sampler_shared_frozen", self.shared_frozen)))

        for t in self.target_params:
            if t != SHARED_TARGET and self.epoch_overflows[t]:
                self._align_after_overflow(t)

        grads_path = os.path.join(input_dir, STATE_GRADS_FILE)
        loaded_grads = 0
        if os.path.exists(grads_path):
            active_param_ids = self._accumulating_param_ids()
            saved_grads = load_file(grads_path, device="cpu")
            named = dict(self.network.named_parameters())
            for name, g in saved_grads.items():
                p = named.get(name)
                if p is not None and p.requires_grad and id(p) in active_param_ids:
                    p.grad = g.to(device=p.device, dtype=p.dtype)
                    loaded_grads += 1

        self.logger.info(
            f"routed_async_accum: loaded state from {json_path} (shared_frozen={self.shared_frozen},"
            f" local_step={self.local_step}, acc_count={self.acc_count}, restored_partial_grads={loaded_grads})"
        )
        return True


class StandaloneSharedFreezeController:
    """Lightweight shared auto-freeze + branch norm logger when routed_shared_freeze_steps/epoch is used without
    routed_async_accum=true (e.g. with routed_group_steps=true or plain routed-lokr)."""

    def __init__(self, network: nn.Module, cfg: routed_lokr.RoutedLokrConfig, log: Any = logger):
        from library import lycoris_algo_fixes as laf

        self.network = network
        self.modules = laf._routed_lokr_modules(network)
        self.cfg = cfg
        self.logger = log
        laf._ensure_routed_step_hooks()
        laf._register_expert_only_step_freeze(self.modules)
        self.shared_steps: int = 0
        self.shared_frozen: bool = routed_lokr.is_shared_frozen(self.modules)

    def on_sync_step_after_optimizer(self, shared_had_grad: bool) -> bool:
        if self.shared_frozen:
            return False
        if shared_had_grad:
            self.shared_steps += 1
        freeze_steps = int(getattr(self.cfg, "shared_freeze_steps", 0) or 0)
        if freeze_steps > 0 and self.shared_steps >= freeze_steps:
            n = routed_lokr.freeze_shared_branch(self.modules)
            self.shared_frozen = True
            self.logger.info(
                f"routed-lokr: froze shared branch + dora_scale ({n} tensors) at shared_steps={self.shared_steps}"
                f" >= routed_shared_freeze_steps={freeze_steps}"
            )
            return True
        return False

    def on_epoch_end(self, epoch_1based: int) -> Dict[str, float]:
        freeze_ep = int(getattr(self.cfg, "shared_freeze_epoch", 0) or 0)
        if not self.shared_frozen and freeze_ep > 0 and int(epoch_1based) >= freeze_ep:
            n = routed_lokr.freeze_shared_branch(self.modules)
            self.shared_frozen = True
            self.logger.info(
                f"routed-lokr: froze shared branch + dora_scale ({n} tensors) at epoch {epoch_1based}"
                f" >= routed_shared_freeze_epoch={freeze_ep}"
            )
        norms = routed_lokr.branch_norms_summary(self.modules)
        metrics: Dict[str, float] = {
            "routed/shared_frozen": 1.0 if self.shared_frozen else 0.0,
            "routed/steps_shared": float(self.shared_steps),
            "routed/norm_shared": float(norms.get("shared", 0.0)),
        }
        for e in self.cfg.trainable_experts:
            metrics[f"routed/norm_expert_{e}"] = float(norms.get(f"expert_{e}", 0.0))
        return metrics

    def save_state(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, STATE_JSON_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "shared_frozen": self.shared_frozen, "shared_steps": self.shared_steps}, f)

    def load_state(self, input_dir: str) -> bool:
        path = os.path.join(input_dir, STATE_JSON_FILE)
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.shared_steps = int(data.get("shared_steps", 0))
        self.shared_frozen = bool(data.get("shared_frozen", False))
        if self.shared_frozen:
            routed_lokr.freeze_shared_branch(self.modules)
        return True
