# Routed-LoKr grouped optimizer steps (network_args routed_group_steps=true, routed_expert_ratio="w0,w1,...").
#
# routed_group_steps: every optimizer step is exactly G = gradient_accumulation_steps micro-batches (batch size 1) of
# one route (expert 0..K-1, or -1 = shared only). One epoch is a base pass - every row once, grouped by route, shuffled
# within the route, cut into windows of G; a route's last partial window is topped up from the same route (without
# replacement while possible) - and the windows of all routes are shuffled together. The order is a pure function of
# (seed, epoch) and the dataset's per-epoch bucket layout (itself a function of the dataset seed and the epoch). The
# feature needs a fixed seed, and a resume always skips to the window position inside the epoch (train_network.py
# resume_start: with this sampler the trainer skips (resumed_step % steps_per_epoch) x G micro-batches even without
# --skip_until_initial_step), so it continues the same sequence.
#
# routed_expert_ratio (needs routed_group_steps): one weight w_e per trainable expert. With base_e the expert's base
# windows, unit = max(base_e / w_e), T_e = round_half_up(unit * w_e) (exact rational arithmetic) and
# boost_e = T_e - base_e extra windows are drawn from a shuffled cycle of the expert's rows. A boost window is
# expert-only: the routed forward computes the shared branch and dora_scale without gradient (grad None, their optimizer
# groups skip the step); the expert and its expert_dora_delta train as usual. Route -1 gets no boost. What would still
# change the shared weights on a boost step is refused at start-up: --scale_weight_norms, weight_noise_sigma, non-routed
# network modules (train_norm / module_algo_map), and optimizers with step_func or group counters other than 'step'
# (Schedule-Free k / weight_sum / lr_max). On a boost step the LR scheduler still advances (it counts optimizer steps)
# and max_grad_norm clips the expert gradient alone.
#
# routed_expert_cap (needs routed_group_steps): one whole number C_e per trainable expert (0 = no cap). An expert whose
# base pass has more than C_e windows gets exactly C_e base windows per epoch, drawn from a rotating subset of its rows:
# a stream of shuffled passes over the expert's rows (row id = dataset number + image key, so a repeated image counts
# once per repeat; at a new pass the copies already in the open epoch go last), epoch k (1-based) takes the stream's
# k-th slice of C_e x G rows. Every row is used once per pass and a pass spans rows / (C_e x G) epochs, so the coverage
# stays even across epochs. The stream depends on (seed, route, row ids, C_e x G) only, not on the bucket layout.
# routed_expert_ratio then sees the capped base (T_e from min(base_e, C_e)). Uncapped experts plan exactly as before.
#
# The DataLoader yields (index, route, expert_only, image key) tuples to train_util.DatasetGroup.__getitem__, which
# checks the example's route and row against the planned ones and sets example["routed_expert_only"]; the trainer passes
# it on to lycoris_algo_fixes.set_route_experts. len(sampler) = windows * G, so every count derived from
# len(train_dataloader) (max_train_steps from epochs, the LR schedule, epochs, save/sample every N epochs, the progress
# bar, the resume skip) counts windows as optimizer steps.

from __future__ import annotations

import bisect
import copy
import json
import logging
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

SHARED_ROUTE = -1
METADATA_KEYS = ("ss_routed_group_steps", "ss_routed_expert_ratio", "ss_routed_group_windows")


def _err(en: str, ko: str) -> ValueError:
    return ValueError(f"routed_group_steps: {en} / routed_group_steps: {ko}")


@dataclass(frozen=True)
class RouteCount:
    route: int
    rows: int
    base: int  # ceil(rows / G): the base pass (every row once)
    top_up: int  # rows repeated to fill the route's last base window
    boost: int  # routed_expert_ratio: expert-only windows
    capped_from: int = 0  # routed_expert_cap: the uncapped base windows when the cap applies (0 = not capped)

    @property
    def windows(self) -> int:
        return self.base + self.boost


@dataclass(frozen=True)
class Window:
    route: int
    expert_only: bool
    rows: Tuple[int, ...]


def _fraction(x: Any) -> Fraction:
    """Exact value of a ratio weight: a float as its shortest decimal (0.7 -> 7/10, as typed), not its binary value."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        return Fraction(repr(x))
    return Fraction(x)


def round_half_up(x: Any) -> int:
    return int(math.floor(_fraction(x) + Fraction(1, 2)))


def effective_expert_cap(cfg: Any, group: int) -> Optional[Tuple[int, ...]]:
    """Effective window cap per trainable expert: converts routed_expert_cap_rows (images) -> ceil(rows / group)
    windows when set, otherwise returns routed_expert_cap."""
    G = int(group)
    cap_rows = getattr(cfg, "expert_cap_rows", None)
    if cap_rows is not None:
        if G < 1:
            raise _err(f"gradient_accumulation_steps must be >= 1, got {G}",
                       f"gradient_accumulation_steps 는 1 이상이어야 합니다({G})")
        converted = tuple(0 if int(r) <= 0 else -(-int(r) // G) for r in cap_rows)
        return converted if any(converted) else None
    return getattr(cfg, "expert_cap", None)


def cap_by_route(cap: Optional[Sequence[int]], trainable: Sequence[int]) -> Dict[int, int]:
    """routed_expert_cap as {expert: C} for the capped experts (`cap[i]` belongs to expert `trainable[i]`, 0 = none)."""
    if cap is None:
        return {}
    trainable = [int(e) for e in trainable]
    if len(cap) != len(trainable):
        raise _err(f"routed_expert_cap has {len(cap)} values for {len(trainable)} trainable experts",
                   f"routed_expert_cap 값 {len(cap)}개, 학습하는 전문가 {len(trainable)}개")
    if any(int(c) < 0 for c in cap):
        raise _err(f"routed_expert_cap={list(cap)}: every value must be >= 0", f"routed_expert_cap={list(cap)}: 0 이상이어야 합니다")
    return {e: int(c) for e, c in zip(trainable, cap) if int(c) > 0}


def window_counts(
    rows_per_route: Mapping[int, int],
    group: int,
    ratio: Optional[Sequence[float]] = None,
    trainable: Sequence[int] = (),
    cap: Optional[Sequence[int]] = None,
) -> Dict[int, RouteCount]:
    """Per route (sorted): rows, base windows, top-up rows and boost windows. `ratio[i]` weighs expert `trainable[i]`,
    `cap[i]` (routed_expert_cap, 0 = none) caps its base windows."""
    G = int(group)
    if G < 1:
        raise _err(f"gradient_accumulation_steps must be >= 1, got {G}", f"gradient_accumulation_steps 는 1 이상이어야 합니다({G})")
    rows = {int(r): int(n) for r, n in rows_per_route.items() if int(n) > 0}
    base = {r: -(-n // G) for r, n in rows.items()}
    capped_from: Dict[int, int] = {}
    for e, c in cap_by_route(cap, trainable).items():
        if base.get(e, 0) > c:
            capped_from[e] = base[e]
            base[e] = c
    boost: Dict[int, int] = {}
    if ratio is not None:
        trainable = [int(e) for e in trainable]
        if len(ratio) != len(trainable):
            raise _err(f"routed_expert_ratio has {len(ratio)} weights for {len(trainable)} trainable experts",
                       f"routed_expert_ratio 가중치 {len(ratio)}개, 학습하는 전문가 {len(trainable)}개")
        empty = [e for e in trainable if rows.get(e, 0) == 0]
        if empty:
            raise _err(f"routed_expert_ratio: expert(s) {empty} have no training rows, so no windows can be drawn for"
                       " them; remove the expert or add images",
                       f"routed_expert_ratio: 전문가 {empty} 에 학습 그림이 없어 묶음을 만들 수 없습니다."
                       " 전문가를 빼거나 그림을 넣으세요")
        weights = [_fraction(w) for w in ratio]
        unit = max(Fraction(base[e]) / w for e, w in zip(trainable, weights))
        for e, w in zip(trainable, weights):
            boost[e] = max(0, round_half_up(unit * w) - base[e])
    return {
        r: RouteCount(route=r, rows=rows[r], base=base[r], top_up=0 if r in capped_from else base[r] * G - rows[r],
                      boost=boost.get(r, 0), capped_from=capped_from.get(r, 0))
        for r in sorted(rows)
    }


def steps_per_epoch(counts: Mapping[int, RouteCount]) -> int:
    return sum(c.windows for c in counts.values())


def _fill(rng: random.Random, need: int, avoid: Sequence[int], pool: Sequence[int], cycle: Sequence[int]) -> List[int]:
    """`need` rows: first from `pool` (shuffled, without replacement), then from shuffled passes over `cycle`; rows in
    `avoid` (already in the window) go to the end of each pass so a window repeats a row only when it must."""
    out: List[int] = []
    first = list(pool)
    rng.shuffle(first)
    out.extend(first[:need])
    while len(out) < need:
        cyc = list(cycle)
        rng.shuffle(cyc)
        taken = set(avoid) | set(out)
        cyc = [x for x in cyc if x not in taken] + [x for x in cyc if x in taken]
        out.extend(cyc[: need - len(out)])
    return out


def cap_slice(ids: Sequence[Any], need: int, seed: int, route: int, epoch: int) -> List[Any]:
    """routed_expert_cap: the row ids a capped route trains on in `epoch` - slice k = max(epoch - 1, 0) (epochs count
    from 1) of `need` ids from a stream of shuffled passes over `ids` (every id once per pass, a repeated id once per
    repeat; at a new pass as many copies of an id as the open slice holds go last, so a slice holds an id at most as
    often as its repeats).
    Depends on (sorted ids, need, seed, route) and the slice number only."""
    need = int(need)
    ordered = sorted(ids)
    if not 0 < need < len(ordered):
        raise _err(f"route {route}: a capped slice of {need} rows needs more than {need} rows, got {len(ordered)}",
                   f"라우트 {route}: 상한 {need}장을 쓰려면 그보다 많은 행이 있어야 합니다({len(ordered)}장)")
    k = max(int(epoch) - 1, 0)
    end = (k + 1) * need
    stream: List[Any] = []
    p = 0
    while len(stream) < end:
        cur = list(ordered)
        random.Random(f"routed_group_steps_cap:{int(seed)}:{int(route)}:{p}").shuffle(cur)
        # as many copies of each id as the open slice already holds go last (copy by copy: an id repeated m times
        # keeps m - t copies in front when t are in the open slice), so the slice reaches them only past n - t rows
        left: Dict[Any, int] = {}
        for x in stream[len(stream) // need * need:]:
            left[x] = left.get(x, 0) + 1
        if left:
            front: List[Any] = []
            back: List[Any] = []
            for x in cur:
                if left.get(x, 0) > 0:
                    left[x] -= 1
                    back.append(x)
                else:
                    front.append(x)
            cur = front + back
        stream.extend(cur)
        p += 1
    return stream[k * need:end]


def plan_epoch(
    rows_by_route: Mapping[int, Sequence[int]],
    group: int,
    seed: int,
    epoch: int,
    ratio: Optional[Sequence[float]] = None,
    trainable: Sequence[int] = (),
    cap: Optional[Sequence[int]] = None,
    row_ids: Optional[Any] = None,
) -> List[Window]:
    """The epoch's optimizer-step windows, in training order. Deterministic in (rows_by_route, group, seed, epoch, ratio,
    cap, row_ids). `row_ids[i]` (routed_expert_cap) names the row behind index i across epochs - rows with the same id
    are interchangeable; default: the index itself."""
    G = int(group)
    routes = {int(r): sorted(int(i) for i in rows) for r, rows in rows_by_route.items() if len(rows)}
    counts = window_counts({r: len(v) for r, v in routes.items()}, G, ratio, trainable, cap)
    rng = random.Random(f"routed_group_steps:{int(seed)}:{int(epoch)}")
    windows: List[Window] = []
    for r in sorted(routes):
        rows = list(routes[r])
        rng.shuffle(rows)
        if counts[r].capped_from:
            need = counts[r].base * G
            pool: Dict[Any, List[int]] = {}
            for i in sorted(rows):
                pool.setdefault(i if row_ids is None else row_ids[i], []).append(i)
            chosen: List[int] = []
            for rid in cap_slice(list(k for k, v in pool.items() for _ in v), need, seed, r, epoch):
                if not pool.get(rid):
                    raise RuntimeError(f"routed_group_steps: route {r}: capped slice wants row {rid!r} more often than"
                                       f" the epoch has it / 라우트 {r}: 상한 조각이 이번 에폭에 없는 행({rid!r})을 요구합니다")
                chosen.append(pool[rid].pop())
            rng.shuffle(chosen)
            for start in range(0, need, G):
                windows.append(Window(r, False, tuple(chosen[start:start + G])))
        else:
            for start in range(0, len(rows), G):
                w = rows[start:start + G]
                if len(w) < G:
                    # top up from the route's rows outside this window first (no repeats while possible)
                    w = w + _fill(rng, G - len(w), w, rows[:start], rows)
                windows.append(Window(r, False, tuple(w)))
        n_boost = counts[r].boost
        if n_boost:
            # a shuffled cycle over the route's rows; at a new pass the rows already in the open window go last
            need = n_boost * G
            stream: List[int] = []
            cur: List[int] = []
            pos = 0
            while len(stream) < need:
                if pos >= len(cur):
                    cur = list(rows)
                    rng.shuffle(cur)
                    pos = 0
                    if len(rows) >= G:
                        open_window = set(stream[len(stream) // G * G:])
                        cur = [x for x in cur if x not in open_window] + [x for x in cur if x in open_window]
                stream.append(cur[pos])
                pos += 1
            for k in range(n_boost):
                windows.append(Window(r, True, tuple(stream[k * G:(k + 1) * G])))
    rng.shuffle(windows)
    return windows


def flatten(windows: Sequence[Window]) -> List[Tuple[int, int, bool]]:
    return [(int(i), w.route, w.expert_only) for w in windows for i in w.rows]


# ======================================================================================================================
# dataset side
# ======================================================================================================================


def _sources(dataset_group: Any) -> List[Tuple[Any, Any]]:
    datasets = getattr(dataset_group, "datasets", None) or [dataset_group]
    return [(ds, getattr(ds, "dreambooth_dataset_delegate", None) or ds) for ds in datasets]


def _layout_rows(dataset_group: Any) -> List[Tuple[int, str, int]]:
    """(dataset number, image key, route) of every DatasetGroup index under the datasets' current bucket layout."""
    layout: List[Tuple[int, str, int]] = []
    for n, (ds, src) in enumerate(_sources(dataset_group)):
        indices = src.buckets_indices
        if len(indices) != len(ds):
            raise _err(f"dataset length {len(ds)} differs from its bucket batch list ({len(indices)})",
                       f"데이터셋 길이({len(ds)})와 버킷 배치 목록 길이({len(indices)})가 다릅니다")
        for bi in indices:
            key = src.batch_buckets[bi.bucket_index][bi.batch_index * bi.bucket_batch_size]
            r = getattr(src.image_data[key], "route_expert_id", None)
            layout.append((n, key, SHARED_ROUTE if r is None else int(r)))
    return layout


def index_layout(dataset_group: Any) -> List[Tuple[str, int]]:
    """(image key, route) of every DatasetGroup index under the datasets' current bucket layout (batch size 1)."""
    return [(key, r) for _, key, r in _layout_rows(dataset_group)]


def index_routes(dataset_group: Any) -> List[int]:
    """The route of every DatasetGroup index under the datasets' current bucket layout (batch size 1: one row each)."""
    return [r for _, r in index_layout(dataset_group)]


def index_key(dataset_group: Any, index: int) -> str:
    """The image key DatasetGroup index `index` reads under the current layout (after the fetch's epoch sync)."""
    cum = getattr(dataset_group, "cumulative_sizes", None)
    datasets = _sources(dataset_group)
    d = bisect.bisect_right(cum, int(index)) if cum else 0
    local = int(index) - (cum[d - 1] if (cum and d) else 0)
    src = datasets[d][1]
    bi = src.buckets_indices[local]
    return src.batch_buckets[bi.bucket_index][bi.batch_index * bi.bucket_batch_size]


_LAYOUT_ATTRS = ("buckets_indices", "batch_buckets")


class _ShadowLayout:
    """A private copy of the datasets' bucket batch lists, brought to an epoch with the datasets' own set_current_epoch
    (shuffle_buckets), one epoch at a time as the datasets do. The planner reads the epoch's layout here, so this process's
    datasets are not shuffled ahead of their first fetch and the process-global `random` (which shuffle_buckets reseeds)
    is restored afterwards: the main process's random stream is what it was without the sampler."""

    def __init__(self, dataset_group: Any):
        memo: Dict[int, Any] = {}
        self.datasets = []
        for ds in getattr(dataset_group, "datasets", None) or [dataset_group]:
            clone = self._clone(ds, memo)
            delegate = getattr(ds, "dreambooth_dataset_delegate", None)
            if delegate is not None:  # ControlNet: the dataset shuffles its delegate's (shared) batch lists
                clone.dreambooth_dataset_delegate = self._clone(delegate, memo)
            self.datasets.append(clone)

    @staticmethod
    def _clone(obj: Any, memo: Dict[int, Any]) -> Any:
        clone = copy.copy(obj)
        for name in _LAYOUT_ATTRS:
            if hasattr(obj, name):
                setattr(clone, name, copy.deepcopy(getattr(obj, name), memo))
        clone.__dict__.pop("_epoch_value", None)
        return clone

    def set_current_epoch(self, epoch: int) -> None:
        state = random.getstate()
        try:
            for ds in self.datasets:
                ds.set_current_epoch(int(epoch))
        finally:
            random.setstate(state)


def rows_by_route(routes: Sequence[int]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for i, r in enumerate(routes):
        out.setdefault(int(r), []).append(i)
    return out


def _network_arg(args: Any, key: str) -> Optional[str]:
    for item in getattr(args, "network_args", None) or ():
        if isinstance(item, str) and "=" in item and item.split("=", 1)[0].strip() == key:
            return item.split("=", 1)[1].strip()
    return None


def check_args(args: Any, dataset_group: Any, cfg: Any, num_processes: Optional[int] = None,
               seed_given: Optional[bool] = None) -> None:
    """Start-up refusals for routed_group_steps (bilingual ValueError). num_processes and seed_given (the run set a
    fixed seed, not None / -1) are checked when given."""
    if not getattr(cfg, "group_steps", False):
        return
    if seed_given is not None and not seed_given:
        raise _err("needs a fixed seed (seed = N, not empty / -1): the window order is planned from it, and a resume must"
                   " plan the same order",
                   "고정 seed 가 필요합니다(seed = N, 비우거나 -1 이면 안 됨). 묶음 순서를 seed 로 정하므로 재개할 때"
                   " 같은 순서를 만들어야 합니다")
    if int(getattr(args, "step_rows", 0) or 0) > 0:
        raise _err("--step_rows cannot be combined with routed_group_steps (the optimizer step is G micro-batches of one"
                   " route)", "--step_rows 는 routed_group_steps 와 함께 쓸 수 없습니다(한 스텝 = 같은 라우트 G개)")
    if getattr(args, "dataset_class", None):
        raise _err("--dataset_class is not supported (the bucket batch list is needed)",
                   "--dataset_class 는 지원하지 않습니다(버킷 배치 목록이 필요합니다)")
    if num_processes is not None and int(num_processes) > 1:
        raise _err(f"runs on a single process, got {num_processes} (the windows are planned from one batch stream)",
                   f"단일 프로세스에서만 동작합니다(현재 {num_processes}개)")
    if getattr(cfg, "expert_ratio", None) is not None:
        # a boost window must leave the shared branch and dora_scale as they are; these change them outside the
        # optimizer step
        if getattr(args, "scale_weight_norms", None):
            raise _err("routed_expert_ratio cannot be combined with --scale_weight_norms (it rescales the shared branch"
                       " on boost steps too)",
                       "routed_expert_ratio 는 --scale_weight_norms 와 함께 쓸 수 없습니다(부스트 스텝에도 공통"
                       " 브랜치를 바꿉니다)")
        sigma = _network_arg(args, "weight_noise_sigma")
        try:
            noisy = sigma is not None and float(sigma) > 0
        except ValueError:
            noisy = True
        if noisy:
            raise _err(f"routed_expert_ratio cannot be combined with weight_noise_sigma={sigma} (the noise reaches the"
                       " shared branch and dora_scale on boost steps too)",
                       f"routed_expert_ratio 는 weight_noise_sigma={sigma} 와 함께 쓸 수 없습니다(부스트 스텝에도"
                       " 공통 브랜치와 dora_scale 에 노이즈가 들어갑니다)")
    for n, (ds, src) in enumerate(_sources(dataset_group)):
        if getattr(src, "has_resolution_jitter", False):
            raise _err(f"dataset {n}: resolution jitter resamples the batch list every epoch; switch it off",
                       f"데이터셋 {n}: 해상도 지터는 매 에폭 배치 목록을 다시 뽑으므로 쓸 수 없습니다")
        bs = int(getattr(src, "batch_size", 1) or 1)
        indices = getattr(src, "all_buckets_indices", None) or getattr(src, "buckets_indices", None)
        if indices is None or getattr(src, "batch_buckets", None) is None:
            raise _err(f"dataset {n} has no bucket batch list", f"데이터셋 {n} 에 버킷 배치 목록이 없습니다")
        sizes = sorted({int(bi.bucket_batch_size) for bi in indices} | {bs})
        if sizes != [1]:
            raise _err(f"dataset {n}: every batch size must be 1 (dataset / subset batch_size), got {sizes}",
                       f"데이터셋 {n}: 모든 배치 크기가 1 이어야 합니다(dataset / subset batch_size, 현재 {sizes})")


GROUP_COUNTERS = ("k", "weight_sum", "lr_max")  # group-level state the step hooks do not freeze (Schedule-Free family)


def check_optimizer(optimizer: Any, cfg: Any) -> None:
    """routed_expert_ratio: the boost step freezes `group['step']` of the shared groups through the Optimizer.step hooks
    (lycoris_algo_fixes). Refuse optimizers stepped by step_func (no hooks run) or with other group counters."""
    if getattr(cfg, "expert_ratio", None) is None:
        return
    raw = getattr(optimizer, "optimizer", optimizer)
    name = type(raw).__name__
    if callable(getattr(raw, "step_func", None)):
        raise _err(f"routed_expert_ratio cannot be used with {name}: it is stepped by step_func, so the shared groups'"
                   " counters would advance on boost steps; use an optimizer stepped by step() (e.g. CAME, AdamW)",
                   f"routed_expert_ratio 는 {name} 와 함께 쓸 수 없습니다(step_func 로 진행해서 부스트 스텝에도 공통"
                   " 그룹 카운터가 올라갑니다). step() 으로 진행하는 옵티마이저(CAME, AdamW 등)를 쓰세요")
    counters = sorted({k for g in getattr(raw, "param_groups", ()) for k in GROUP_COUNTERS if k in g})
    if counters:
        raise _err(f"routed_expert_ratio cannot be used with {name}: its parameter groups keep counters {counters}"
                   " that would advance on boost steps for the shared groups (only 'step' is frozen)",
                   f"routed_expert_ratio 는 {name} 와 함께 쓸 수 없습니다(그룹 카운터 {counters} 가 부스트 스텝에도"
                   " 공통 그룹에서 올라갑니다. 'step' 만 고정합니다)")


def resume_start(resumed_step: int, num_batches: int, grad_accum: int, skip_until_initial_step: bool) -> Tuple[int, int]:
    """train_network: (epoch_to_start, DataLoader batches to skip in that epoch) for a run starting at optimizer step
    `resumed_step` - the sd-scripts formulas. Without skipping the epoch restarts from its first batch (0 skipped);
    routed_group_steps always skips, to (resumed_step % steps_per_epoch) x G batches: the resumed window."""
    resumed_step = int(resumed_step)
    if resumed_step <= 0:
        return 0, 0
    steps = math.ceil(int(num_batches) / int(grad_accum))
    epoch_to_start = resumed_step // steps
    if skip_until_initial_step:
        return epoch_to_start, (resumed_step % steps) * int(grad_accum)
    return epoch_to_start, 0


def compile_variants(counts: Mapping[int, RouteCount], cfg: Any) -> int:
    """Block compile: the route variants of each Block graph per band - one per route, plus one per boosted expert
    while the shared branch trains (routed_parent / routed_shared_from: the frozen shared branch gives a boost step the
    base step's graph)."""
    frozen = bool(getattr(cfg, "parent_path", "") or getattr(cfg, "shared_from_path", "")) or \
        int(getattr(cfg, "frozen_experts", 0) or 0) > 0
    return len(counts) + (0 if frozen else sum(1 for c in counts.values() if c.boost))


def route_label(cfg: Any, route: int) -> str:
    return "shared_only" if route < 0 else str(cfg.triggers[route])


def summary_lines(counts: Mapping[int, RouteCount], cfg: Any, group: int) -> List[str]:
    G = int(group)
    ratio = getattr(cfg, "expert_ratio", None)
    total = steps_per_epoch(counts)
    base = sum(c.base for c in counts.values())
    boost = sum(c.boost for c in counts.values())
    lines = [
        f"routed_group_steps: one optimizer step = {G} micro-batches of one route"
        f" / 한 옵티마이저 스텝 = 같은 라우트의 마이크로배치 {G}개",
    ]
    if ratio is not None:
        lines.append(
            f"routed_expert_ratio: {','.join(f'{w:g}' for w in ratio)} for experts"
            f" {[route_label(cfg, e) for e in cfg.trainable_experts]}; boost windows train the expert only (shared"
            f" branch and dora_scale get no gradient) / 부스트 묶음은 전문가만 학습(공통·dora_scale 기울기 없음)"
        )
        lines.append(
            "  on a boost step the LR scheduler advances like on any step and max_grad_norm clips the expert gradient"
            " alone / 부스트 스텝도 LR 스케줄러는 한 스텝 진행하고, max_grad_norm 은 전문가 기울기만으로 자릅니다"
        )
    if getattr(cfg, "shared_from_path", ""):
        lines.append(
            "  routed_shared_from: the shared branch and dora_scale are frozen, so every window (base or boost) trains"
            " the expert only; one compiled graph per route / 공통 가지와 dora_scale 이 얼려 있어 모든 묶음(기본·부스트)이"
            " 전문가만 학습, 라우트당 컴파일 그래프 하나"
        )
    if getattr(cfg, "expert_cap_rows", None) is not None:
        eff = effective_expert_cap(cfg, G) or ()
        lines.append(
            f"routed_expert_cap_rows: {','.join(str(int(c)) for c in cfg.expert_cap_rows)} rows (0 = no cap ->"
            f" {','.join(str(int(w)) for w in eff)} windows at G={G}); a capped expert trains on a rotating subset"
            " of its rows each epoch / 장수 기준 상한: 에폭마다 행을 돌아가며 일부만 씁니다"
        )
    elif getattr(cfg, "expert_cap", None) is not None:
        lines.append(
            f"routed_expert_cap: {','.join(str(int(c)) for c in cfg.expert_cap)} (0 = no cap); a capped expert trains on"
            " a rotating subset of its rows each epoch / 상한 걸린 전문가는 에폭마다 행을 돌아가며 일부만 씁니다"
        )
    for r, c in counts.items():
        name = route_label(cfg, r)
        labels = tuple(getattr(cfg, "labels", ()) or ())
        if 0 <= r < len(labels) and labels[r] and labels[r] != name:
            name = f"{name} ({labels[r]})"
        if c.capped_from:
            per = c.rows / (c.base * G)
            lines.append(
                f"  route {r:>2} {name}: {c.rows} rows -> base {c.base} windows (capped from {c.capped_from}: a rotating"
                f" {c.base * G}-row subset, every row once per {per:.2f} epochs) + boost {c.boost} = {c.windows} steps,"
                f" {c.windows * G} rows per epoch / {c.rows}장 -> 기본 {c.base}묶음(상한, 원래 {c.capped_from}묶음:"
                f" 에폭마다 돌아가며 {c.base * G}장, {per:.2f}에폭에 한 바퀴) + 부스트 {c.boost} = {c.windows}스텝,"
                f" 에폭당 {c.windows * G}장"
            )
            continue
        lines.append(
            f"  route {r:>2} {name}: {c.rows} rows -> base {c.base} windows (+{c.top_up} top-up rows)"
            f" + boost {c.boost} = {c.windows} steps, {c.windows * G} rows per epoch"
            f" / {c.rows}장 -> 기본 {c.base}묶음(채움 {c.top_up}장) + 부스트 {c.boost} = {c.windows}스텝,"
            f" 에폭당 {c.windows * G}장"
        )
    lines.append(
        f"  steps per epoch: {total} (base {base} + boost {boost}); micro-batches per epoch: {total * G}"
        f" / 에폭당 스텝: {total} (기본 {base} + 부스트 {boost}), 에폭당 마이크로배치: {total * G}"
    )
    return lines


def metadata(counts: Mapping[int, RouteCount], cfg: Any, group: int, seed: Optional[int] = None) -> Dict[str, str]:
    ratio = getattr(cfg, "expert_ratio", None)
    windows = {
        route_label(cfg, r): {"route": r, "rows": c.rows, "base": c.base, "top_up": c.top_up, "boost": c.boost,
                              "steps": c.windows, **({"capped_from": c.capped_from} if c.capped_from else {})}
        for r, c in counts.items()
    }
    info: Dict[str, Any] = {"group": int(group), "steps_per_epoch": steps_per_epoch(counts)}
    if getattr(cfg, "expert_cap_rows", None) is not None:
        info["expert_cap_rows"] = [int(c) for c in cfg.expert_cap_rows]
    eff_cap = effective_expert_cap(cfg, group)
    if eff_cap is not None:
        info["expert_cap"] = [int(c) for c in eff_cap]
    if seed is not None:
        info["seed"] = int(seed)  # the window order is planned from it
    info["routes"] = windows
    return {
        "ss_routed_group_steps": "true",
        "ss_routed_expert_ratio": "" if ratio is None else ",".join(f"{w:g}" for w in ratio),
        "ss_routed_group_windows": json.dumps(info, ensure_ascii=False, separators=(",", ":")),
    }


class RoutedWindowSampler(torch.utils.data.Sampler):
    """DataLoader sampler (batch_size=1, shuffle=False) yielding (index, route, expert_only, image key) for one epoch.

    __iter__ reads the trainer's shared current_epoch Value and plans the epoch from the routes under that epoch's
    bucket layout, read from a private copy of the batch lists (_ShadowLayout) advanced with the datasets' own shuffle.
    The datasets themselves shuffle at their first fetch of the epoch (train_util.BaseDataset.sync_epoch, attached to
    the same Value, here and in the workers), and DatasetGroup.__getitem__ checks every fetched row against the plan.
    No set_epoch: accelerate leaves the sampler alone."""

    def __init__(self, dataset_group: Any, cfg: Any, group: int, seed: int, epoch_value: Any):
        self.dataset_group = dataset_group
        self.cfg = cfg
        self.group = int(group)
        self.seed = int(seed or 0)
        self.epoch_value = epoch_value
        self.ratio = getattr(cfg, "expert_ratio", None)
        self.cap = effective_expert_cap(cfg, self.group)
        self.trainable = tuple(cfg.trainable_experts)
        if epoch_value is not None and hasattr(dataset_group, "attach_epoch_value"):
            dataset_group.attach_epoch_value(epoch_value)  # the trainer attaches the same Value; the fetch syncs to it
        self._shadow = _ShadowLayout(dataset_group)
        routes = index_routes(self._shadow)
        self.counts = window_counts({r: len(v) for r, v in rows_by_route(routes).items()}, self.group, self.ratio,
                                    self.trainable, self.cap)
        self._len = steps_per_epoch(self.counts) * self.group
        self.last_epoch: Optional[int] = None
        self.last_windows: List[Window] = []
        self.last_keys: List[str] = []

    def __len__(self) -> int:
        return self._len

    def plan(self, epoch: int) -> List[Window]:
        self._shadow.set_current_epoch(int(epoch))
        rows = _layout_rows(self._shadow)
        layout = [(k, r) for _, k, r in rows]
        windows = plan_epoch(rows_by_route([r for _, r in layout]), self.group, self.seed, int(epoch), self.ratio,
                             self.trainable, self.cap, [(n, k) for n, k, _ in rows] if self.cap is not None else None)
        if len(windows) * self.group != self._len:
            raise RuntimeError(
                f"routed_group_steps: epoch {epoch} has {len(windows)} windows, {self._len // self.group} were counted"
                f" at start-up (the routes per epoch changed) / 에폭 {epoch} 의 묶음 수가 시작 때와 다릅니다"
            )
        self.last_epoch, self.last_windows, self.last_keys = int(epoch), windows, [k for k, _ in layout]
        return windows

    def __iter__(self) -> Iterator[Tuple[int, int, bool, str]]:
        epoch = int(self.epoch_value.value) if self.epoch_value is not None else 0
        windows = self.plan(epoch)
        keys = self.last_keys
        return iter([(i, r, x, keys[i]) for i, r, x in flatten(windows)])


def fetch_example(dataset_group: Any, getitem, idx: Tuple) -> dict:
    """train_util.DatasetGroup.__getitem__ for a sampler tuple (index, route, expert_only[, image key]): the example of
    `index`, checked against the planned route and row, with example["routed_expert_only"] set."""
    index, route, expert_only = idx[0], idx[1], idx[2]
    planned_key = idx[3] if len(idx) > 3 else None
    example = getitem(int(index))
    ids = example.get("route_expert_ids") if isinstance(example, dict) else None
    got = [SHARED_ROUTE] if ids is None else [int(v) for v in torch.as_tensor(ids).reshape(-1).tolist()]
    if got != [int(route)]:
        raise RuntimeError(
            f"routed_group_steps: index {index} has route {got}, the plan expected [{int(route)}] (the dataset's bucket"
            f" layout differs from the sampler's) / 인덱스 {index} 의 라우트({got})가 계획({int(route)})과 다릅니다"
        )
    if planned_key is not None:
        key = index_key(dataset_group, int(index))  # the layout the fetch just read (synced to the epoch)
        if key != planned_key:
            raise RuntimeError(
                f"routed_group_steps: index {index} read {key!r}, the plan expected {planned_key!r} (the dataset's bucket"
                f" layout differs from the sampler's) / 인덱스 {index} 가 읽은 그림({key!r})이 계획({planned_key!r})과"
                " 다릅니다"
            )
    example["routed_expert_only"] = bool(expert_only)
    return example
