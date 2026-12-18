"""--anima_ckpt_skip_keep_free_gib: the skip count of every micro-step from the VRAM that is left (CPU only).

library/ckpt_skip_auto.SkipController is driven here by a small model of the card: the allocated bytes of a micro-step rise
by max(flat, base + per_block * k) above their level at its start, the reserved pool grows to the peak plus a fragmentation
overhead and never shrinks by itself, and the card's free memory is what the pool and the other programs leave.
The tiers are the rises measured on Anima 2.9B LoKr+DoRA (RTX 5090, 2026-12-18). The trainer part runs with torch.cuda's
counters replaced: no GPU is touched.
"""
import logging
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from library import anima_models, ckpt_skip_auto, cuda_memory
from tests import test_anima_block_compile as T

GIB = ckpt_skip_auto.GIB
TOTAL = 31.84
TIER_1024 = dict(tokens=4029, flat=2.56, base=2.126, per_block=0.5425)
TIER_1536 = dict(tokens=9163, flat=5.3, base=4.45, per_block=1.073)
TIER_2048 = dict(tokens=15500, flat=8.79, base=6.9, per_block=1.87)


def gib(value):
    return int(value * GIB)


class Card:
    """One process on a card: static level, reserved pool, the other programs' memory (GiB)."""

    def __init__(self, controller, other=2.15, static=13.83, overhead=0.45):
        self.controller, self.other, self.static, self.overhead = controller, other, static, overhead
        self.reserved = static + 0.3
        self.flushes = 0
        self.min_free = TOTAL

    @property
    def free(self):
        return TOTAL - self.other - self.reserved

    def micro_step(self, tokens, cap, flat, base, per_block, extra=0.0):
        if self.controller.should_flush(gib(self.free)):
            self.reserved = self.static + 0.05
            self.controller.flushed()
            self.flushes += 1
        before = self.reserved
        k = self.controller.choose(tokens, cap, gib(before), gib(self.free), gib(self.static))
        peak = self.static + max(flat, base + per_block * k) + extra
        self.reserved = max(self.reserved, peak + self.overhead)
        self.controller.observe(tokens, k, gib(peak), gib(self.static), gib(before), gib(self.reserved))
        self.min_free = min(self.min_free, self.free)
        return k


def run(card, tier, cap, steps):
    return [card.micro_step(cap=cap, **tier) for _ in range(steps)]


def largest_that_keeps(card, tier, keep, cap):
    """The largest count whose pool leaves `keep` free (overhead at least the controller's minimum)."""
    overhead = max(card.overhead, 0.5)
    room = TOTAL - card.other - keep - overhead - card.static
    k = cap
    while k > 0 and max(tier["flat"], tier["base"] + tier["per_block"] * k) > room:
        k -= 1
    return k


def test_walks_up_one_block_at_a_time_then_by_the_line_and_settles_at_the_largest_count_that_keeps_the_margin():
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)))
    counts = run(card, TIER_1024, 40, 14)
    assert counts[:7] == [0, 1, 2, 3, 6, 12, 21]  # one at a time until two steps cost the same, then at most double
    assert counts[6:] == [21] * 8 and largest_that_keeps(card, TIER_1024, 1.5, 40) == 21
    assert card.min_free >= 1.5 and card.flushes == 0  # the margin held all the way up
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)))
    assert run(card, TIER_1536, 20, 10)[-1] == largest_that_keeps(card, TIER_1536, 1.5, 20) == 8
    assert card.min_free >= 1.5


def test_the_table_is_the_upper_bound_and_zero_stays_zero():
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)))
    assert run(card, TIER_1024, 4, 8)[-3:] == [4, 4, 4]  # plenty of room: the table's count, not more
    assert run(card, TIER_2048, 0, 3) == [0, 0, 0]
    controller = ckpt_skip_auto.SkipController(GIB)
    assert controller.choose(4096, 40, 20 * GIB, 10 * GIB, 13 * GIB) == 0  # first visit of a token count: the floor


def test_tiers_share_the_card_and_less_free_memory_means_fewer_blocks():
    counts = {}
    for desktop in (1.65, 2.7, 6.0):
        card = Card(ckpt_skip_auto.SkipController(gib(1.5)), other=desktop + 0.5)
        last = {}
        for _ in range(20):
            for tier, cap in ((TIER_1024, 40), (TIER_1536, 20), (TIER_2048, 0)):
                last[tier["tokens"]] = card.micro_step(cap=cap, **tier)
        counts[desktop] = last
        assert card.min_free >= 1.5 and card.flushes == 0, desktop
        assert last[4029] == largest_that_keeps(card, TIER_1024, 1.5, 40), desktop
        assert last[9163] == largest_that_keeps(card, TIER_1536, 1.5, 20), desktop
    assert counts[1.65][4029] > counts[2.7][4029] > counts[6.0][4029] > 0
    assert counts[1.65][9163] > counts[2.7][9163] > counts[6.0][9163] > 0
    wide = Card(ckpt_skip_auto.SkipController(gib(4)), other=2.15)
    assert run(wide, TIER_1024, 40, 14)[-1] < counts[1.65][4029] and wide.min_free >= 4  # a wider margin too


def test_another_program_taking_memory_releases_the_cache_once_and_the_counts_follow_both_ways():
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)))
    before = run(card, TIER_1024, 40, 12)[-1]
    card.other += 3.0  # another program takes 3 GiB: the pool does not shrink by itself
    after = run(card, TIER_1024, 40, 8)
    assert card.flushes == 1 and card.free >= 1.5  # released once, rebuilt at a count that keeps the margin
    assert after[-1] == largest_that_keeps(card, TIER_1024, 1.5, 40) < before
    assert after[1:] == [after[-1]] * 7  # at once: the counts measured before tell what fits
    card.other -= 3.0  # and it gives the memory back: the counts return without a release
    assert run(card, TIER_1024, 40, 6)[-1] == before and card.flushes == 1 and card.free >= 1.5


def test_a_small_dent_of_the_margin_is_left_alone():
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)))
    before = run(card, TIER_1024, 40, 12)[-1]
    card.other += 0.6  # the desktop grows a little: three quarters of the margin are still there (1.29 of 1.5 GiB)
    assert run(card, TIER_1024, 40, 4) == [before] * 4 and card.flushes == 0  # lower counts would not give memory back
    card.other += 0.3  # below three quarters: released, and rebuilt with the whole margin
    assert run(card, TIER_1024, 40, 4) == [before - 2] * 4 and card.flushes == 1 and card.free >= 1.5


def test_a_release_that_cannot_help_backs_off():
    """The largest bucket fills the card with every Block checkpointed: nothing to lower, the release is not repeated
    every few micro-steps for the whole run."""
    controller = ckpt_skip_auto.SkipController(gib(1.5), flush_every=16)
    card = Card(controller, other=TOTAL - 13.83 - 8.79 - 0.45 - 0.02)
    for _ in range(400):
        card.micro_step(cap=0, **TIER_2048)
        for _ in range(3):
            card.micro_step(cap=40, **TIER_1024)
    assert 2 <= card.flushes <= 8 and controller.flush_wait >= 256  # 1600 micro-steps; every 16 would be 100
    # a release that helped starts the wait over
    controller = ckpt_skip_auto.SkipController(gib(1.5), flush_every=16)
    controller.micro_steps = 10
    controller.flushed()
    controller.micro_steps = 20
    controller.flushed()
    assert controller.flush_wait == 32 and not controller.should_flush(0)
    controller.micro_steps = 20 + 4 * 32
    assert controller.should_flush(0)
    controller.flushed()
    assert controller.flush_wait == 16


def test_the_level_the_micro_step_starts_at_may_move():
    """Optimizer state appears at the first optimizer step: the same micro-step peaks higher afterwards. The need is
    kept as the rise above the start level, so the counts follow the new level instead of an old absolute peak."""
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)), static=13.15)
    early = run(card, TIER_1536, 20, 10)[-1]
    card.static += 1.2
    late = run(card, TIER_1536, 20, 6)
    assert late == [early - 1] * 6 == [largest_that_keeps(card, TIER_1536, 1.5, 20)] * 6 and card.min_free >= 1.5


# ------------------------------------------------------------------------------------- what the review found (2026-12-19)


def controller_with(rises, spread_from=None, keep=1.5):
    """A controller that measured {tokens: {count: [rises in GiB]}} from a start level of 13 GiB."""
    controller = ckpt_skip_auto.SkipController(gib(keep))
    for tokens, pairs in {**(spread_from or {}), **rises}.items():
        for k, values in pairs.items():
            for value in values:
                controller.observe(tokens, k, gib(13 + value), gib(13), gib(30), gib(30))
    return controller


def choose(controller, tokens, cap, allowed_rise):
    """choose() with exactly this many GiB allowed above the start level."""
    reserved, allocated = gib(20), gib(13)
    free = gib(13 + allowed_rise) + controller.keep_free + controller.overhead() - reserved
    assert controller.allowed_peak(reserved, free) - allocated == pytest.approx(gib(allowed_rise), abs=2)
    return controller.choose(tokens, cap, reserved, free, allocated)


SPREAD = {15500: {0: [8.8, 8.1]}}  # another token count showed 0.7 GiB between two micro-steps of one pair


def test_a_pair_measured_once_next_to_a_confirmed_one_is_not_read_as_flat():
    """The spread is added to what a count measured once needs, not to the step between it and its neighbour: a
    confirmed 20 above a once-measured 19 used to give a negative step, 'no growth yet', and double the count to 40."""
    walk = {0: [2.56], 1: [2.67], 3: [3.75], 6: [5.37], 12: [8.61]}
    rises = {4029: {**walk, 19: [12.39], 20: [12.93] * 3}}
    assert choose(controller_with(rises, SPREAD), 4029, 40, 13.03) == 20  # 21 would need 13.47
    assert choose(controller_with(rises, SPREAD), 4029, 40, 14.30) == 22  # by the line of the last steps, 0.54 a Block
    assert choose(controller_with(rises, SPREAD), 4029, 40, 12.83) == 19  # 20 does not fit (its own pairs show no spread)
    # every pair measured once: the spread seen at another token count is added to each need, not to a step
    rises = {4029: {**walk, 19: [12.39], 20: [12.93]}}
    assert choose(controller_with(rises, SPREAD), 4029, 40, 13.03) == 17  # between 12 (9.31) and 19 (13.09), by the chord
    assert choose(controller_with(rises, SPREAD), 4029, 40, 13.70) == 20  # 20 fits with the spread, 21 would not
    assert choose(controller_with(rises, SPREAD), 4029, 40, 15.00) == 22  # 14.01 by the line + 0.7 for a count not measured
    rises = {4029: {**walk, 20: [14.34 - 0.7], 21: [14.20] * 3}}  # the same with the low count measured higher
    assert choose(controller_with(rises, SPREAD), 4029, 28, 14.3) == 21


def test_a_count_measured_as_not_fitting_is_not_chosen():
    rises = {4029: {22: [15.45] * 3, 23: [16.01] * 3, 26: [18.26]}}
    assert choose(controller_with(rises), 4029, 40, 15.71) == 22  # 23 needs 16.01
    assert choose(controller_with(rises), 4029, 40, 16.20) == 23  # and between 23 and 26 the chord picks the next to try
    assert choose(controller_with(rises), 4029, 40, 17.60) == 25  # 17.51 on the chord
    assert choose(controller_with(rises), 4029, 24, 17.60) == 24  # 26 is above the table's count: not looked at
    assert choose(controller_with(rises), 4029, 40, 15.00) == 0  # nothing measured fits: the floor
    # after another program took memory, with the settled count next to one measured once
    rises = {4029: {0: [2.56], 1: [2.67], 3: [3.75], 6: [5.37], 12: [8.61], 20: [12.93] * 3, 21: [13.47]}}
    k = choose(controller_with(rises, SPREAD), 4029, 40, 9.5)  # 5 GiB less than 20 Blocks need
    assert 12 <= k <= 13  # the chord between 12 and 20 (13 fits: 9.15), not 18


def test_the_first_steps_do_not_jump_on_a_step_measured_across_the_flat_part():
    """Count 0 lies on the flat part and count 1 barely off it: the step between them says nothing about a Block's
    cost. 0, 1, 3 overshot by two Blocks of 1.87 GiB here."""
    for other in (6.31, 6.9, 7.5, 5.0):
        card = Card(ckpt_skip_auto.SkipController(gib(1.5)), other=other, static=13.2)
        last = {}
        for _ in range(12):  # a smaller token count shows what a Block costs per token
            last[4029] = card.micro_step(cap=40, **TIER_1024)
        for _ in range(8):
            last[15500] = card.micro_step(cap=8, **TIER_2048)
        assert card.min_free >= 1.5 and card.flushes == 0, other
        assert last[15500] >= largest_that_keeps(card, TIER_2048, 1.5, 8) - 1, other
    # without another token count to learn from, a blind step costs one Block at most
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)), other=6.31, static=13.2)
    counts = run(card, TIER_2048, 8, 10)
    assert counts == [0, 1] + [2] * 8 and card.flushes == 0  # 2 went 0.26 GiB into the margin: left, not built on
    assert card.min_free == pytest.approx(1.24) and card.min_free >= 1.5 - TIER_2048["per_block"]


def test_a_pool_that_grew_too_far_does_not_raise_what_is_allowed():
    controller = ckpt_skip_auto.SkipController(gib(1.5))
    assert controller.allowed_peak(gib(28), gib(2)) == controller.allowed_peak(gib(30), 0) == gib(28)
    assert controller.allowed_peak(gib(31), gib(-1)) == gib(28)  # over the card: still what the other programs leave
    # a small dent: the counts measured may use the pool as it is, a count not measured yet may not
    controller.max_peak = 28 * GIB - GIB // 8
    reserved = 28 * GIB + GIB // 4
    assert controller.allowed_peak(reserved, GIB + GIB // 4) == 27 * GIB + GIB // 2
    assert controller.held_peak(reserved, GIB + GIB // 4) == controller.max_peak
    assert controller.held_peak(reserved, GIB) == controller.allowed_peak(reserved, GIB) == 27 * GIB + GIB // 4  # a release is due
    assert controller.held_peak(reserved, 2 * GIB) == controller.allowed_peak(reserved, 2 * GIB) == 28 * GIB + GIB // 4
    assert controller.should_flush(gib(1.1)) and not controller.should_flush(gib(1.2))  # three quarters of the margin


def test_the_allocators_overhead_survives_a_release_and_follows_the_pool():
    controller = ckpt_skip_auto.SkipController(gib(1.5))
    assert controller.overhead() == GIB // 2  # before the pool has shown one
    controller.observe(4029, 0, gib(20), gib(13), gib(14), gib(21.8))  # the pool grew to 1.8 GiB beyond the peak
    assert controller.overhead() == gib(1.8)
    controller.observe(4029, 1, gib(19), gib(13), gib(21.8), gib(21.8))  # no growth: nothing new
    assert controller.overhead() == gib(1.8)
    controller.flushed()
    assert controller.overhead() == gib(1.8) and controller.max_peak == 0  # the first choice after it still expects it
    controller.observe(4029, 1, gib(19), gib(13), gib(13), gib(40))
    assert controller.overhead() == 2 * GIB  # capped
    for peak in (20, 21, 22):  # later growths with less overhead take over
        controller.observe(4029, 1, gib(peak), gib(13), gib(peak), gib(peak + 0.2))
    assert controller.overhead() == GIB // 2
    # a pool that stretched for a smaller peak (fragmentation): beyond the highest peak, not this one's
    controller.observe(15500, 0, gib(18), gib(13), gib(22.2), gib(22.9))
    assert controller.overhead() == gib(0.9)
    # the cache released elsewhere (epoch end, sampling): the pool starts over, the overhead is kept
    controller.choose(4029, 0, gib(14), gib(10), gib(13))
    assert controller.max_peak == 0 and controller.overhead() == gib(0.9)


def test_a_one_time_allocation_inside_a_micro_step_ages_out():
    """The first micro-step of a run builds the merged-weight cache of --anima_ckpt_nograd_merged (4.69 GiB on Anima
    2.9B), which stays: its rise is not what the next micro-step of that pair needs, nor a spread to expect elsewhere."""
    controller = ckpt_skip_auto.SkipController(gib(1.5))
    card = Card(controller, other=5.0, static=8.46)
    assert card.micro_step(cap=8, extra=4.69, **TIER_2048) == 0  # 13.48 GiB above the start: 8.79 will do from now on
    card.static += 4.69
    assert run(card, TIER_2048, 8, 2) == [0, 0] and controller.spread(15500) == pytest.approx(gib(4.69), rel=1e-3)
    assert run(card, TIER_2048, 8, 1) == [0]  # the third measurement after it: it left the window
    counts = run(card, TIER_2048, 8, 8)
    assert controller.spread(15500) < GIB // 100 and counts[:2] == [1, 2]
    assert counts[-1] == largest_that_keeps(card, TIER_2048, 1.5, 8) == 2 and card.free >= 1.5
    # the same when the first micro-step is of a bucket that skips nothing
    controller = ckpt_skip_auto.SkipController(gib(1.5))
    card = Card(controller, static=8.46)
    card.micro_step(cap=0, extra=4.69, **TIER_2048)
    card.static += 4.69
    last = {}
    for _ in range(12):
        card.micro_step(cap=0, **TIER_2048)
        last[4029] = card.micro_step(cap=40, **TIER_1024)
    assert last[4029] == largest_that_keeps(card, TIER_1024, 1.5, 40) and card.min_free >= 1.5


def test_the_spread_is_this_token_counts_own_once_it_has_one():
    controller = controller_with({4029: {4: [5.0, 5.02]}}, SPREAD)
    assert controller.spread(4029) == pytest.approx(gib(0.02), rel=1e-3)
    assert controller.spread(15500) == controller.spread(9163) == pytest.approx(gib(0.7), rel=1e-3)  # 9163: none yet
    assert ckpt_skip_auto.SkipController(GIB).spread(4029) == 0


def test_a_flat_start_does_not_divide_by_zero_and_the_cap_is_reached_when_everything_fits():
    card = Card(ckpt_skip_auto.SkipController(gib(1.5)), other=2.0)
    tiny = dict(tokens=1024, flat=1.0, base=0.2, per_block=0.05)  # the flat part reaches 16 Blocks
    counts = run(card, tiny, 40, 30)
    assert counts[:18] == list(range(18)) and counts[-1] == 40 and card.min_free >= 1.5
    flat = dict(tokens=64, flat=0.5, base=0.0, per_block=0.0)  # nothing grows at all
    assert run(card, flat, 6, 9) == [0, 1, 2, 3, 4, 5, 6, 6, 6]


def test_reset_peaks_keeps_the_run_and_window_peaks(monkeypatch):
    peaks = {"allocated": 7 * GIB, "reserved": 9 * GIB}
    monkeypatch.setattr(cuda_memory, "_cuda", lambda device: SimpleNamespace(index=0))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: peaks["allocated"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: peaks["reserved"])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d=None: peaks.update(allocated=GIB, reserved=2 * GIB))
    monkeypatch.setattr(cuda_memory, "_RUN_PEAK", {})
    monkeypatch.setattr(cuda_memory, "_WINDOW_PEAK", {})
    cuda_memory.reset_peaks("cuda")
    assert peaks == {"allocated": GIB, "reserved": 2 * GIB}
    assert cuda_memory.run_peaks("cuda") == (7 * GIB, 9 * GIB)  # the whole run's, across the reset
    assert cuda_memory._WINDOW_PEAK[0] == (7 * GIB, 9 * GIB)  # what the next MemLog row reports as its window's peak
    peaks.update(allocated=3 * GIB, reserved=4 * GIB)
    cuda_memory.reset_peaks("cuda")
    assert cuda_memory._WINDOW_PEAK[0] == (7 * GIB, 9 * GIB) and cuda_memory.run_peaks("cuda") == (7 * GIB, 9 * GIB)
    monkeypatch.setattr(cuda_memory, "_cuda", lambda device: None)
    cuda_memory.reset_peaks("cpu")  # not a CUDA device: nothing to do


def skip_args(**overrides):
    values = dict(gradient_checkpointing=True, gradient_checkpointing_skip_blocks=0, blocks_to_swap=0,
                  anima_no_checkpoint_max_tokens=0, anima_half_checkpoint_max_tokens=0,
                  anima_ckpt_skip_blocks_by_tokens="1024:all,4096:all,9216:2", anima_ckpt_skip_budget_by_tokens=None,
                  anima_ckpt_skip_keep_free_gib=1.5, anima_block_compile=False, cpu_offload_checkpointing=False,
                  split_attn=False, ileco=False)
    values.update(overrides)
    return Namespace(**values)


def test_validation_and_parser(caplog):
    import anima_train_network as atn

    atn.validate_checkpoint_skip_args(skip_args())
    atn.validate_checkpoint_skip_args(skip_args(anima_ckpt_skip_blocks_by_tokens=None, anima_no_checkpoint_max_tokens=1024))
    for overrides, match in ((dict(anima_ckpt_skip_keep_free_gib=0.0), "positive"),
                             (dict(anima_ckpt_skip_keep_free_gib=-1.0), "positive"),
                             (dict(anima_ckpt_skip_keep_free_gib=float("nan")), "positive"),
                             (dict(anima_ckpt_skip_blocks_by_tokens=None), "upper bound"),
                             (dict(anima_ckpt_skip_blocks_by_tokens=None, gradient_checkpointing_skip_blocks=4), "upper bound"),
                             (dict(blocks_to_swap=2), "blocks_to_swap")):
        with pytest.raises(ValueError, match=match):
            atn.validate_checkpoint_skip_args(skip_args(**overrides))
    caplog.set_level(logging.WARNING)
    off = skip_args(gradient_checkpointing=False)  # without checkpointing: dropped, not refused
    atn.validate_checkpoint_skip_args(off)
    assert off.anima_ckpt_skip_keep_free_gib is None and "anima_ckpt_skip_keep_free_gib ignored" in caplog.text

    parser = atn.setup_parser()
    assert parser.parse_args([]).anima_ckpt_skip_keep_free_gib is None
    assert parser.parse_args(["--anima_ckpt_skip_keep_free_gib", "1.5"]).anima_ckpt_skip_keep_free_gib == 1.5


def test_apply_takes_a_count_at_or_below_the_tables():
    import anima_train_network as atn

    model = anima_models.Anima(**{**T.TOY, "num_blocks": 4})
    args = skip_args()
    assert atn.apply_checkpointing_for_tokens(model, args, 4096, False, False) == 4 and model._ckpt_skip_blocks == 4
    assert atn.apply_checkpointing_for_tokens(model, args, 4096, False, False, skip=1) == 1 and model._ckpt_skip_blocks == 1
    assert [block.gradient_checkpointing for block in model.blocks] == [True, True, True, False]
    assert atn.apply_checkpointing_for_tokens(model, args, 9216, False, False, skip=3) == 2  # never above the table
    assert atn.apply_checkpointing_for_tokens(model, args, 9216, False, False, skip=-1) == 0
    assert atn.apply_checkpointing_for_tokens(model, args, 16384, False, False, skip=2) == 0  # above the table: none


class FakeCuda:
    """torch.cuda's allocator counters for one process on a 32 GB card (bytes)."""

    def __init__(self, monkeypatch, other=2.15):
        self.other, self.static, self.reserved, self.peak, self.emptied, self.resets = other, 13.2, 13.5, 0.0, 0, 0
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: int(self.reserved * GIB))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: int(self.static * GIB))
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: int(self.peak * GIB))
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: int(self.reserved * GIB))
        monkeypatch.setattr(torch.cuda, "mem_get_info",
                            lambda d=None: (int((TOTAL - self.other - self.reserved) * GIB), int(TOTAL * GIB)))
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d=None: self._reset())
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: self._empty())
        monkeypatch.setattr(cuda_memory, "_cuda", lambda device: SimpleNamespace(index=0))
        monkeypatch.setattr(cuda_memory, "_RUN_PEAK", {})
        monkeypatch.setattr(cuda_memory, "_WINDOW_PEAK", {})
        monkeypatch.setattr(cuda_memory, "_CAP", {})

    def _reset(self):
        self.resets += 1
        self.peak = self.static

    def _empty(self):
        self.emptied += 1
        self.reserved = self.static + 0.25

    def backward(self, k, flat=0.6, base=0.3, per_block=0.9):
        self.peak = self.static + max(flat, base + per_block * k)
        self.reserved = max(self.reserved, self.peak + 0.45)


def make_trainer(monkeypatch):
    import anima_train_network as atn

    trainer = atn.AnimaNetworkTrainer()
    trainer.is_swapping_blocks = trainer._use_unsloth_offload_checkpointing = False
    result = object()  # stop after the checkpoint switch: no diffusion forward
    monkeypatch.setattr(trainer, "get_ileco_noise_pred_and_target", lambda *a, **kw: result)
    model = anima_models.Anima(**{**T.TOY, "num_blocks": 24})
    accelerator = Namespace(unwrap_model=lambda model: model, device=torch.device("cuda", 0))

    def forward(args, grid=128, is_train=True, in_loop=True):
        if is_train and in_loop:  # train_network.py: on_micro_step_start -> process_batch -> backward -> on_micro_step_end
            trainer.on_micro_step_start(args, accelerator, None, model)
        assert trainer.get_noise_pred_and_target(args, accelerator, None, torch.zeros(1, 16, grid, grid), None, None, None,
                                                 model, None, torch.float32, True, is_train=is_train) is result
        return model._ckpt_skip_blocks

    return trainer, model, accelerator, forward


def micro_steps(trainer, card, accelerator, forward, args, n, **kw):
    counts = []
    for _ in range(n):
        counts.append(forward(args, **kw))
        card.backward(counts[-1])
        trainer.on_micro_step_end(args, accelerator)
    return counts


def test_trainer_picks_the_count_per_micro_step_and_measures_it(monkeypatch, caplog):
    card = FakeCuda(monkeypatch)
    trainer, model, accelerator, forward = make_trainer(monkeypatch)
    args = skip_args(ileco=True, anima_ckpt_skip_blocks_by_tokens="1024:all,4096:all,9216:2")
    caplog.set_level(logging.INFO)
    counts = []
    for _ in range(12):
        reserved = int(card.reserved * GIB)
        k = forward(args)  # 4096 tokens, the table allows all 24
        counts.append(k)
        assert trainer._ckpt_auto_pending == (4096, k, int(13.2 * GIB), reserved) and trainer._ckpt_last_k == k
        card.backward(k)
        trainer.on_micro_step_end(args, accelerator)
        assert trainer._ckpt_auto_pending is None and not trainer._ckpt_auto_open
    assert counts == [0, 1, 2, 3, 6, 12] + [15] * 6  # 15 * 0.9 + 0.3 GiB above 13.2, 0.5 overhead, 1.5 kept of 29.69
    assert TOTAL - card.other - card.reserved >= 1.5 and card.emptied == 0
    assert card.resets == 12  # one peak window per micro-step
    assert [block.gradient_checkpointing for block in model.blocks].count(False) == 15
    announced = [r.getMessage() for r in caplog.records if r.getMessage().startswith("checkpoint skip by free VRAM")]
    assert len(announced) == len(set(counts)) and "(table 24)" in announced[0]  # one line per change, not per micro-step
    assert not any(r.getMessage().startswith("checkpointed ") for r in caplog.records)  # the table's own line is not repeated

    before = card.resets
    assert forward(args, is_train=False) == 15 and card.resets == before  # validation: nothing chosen or measured
    assert micro_steps(trainer, card, accelerator, forward, args, 1, grid=256) == [0]  # 16384 tokens: above the table
    trainer.on_epoch_end(args, accelerator, 0, 12)
    assert "4096:15" in caplog.text and "16384:0" in caplog.text


def test_trainer_releases_the_cache_when_the_margin_is_gone(monkeypatch, caplog):
    card = FakeCuda(monkeypatch)
    trainer, model, accelerator, forward = make_trainer(monkeypatch)
    args = skip_args(ileco=True)
    assert micro_steps(trainer, card, accelerator, forward, args, 10)[-1] == 15
    card.other += 3.0  # another program takes 3 GiB
    caplog.set_level(logging.WARNING)
    counts = micro_steps(trainer, card, accelerator, forward, args, 4)
    assert card.emptied == 1 and "the CUDA cache was released" in caplog.text and "flush 1" in caplog.text
    assert counts == [12] * 4 and TOTAL - card.other - card.reserved >= 1.5  # at once, from what was measured on the way up


def test_trainer_respects_the_memory_fraction_cap(monkeypatch):
    card = FakeCuda(monkeypatch, other=0.5)
    trainer, model, accelerator, forward = make_trainer(monkeypatch)
    args = skip_args(ileco=True)
    monkeypatch.setattr(cuda_memory, "_CAP", {0: int(22 * GIB)})  # --cuda_memory_fraction: this process may reserve 22 GiB
    counts = micro_steps(trainer, card, accelerator, forward, args, 12)
    assert card.reserved <= 22 - 1.5 + 1e-6 and counts[-1] == 7  # 7 * 0.9 + 0.3 above 13.2, 0.5 overhead, 1.5 kept of 22


def test_trainer_leaves_the_table_alone_without_the_option_or_off_cuda(monkeypatch):
    card = FakeCuda(monkeypatch)
    trainer, model, accelerator, forward = make_trainer(monkeypatch)
    assert forward(skip_args(ileco=True, anima_ckpt_skip_keep_free_gib=None)) == 24  # the table's count at once
    assert trainer._ckpt_auto is None and trainer._ckpt_auto_pending is None and card.resets == 0
    accelerator.device = torch.device("cpu")
    assert forward(skip_args(ileco=True)) == 24 and trainer._ckpt_auto is None
    accelerator.device = torch.device("cuda", 0)
    trainer.is_swapping_blocks = True
    forward(skip_args(ileco=True))  # block swap: skipping is off altogether, the model is left as prepare set it
    assert trainer._ckpt_last_k == 0 and trainer._ckpt_auto is None and card.resets == 0


def test_a_second_forward_in_one_micro_step_is_not_measured(monkeypatch):
    card = FakeCuda(monkeypatch)
    trainer, model, accelerator, forward = make_trainer(monkeypatch)
    args = skip_args(ileco=True)
    forward(args)
    forward(args, in_loop=False)  # no on_micro_step_end in between: the peak belongs to neither forward
    assert trainer._ckpt_auto_pending is False
    card.backward(0)
    trainer.on_micro_step_end(args, accelerator)
    assert trainer._ckpt_auto_pending is None and not trainer._ckpt_auto.rises
    assert micro_steps(trainer, card, accelerator, forward, args, 2) == [0, 1]  # the next micro-step starts clean


def test_training_forwards_outside_the_loops_micro_steps_keep_the_table(monkeypatch):
    """The GoRA / RaLoRA gradient pre-computation calls process_batch with is_train=True and no micro-step hooks: nothing
    would measure those forwards, and their pending entry would spoil the first real micro-step."""
    card = FakeCuda(monkeypatch)
    trainer, model, accelerator, forward = make_trainer(monkeypatch)
    args = skip_args(ileco=True)
    for _ in range(5):
        assert forward(args, in_loop=False) == 24  # the table's count
    assert trainer._ckpt_auto is None and trainer._ckpt_auto_pending is None and card.resets == 0
    assert micro_steps(trainer, card, accelerator, forward, args, 3) == [0, 1, 2]  # the loop: chosen and measured
    assert forward(args, in_loop=False) == 24 and card.resets == 3  # and again outside it


def test_a_count_that_keeps_alternating_does_not_fill_the_log(monkeypatch, caplog):
    card = FakeCuda(monkeypatch)
    trainer, model, accelerator, forward = make_trainer(monkeypatch)
    args = skip_args(ileco=True)
    micro_steps(trainer, card, accelerator, forward, args, 10)
    caplog.set_level(logging.INFO)
    for i in range(60):  # gradients of an accumulation window: every other micro-step starts 0.9 GiB higher
        card.static = 13.2 + 0.9 * (i % 2)
        micro_steps(trainer, card, accelerator, forward, args, 1)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("checkpoint skip by free VRAM")]
    assert len(set(trainer._ckpt_auto_last.values())) == 1 and trainer._ckpt_auto_changes[4096] > 20  # it does alternate
    assert len(lines) == trainer.CKPT_AUTO_LOGGED_CHANGES - 7 and "only in the epoch summary" in lines[-1]  # 7 on the way up


def test_the_run_peak_of_the_status_file_survives_the_per_micro_step_reset(monkeypatch):
    from library import device_utils

    card = FakeCuda(monkeypatch)
    monkeypatch.setattr(device_utils, "HAS_CUDA", True)
    monkeypatch.setattr(device_utils, "HAS_XPU", False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    card.peak = 27.3
    cuda_memory.reset_peaks("cuda")  # what every micro-step does under the option
    assert card.peak == card.static  # torch's own counter starts over
    stats = device_utils.get_device_memory_stats()
    assert stats[0]["peak_allocated"] == int(27.3 * GIB)  # --run_control's status.json: the run's peak
