"""--anima_ckpt_skip_keep_free_gib: pick every micro-step's checkpoint skip count from the VRAM that is left.

A Block that skips gradient checkpointing runs its forward once but keeps its activations until backward, so the skip
table (--anima_ckpt_skip_blocks_by_tokens) trades VRAM for time. A fixed table is tuned for one state of the card: when
the desktop takes another GiB the same table no longer fits, and on Windows the allocator then grows into shared memory
without an error while every micro-step takes about twice as long (Anima 2.9B, RTX 5090 32 GB, 2026-12-18: 3.25 ->
7.9 s at 16,384 tokens once the whole card showed 31.82 of 31.84 GiB used).

SkipController lowers the table's count (never raises it) so that the micro-step's peak, plus the allocator's overhead,
plus the margin to keep, fits in what this process and the card's free memory add up to (reserved + free: the card
minus the other programs, however far the pool has grown). It learns the need from the run itself: per micro-step
token count and skip count it keeps how far the allocated bytes rose above their level at the start of the micro-step
(the level itself moves: optimizer state appears at the first optimizer step, gradients during an accumulation window,
so the absolute peak of one micro-step says little about the next). Only the last WINDOW rises of a pair count, the
largest of them, so a one-time allocation inside a micro-step (the merged-weight cache of --anima_ckpt_nograd_merged
at the very first one) ages out; a pair measured fewer than CONFIRM times is taken higher by the widest spread seen.

The rise is flat while the checkpointed Blocks' own recompute dominates and then grows by one Block's activations per
skipped Block (convex in the count). The first visits of a token count therefore go up one Block at a time (0, 1, 2,
...) until two neighbouring steps cost the same; from then on the line through the measured counts gives the next one,
never more than double. A Block's cost grows with the tokens, so once one token count has shown its cost the blind
steps of the others are only taken when a Block of that cost (per token) still fits. A count measured as not fitting is never chosen again while it does not fit: between the
largest count that fits and the smallest that does not, the chord between them (above the convex need) picks the next
one to try. Counts are learned per exact token count; nothing here touches torch (the trainer reads the allocator and
passes bytes in).

When the card has less than FLUSH_BELOW of the margin free (another program took memory, or a step went too far), the
trainer releases the CUDA cache; the pool then rebuilds at counts that keep the margin. A release that does not help is
repeated at doubling intervals, not every time. A smaller dent of the margin is tolerated: the pool never shrinks by
itself, so lower counts alone would cost time and return nothing.
"""
import math
from collections import deque
from typing import Optional

GIB = 2**30
FLAT = 2**20  # a step that costs less than this per Block: no growth seen (the flat part)
COLLINEAR = 0.15  # two neighbouring steps cost the same within this: both are past the flat part, the line is trusted
WINDOW = 3  # rises kept per (tokens, count) pair: the largest of the last WINDOW counts
CONFIRM = 3  # measurements of a pair before its largest rise is taken as it is
MIN_OVERHEAD = GIB // 2  # reserved - peak allocated to expect at least (fragmentation)
MAX_OVERHEAD = 2 * GIB
FLUSH_BELOW = 0.75  # of the margin: with less than this free the cache is released
MAX_FLUSH_WAIT = 1024  # micro-steps between two releases at most (the wait doubles while releases do not help)


class SkipController:
    def __init__(self, keep_free_bytes: int, flush_every: int = 16):
        self.keep_free = int(keep_free_bytes)
        self.flush_below = int(self.keep_free * FLUSH_BELOW)
        self.flush_every = flush_every  # micro-steps between two releases, to start with
        self.flush_wait = flush_every
        self.rises: dict = {}  # micro-step tokens -> {skip count: deque of the last WINDOW rises} in bytes
        self.overheads: deque = deque(maxlen=WINDOW)  # reserved - highest peak, each time the pool grew
        self.block_cost: dict = {}  # micro-step tokens -> bytes per skipped Block, once its steps agreed
        self.max_peak = 0  # the highest peak allocated since the pool was last released
        self.micro_steps = 0
        self.last_flush: Optional[int] = None
        self.flushes = 0

    # --- memory the next micro-step may use -------------------------------------------------------------------------
    def overhead(self) -> int:
        return min(MAX_OVERHEAD, max(MIN_OVERHEAD, max(self.overheads, default=0)))

    def allowed_peak(self, reserved: int, free: int) -> int:
        """The peak allocated bytes that keep the margin. reserved + free is what the other programs leave of the card;
        a pool that grew too far lowers free by as much, so an overshoot does not raise what is allowed."""
        return reserved + free - self.keep_free - self.overhead()

    def held_peak(self, reserved: int, free: int) -> int:
        """The peak the counts already measured may reach. A dent of the margin too small for a release (free still
        above FLUSH_BELOW of it) is left alone: lowering the counts would not give the memory back, so the pool is
        used as it is, up to the highest peak it held. No count is tried for the first time on that allowance."""
        allowed = self.allowed_peak(reserved, free)
        if self.flush_below <= free < self.keep_free:
            allowed = max(allowed, reserved - self.overhead(), min(reserved, self.max_peak))
        return allowed

    def should_flush(self, free: int) -> bool:
        """The margin is dented (another program took memory, or the pool grew beyond what the counts need): release
        this process's cached blocks and let the pool rebuild."""
        if free >= self.flush_below:
            return False
        return self.last_flush is None or self.micro_steps - self.last_flush >= self.flush_wait

    def flushed(self) -> None:
        again = self.last_flush is not None and self.micro_steps - self.last_flush < 4 * self.flush_wait
        self.flush_wait = min(MAX_FLUSH_WAIT, 2 * self.flush_wait) if again else self.flush_every  # it did not help: back off
        self.last_flush = self.micro_steps
        self.flushes += 1
        self.max_peak = 0  # the pool starts over; the overhead it showed is kept

    # --- the skip count ---------------------------------------------------------------------------------------------
    def spread(self, tokens: Optional[int] = None) -> int:
        """The widest spread of one pair's rises: of this token count when it has shown one, else of any."""
        def widest(pairs):
            return max((max(rises) - min(rises) for rises in pairs if len(rises) > 1), default=None)
        own = widest(self.rises.get(tokens, {}).values())
        if own is not None:
            return own
        return widest(rises for pairs in self.rises.values() for rises in pairs.values()) or 0

    def choose(self, tokens: int, cap: int, reserved: int, free: int, allocated: int) -> int:
        """The skip count for a micro-step of this many tokens: at most cap (the table's count). allocated: the bytes
        allocated now, at the start of the micro-step."""
        self.micro_steps += 1
        if reserved < self.max_peak:  # the cache was released elsewhere (epoch end, sampling): the pool starts over
            self.max_peak = 0
        if cap <= 0:
            return 0
        pairs = self.rises.get(tokens)
        if not pairs:
            return 0  # first visit: every Block checkpointed, the floor of this token count
        allowed = self.allowed_peak(reserved, free) - allocated
        spread = self.spread(tokens)
        seen = {k: max(rises) for k, rises in pairs.items() if k <= cap}  # as measured
        need = {k: seen[k] + (spread if len(pairs[k]) < CONFIRM else 0) for k in seen}  # what to count on
        counts = sorted(seen)
        held = self.held_peak(reserved, free) - allocated
        bad = next((k for k in counts if need[k] > held), None)  # the smallest count measured as not fitting
        fitting = [k for k in counts if bad is None or k < bad]
        if not fitting:
            return 0  # not even the floor fits: nothing to lower
        fit = fitting[-1]
        if bad is not None:
            # between a count that fits and one that does not: the chord lies above the convex need
            slope = (need[bad] - seen[fit]) / (bad - fit)
            k = fit + math.floor((allowed - spread - seen[fit]) / slope)
            return max(fit, min(k, bad - 1))
        if fit >= cap:
            return cap
        slope = self._trusted_slope(seen, counts)
        if slope is None:  # the flat part may end anywhere: one Block at a time, if a Block of the cost seen elsewhere fits
            elsewhere = max((cost / t for t, cost in self.block_cost.items()), default=0) * tokens
            return fit + 1 if max(seen[fit], need[fit]) + elsewhere <= allowed else fit
        self.block_cost[tokens] = slope
        k = fit + math.floor((allowed - spread - seen[fit]) / slope)
        return max(fit, min(k, cap, max(2 * fit, fit + 1)))  # never more than double what was measured

    @staticmethod
    def _trusted_slope(seen: dict, counts: list) -> Optional[float]:
        """Bytes per Block above the highest count, when its two last steps agree (both past the flat part): the
        steepest step measured, as the need is convex and a rise only errs upwards."""
        if len(counts) < 3:
            return None
        steps = [(seen[b] - seen[a]) / (b - a) for a, b in zip(counts, counts[1:])]
        last, before = steps[-1], steps[-2]
        if last < FLAT or abs(last - before) > COLLINEAR * last:
            return None
        return max(steps)

    def observe(self, tokens: int, k: int, peak: int, allocated: int, reserved_before: int, reserved: int) -> None:
        """The micro-step that just ran with skip count k: its peak allocated bytes, the bytes allocated at its start,
        and the reserved bytes before and after it."""
        rise = max(0, int(peak) - int(allocated))
        self.rises.setdefault(tokens, {}).setdefault(k, deque(maxlen=WINDOW)).append(rise)
        self.max_peak = max(self.max_peak, int(peak))
        if reserved > reserved_before:  # the pool grew: what it holds beyond the highest peak is the allocator's overhead
            self.overheads.append(max(0, int(reserved) - self.max_peak))
