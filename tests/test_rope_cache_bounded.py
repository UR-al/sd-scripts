"""11-27: the RoPE cos/sin cache and the padding-mask cache must stay bounded across many bucket shapes
(an unbounded dict grew ~8 GiB over 1,036 buckets in a real multi-tier run), and evicted entries must be recomputed identically."""
import torch

from library.anima_models import VideoRopePosition3DEmb


def _rope():
    return VideoRopePosition3DEmb(head_dim=24, len_h=64, len_w=64, len_t=4)


def test_rope_cache_is_bounded_and_recomputes_identically():
    rope = _rope()
    fresh = _rope()
    shapes = [(1, 1, h, w, 24) for h in range(2, 12) for w in (3, 5)]  # 20 distinct buckets
    for s in shapes:
        rope.generate_embeddings(s)
        assert len(rope._cos_sin_cache) <= VideoRopePosition3DEmb.COS_SIN_CACHE_MAXSIZE
    # first shape was evicted long ago: recomputing gives bit-identical values to a fresh module
    cos, sin = rope.generate_embeddings(shapes[0])
    cos0, sin0 = fresh.generate_embeddings(shapes[0])
    assert torch.equal(cos, cos0) and torch.equal(sin, sin0)


def test_rope_cache_keeps_recent_hits():
    rope = _rope()
    a = rope.generate_embeddings((1, 1, 4, 4, 24))
    for h in (5, 6, 7):
        rope.generate_embeddings((1, 1, h, 4, 24))
    again = rope.generate_embeddings((1, 1, 4, 4, 24))  # still within the last 4 -> same objects
    assert again[0] is a[0] and again[1] is a[1]
