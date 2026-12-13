"""Check the user-visible effect of a leaked autocast scope after checkpoint recomputation."""
import torch


def assert_weight_cache_refreshes():
    # A cached bf16 copy of a trainable fp32 weight must expire when a forward ends.
    # A leaked nesting level keeps the old zero even after the parameter changes.
    weight = torch.nn.Parameter(torch.zeros(1, 2))
    x = torch.ones(1, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.nn.functional.linear(x, weight).item() == 0
    with torch.no_grad():
        weight.fill_(1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.nn.functional.linear(x, weight).item() == 2, "stale autocast weight after checkpoint backward"
