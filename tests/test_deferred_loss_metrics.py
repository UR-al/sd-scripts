"""CPU checks for deferred logging. Optimizer losses and backpropagation use the original tensors."""
from unittest.mock import patch

import pytest
import torch


def test_loss_sync_default_and_opt_in():
    import train_network
    parser = train_network.setup_parser()
    assert parser.parse_args([]).defer_loss_sync is False
    assert parser.parse_args(["--defer_loss_sync"]).defer_loss_sync


@pytest.mark.parametrize("name", ["wav_mask", "patch_topo", "ffl", "hf", "anchor", "adv"])
def test_chunk_weighted_auxiliary_metrics_with_optional_sync(name):
    from library.loss_metrics import DeferredLossMetrics, accumulate_metric

    x = torch.tensor(.25, requires_grad=True)
    pending = DeferredLossMetrics()
    direct = deferred = None
    for weight, scale in ((.25, 2), (.75, 3)):
        value = x * scale
        direct = accumulate_metric(None, name, direct, value, weight)
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("auxiliary loss sync")):
            deferred = accumulate_metric(pending, name, deferred, value, weight)
        value.detach().fill_(0)
    assert direct == .6875
    assert deferred is None
    assert pending.drain() == {name: direct}
    # A skipped mask or auxiliary metric has no CUDA scalar to read.
    assert accumulate_metric(pending, name, .5, None, .75) == .5
    assert accumulate_metric(pending, name, .5, 0., .75) == .5
    assert pending.drain() == {}


def test_one_bulk_read_per_window_and_no_graph_references():
    from library.loss_metrics import DeferredLossMetrics

    metrics = DeferredLossMetrics()
    x = torch.tensor(1.5, requires_grad=True)
    expected = {}
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("per-microstep sync")):
        for i in range(4):
            value = x * (i + 1)
            metrics.add("loss", value)
            metrics.add("aux", value.to(torch.bfloat16), 0.25)
            metrics.add("aux", value.to(torch.float16), 0.75)
            expected["loss"] = expected.get("loss", 0) + 1.5 * (i + 1)
            # The original loss still participates in backward, independently of logging.
            value.backward()
        assert all(not scalar.requires_grad for _, scalar, _ in metrics.pending)
        with patch.object(torch, "stack", wraps=torch.stack) as stack:
            result = metrics.drain()
            stack.assert_called_once()
    assert result == {"loss": expected["loss"], "aux": expected["loss"]}
    assert float(x.grad) == 10
    assert metrics.drain() == {}


def test_exact_order_and_short_final_window():
    from library.loss_metrics import DeferredLossMetrics

    metrics = DeferredLossMetrics()
    for count in (7, 3, 1):
        expected = {}
        for index in range(count):
            for key, dtype, weight in (("loss", torch.float32, 1.0), ("scaled", torch.bfloat16, 1.0),
                                       ("edm2", torch.float64, 1.0), ("hf", torch.float16, 1 / 3)):
                value = torch.tensor([(index - 1.2345) * 0.99], dtype=dtype)
                metrics.add(key, value, weight)
                expected[key] = expected.get(key, 0.0) + value.item() * weight
                value.fill_(0)  # a reused workspace or graph output must not change a pending scalar
        assert metrics.drain() == expected
        assert not metrics.pending
    with pytest.raises(ValueError, match="scalar"):
        metrics.add("loss", torch.ones(2))
