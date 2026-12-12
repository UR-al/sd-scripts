"""Actual CPU autograd hooks including the first group and GradScaler overflow."""
import pytest
import torch
from accelerate import Accelerator


@pytest.mark.parametrize("distributed,amp", [(False, False), (False, True), (True, False)])
def test_all_groups_wait_for_sync_and_match_full_batch(distributed, amp):
    from library.blockwise_step import BlockwiseStep
    from types import SimpleNamespace

    from accelerate.utils import GradientAccumulationPlugin
    # This synthetic loop has no dataloader. An earlier test may have reached the
    # final batch on Accelerate's shared GradientState.
    plugin = GradientAccumulationPlugin(num_steps=2, sync_with_dataloader=False)
    accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=plugin)
    model = torch.nn.Linear(1, 1)
    params = list(model.parameters())
    for p in params:
        p.data.fill_(1.)
    optimizers = [torch.optim.SGD([p], lr=.1) for p in params]
    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.) for opt in optimizers]
    first, schedule = accelerator.prepare(optimizers[0], schedulers[0])
    scaler = torch.amp.GradScaler("cpu", init_scale=16., growth_interval=1) if amp else None
    context = SimpleNamespace(num_processes=2 if distributed else 1, scaler=scaler, prepare=accelerator.prepare)
    updates = BlockwiseStep(context, first, schedule, optimizers, schedulers, max_grad_norm=0)
    assert optimizers[0] is first and schedulers[0] is schedule
    try:
        for i, coefficient in enumerate((1., 3., 2., float("inf") if amp else 2.)):
            with accelerator.accumulate(model):
                context.sync_gradients = accelerator.sync_gradients
                loss = sum((p ** 2).sum() * coefficient for p in params)
                accelerator.backward(scaler.scale(loss) if scaler else loss)
                updates.finish()
                if i == 0:
                    assert all(p.item() == 1. and p.grad is not None for p in params)
                if i == 1:
                    assert all(p.item() == pytest.approx(.6) and p.grad is None for p in params)
        expected = .6 if amp else .36
        assert all(p.item() == pytest.approx(expected) and p.grad is None for p in params)
        assert all(s.scheduler.last_epoch == (1 if amp else 2) for s in schedulers)
        if amp:
            assert scaler.get_scale() == 16.
    finally:
        updates.close()


def test_group_with_conditionally_missing_gradients_steps_once_and_clips():
    from library.blockwise_step import BlockwiseStep
    from types import SimpleNamespace

    a, b = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
    optimizer = torch.optim.SGD([a, b], lr=.1)
    context = SimpleNamespace(sync_gradients=True, num_processes=1, scaler=None)
    lr = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    updates = BlockwiseStep(context, optimizer, lr, [optimizer], [lr], max_grad_norm=2.)
    try:
        (a * 12).sum().backward()
        updates.finish()
        assert a.item() == pytest.approx(.8) and b.item() == 1.
        (a + b).sum().backward()
        assert a.grad is None and b.grad is None  # both were stepped by the hook
        updates.finish()
        assert a.item() == pytest.approx(.7) and b.item() == pytest.approx(.9)
    finally:
        updates.close()
    (a + b).sum().backward()
    assert a.grad is not None and b.grad is not None
