"""Shared update boundary for trainers with one optimizer per block."""
import logging

import torch


class BlockwiseStep:
    """Release completed blocks during backward when safe, with one update per accumulation window."""

    def __init__(self, accelerator, first, first_scheduler, optimizers, schedulers, max_grad_norm):
        self.accelerator = accelerator
        self.optimizers = optimizers
        self.schedulers = schedulers
        self.max_grad_norm = max_grad_norm
        # The caller prepared group zero with the dataloader. Holding its original, unprepared
        # optimizer here used to step only that group on every microbatch.
        optimizers[0], schedulers[0] = first, first_scheduler
        for i in range(1, len(optimizers)):
            optimizers[i], schedulers[i] = accelerator.prepare(optimizers[i], schedulers[i])
        self.params = [
            [p for group in opt.param_groups for p in group["params"] if p.requires_grad]
            for opt in optimizers
        ]
        self.scaler = getattr(accelerator, "scaler", None)
        self.handles = []
        self.completed = set()
        self.seen = [set() for _ in optimizers]
        if self.scaler is not None or accelerator.num_processes > 1:
            logging.getLogger(__name__).warning(
                "Block updates wait for backward to finish under loss scaling or distributed training. "
                "Gradients stay in memory until then."
            )
        else:
            for i, params in enumerate(self.params):
                for p in params:
                    self.handles.append(p.register_post_accumulate_grad_hook(self._make_hook(i)))

    def _make_hook(self, index):
        def after_grad(parameter):
            if not self.accelerator.sync_gradients or index in self.completed:
                return
            self.seen[index].add(parameter)
            if len(self.seen[index]) == len(self.params[index]):
                self._update(index, self.optimizers[index])
        return after_grad

    def _update(self, index, optimizer):
        # Keep the original blockwise trainers' per-parameter clipping.
        if self.max_grad_norm:
            for parameter in self.params[index]:
                if parameter.grad is not None:
                    torch.nn.utils.clip_grad_norm_([parameter], self.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.completed.add(index)

    @property
    def param_groups(self):
        # GradScaler sees one logical update, so one overflow skips every group.
        return [group for opt in self.optimizers for group in opt.param_groups]

    def step(self):
        """Called by GradScaler once, with all gradients already unscaled and checked."""
        for i, opt in enumerate(self.optimizers):
            if any(p.grad is not None for p in self.params[i]):
                self._update(i, getattr(opt, "optimizer", opt))
        return True

    def finish(self):
        if not self.accelerator.sync_gradients:
            return
        if self.scaler is not None:
            stepped = self.scaler.step(self)
            self.scaler.update()
            if not stepped:
                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=True)
        else:
            # Conditional layers may not have fired every hook in a block. Flush only live gradients.
            for i, opt in enumerate(self.optimizers):
                if i not in self.completed and any(p.grad is not None for p in self.params[i]):
                    self._update(i, opt)
        for i, scheduler in enumerate(self.schedulers):
            if i in self.completed:
                scheduler.step()
            self.seen[i].clear()
        self.completed.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
