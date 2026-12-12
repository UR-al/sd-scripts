"""Optional deferred reads for detached logging scalars in an optimizer step."""
import torch


def accumulate_metric(pending, name, total, value, weight):
    """Only scalar logging values are deferred. Skipped losses keep their previous sum."""
    if value is None:
        return total
    if isinstance(value, torch.Tensor):
        if pending is not None:
            pending.add(name, value, weight)
            return total
        value = value.item()
    return (total or 0.) + value * weight


class DeferredLossMetrics:
    """Keep only scalar copies. Sum in Python in arrival order to match the ordinary .item() path."""

    def __init__(self):
        self.pending = []

    def add(self, name: str, value: torch.Tensor, weight: float = 1.0):
        if value.numel() != 1:
            raise ValueError(f"{name} must be a scalar")
        # CUDA graphs and reusable output buffers may overwrite a detached view on the next forward.
        self.pending.append((name, value.detach().reshape(()).clone(), weight))

    def drain(self) -> dict[str, float]:
        if not self.pending:
            return {}
        # A single stack per device. Mixed floating dtypes are promoted by stack before the host copy.
        by_device = {}
        for index, (_, tensor, _) in enumerate(self.pending):
            by_device.setdefault(tensor.device, []).append(index)
        values = [None] * len(self.pending)
        for indices in by_device.values():
            batch = torch.stack([self.pending[index][1] for index in indices])
            for index, number in zip(indices, batch.cpu().tolist()):
                values[index] = number
        totals = {}
        for (name, _, weight), number in zip(self.pending, values):
            totals[name] = totals.get(name, 0.0) + number * weight
        self.pending.clear()
        return totals
