"""kornia is imported on first use (library/train_util._kornia_losses, 2026-11-22).

kornia 0.8.x runs torch.jit.script on about 40 functions while it imports, and torch 2.14 printed
"FutureWarning: `torch.jit.script` is deprecated" at the start of every training run because train_util imported it
at module level, although only loss_type psnr_loss / geman_mcclure_loss use it.

Run: CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -B -m pytest tests/test_kornia_lazy_import.py -q -p no:cacheprovider
"""
import os
import subprocess
import sys
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# counts torch.jit.script calls while the trainers import (a fresh interpreter: this process may have kornia already)
_PROBE = r"""
import sys, torch
calls = []
real = torch.jit.script
def spy(obj, *a, **k):
    calls.append(getattr(obj, "__qualname__", repr(obj)))
    return real(obj, *a, **k)
torch.jit.script = spy
import anima_train_network, moss_train_network  # noqa: E401,F401
print("RESULT", len(calls), "kornia" in sys.modules)
"""


def test_trainer_imports_neither_kornia_nor_torch_jit_script():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, "-c", _PROBE], cwd=ROOT, env=env, capture_output=True, text=True,
                         encoding="utf-8", timeout=600)
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT")]
    assert out.returncode == 0 and lines, out.stderr[-3000:]
    _, calls, kornia_loaded = lines[-1].split()
    assert calls == "0", f"torch.jit.script ran {calls} times while the trainers imported"
    assert kornia_loaded == "False"


@pytest.mark.parametrize("loss_type", ["psnr_loss", "geman_mcclure_loss"])
def test_kornia_losses_still_work_without_the_deprecation_warning(loss_type):
    from library import train_util

    torch.manual_seed(0)
    pred, target = torch.rand(2, 4, 8, 8), torch.rand(2, 4, 8, 8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss = train_util.conditional_loss(pred, target, loss_type=loss_type, reduction="none")
    assert not [w for w in caught if "torch.jit.script" in str(w.message)]

    import kornia.losses

    # conditional_loss works in float64
    p64, t64 = pred.to(torch.float64), target.to(torch.float64)
    expected = (kornia.losses.psnr_loss(p64, t64, 1.0) if loss_type == "psnr_loss"
                else kornia.losses.geman_mcclure_loss(p64, t64))
    assert torch.equal(loss, expected)
