"""sdxl_train.py validation loss (2026-12-03 integration of group B's patch).

Bug (HEAD 6b4341ec): the full SDXL trainer's calculate_val_loss always used the L2 loss
(conditional_loss(noise_pred, target, "l2", "none", None)) whatever --loss_type the run trained with, so the validation
curve of a huber / smooth_l1 / ... run measured another loss than the training curve. Fix (as train_network.py, group
B): the training --loss_type with the training huber threshold and --loss_scale, plus loss/current_val_loss_l2 and
loss/average_val_loss_l2 when --loss_type is not l2. calculate_val_loss is a closure inside train() that needs the
models, so the call structure is checked on the source (as tests/test_fix1203_huber_callers.py does for the full
trainers).

Run (CPU): CUDA_VISIBLE_DEVICES=-1 venv_t214/Scripts/python.exe -m pytest tests/test_fix1203_sdxl_val_loss.py -q
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _val_fn():
    tree = ast.parse((ROOT / "sdxl_train.py").read_text(encoding="utf-8"))
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "calculate_val_loss"]
    assert len(fns) == 1
    return fns[0]


def _calls(node, attr):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == attr]


def _is_args_attr(node, name):
    return isinstance(node, ast.Attribute) and node.attr == name and isinstance(node.value, ast.Name) \
        and node.value.id == "args"


def test_val_loss_uses_the_training_loss_type_threshold_and_scale():
    fn = _val_fn()
    losses = _calls(fn, "conditional_loss")
    main = [c for c in losses if len(c.args) >= 3 and _is_args_attr(c.args[2], "loss_type")]
    assert len(main) == 1, [ast.unparse(c) for c in losses]
    call = main[0]
    # huber_c is the threshold computed on the validation timesteps, as the training step does
    assert isinstance(call.args[4], ast.Name) and call.args[4].id == "huber_c"
    scale = [kw.value for kw in call.keywords if kw.arg == "scale"]
    assert scale and "args.loss_scale" in ast.unparse(scale[0])
    thresholds = _calls(fn, "get_huber_threshold_if_needed")
    assert len(thresholds) == 1
    assert [ast.unparse(a) for a in thresholds[0].args] == ["args", "timesteps", "noise_scheduler"]


def test_training_step_threshold_matches_validation():
    """The training step computes its threshold the same way (same arguments), so both curves use one loss."""
    tree = ast.parse((ROOT / "sdxl_train.py").read_text(encoding="utf-8"))
    calls = _calls(tree, "get_huber_threshold_if_needed")
    assert len(calls) == 2
    assert {tuple(ast.unparse(a) for a in c.args) for c in calls} == {("args", "timesteps", "noise_scheduler")}


def test_l2_companion_only_for_non_l2_loss_types():
    fn = _val_fn()
    src = ast.unparse(fn)
    l2 = [c for c in _calls(fn, "conditional_loss") if len(c.args) >= 3 and isinstance(c.args[2], ast.Constant)
          and c.args[2].value == "l2"]
    assert len(l2) == 1
    # guarded by args.loss_type != "l2" and logged under the _l2 keys
    guards = [n for n in ast.walk(fn) if isinstance(n, ast.If) and "args.loss_type != 'l2'" in ast.unparse(n.test)]
    assert len(guards) == 2
    assert any(l2[0] in list(ast.walk(g)) for g in guards)
    assert "loss/current_val_loss_l2" in src and "loss/average_val_loss_l2" in src
    # the plain keys stay as before
    assert "'loss/current_val_loss': current_val_loss" in src and "'loss/average_val_loss': average_val_loss" in src
