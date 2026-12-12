# Routed-LoKr shared branch from a plain LyCORIS LoKr file (network_args `routed_shared_from=<lokr .safetensors>`):
# a finished plain LoKr+DoRA LoRA (algo=lokr, dora_wd=True, wd_on_output=True) becomes the routed shared branch and its
# DoRA magnitude m_S, both frozen; only the experts (and their DoRA rows expert_dora_delta) train.
#
# Structure (shared factor, full_matrix, decompose_both, dim, alpha) is read from the file's ss_network_args /
# ss_network_dim / ss_network_alpha; an explicit network_arg that disagrees is refused. At network creation every module
# is checked strictly (module set, tensor names = factorisation, shapes, alpha / scale, dora_scale [out, 1] = output-axis
# DoRA) and every mismatch is listed in one bilingual error.
#
# Key mapping: <prefix>.lokr_w1 / .lokr_w2 (or _a/_b) / .alpha -> <prefix>.shared.*, <prefix>.dora_scale -> the same key.
#
# With an expert at step 0 (zero direction, zero DoRA row) and with no trigger (route -1) the merged weight is the plain
# LyCORIS one: V = W0 + kron(w1, w2) * scale, W = V * (m / (||V||_row + eps)). The plain fast path computes the last
# factor as 1 * (s - 1) + 1, which equals s exactly for 0.5 <= s < 2^24 (Sterbenz); on rows with s < 0.5 (a trained
# dora_scale can get small or negative) it rounds at 1 and the routed V * s (the export's form) is the closer one.
#
# The frozen tensors are kept like append mode's parent (library/routed_lokr_append.py, same hooks): requires_grad False
# (re-applied after LyCORIS' requires_grad_(True)), not in the optimizer, checked after the first backward, copied
# byte-exact from the source at every save (named <prefix>.shared.*), and the written file is re-read before it replaces
# the target. The saved file is a normal routed-lokr file plus metadata ss_routed_shared_from (source name, SHA-256,
# epoch, frozen).

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from library import routed_lokr as rl
from library import routed_lokr_append as rla
from library.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

SHARED_FROM_METADATA_KEY = "ss_routed_shared_from"
LABEL = "routed-lokr shared_from"

_EPOCH_RE = re.compile(r"-(\d{6})\.safetensors$", re.IGNORECASE)
_SHOW = 40  # mismatches shown in one error

# cfg field -> network_args keys that set it explicitly (parse_config's own fallbacks included)
_EXPLICIT_KEYS: Dict[str, Tuple[str, ...]] = {
    "shared_factor": ("shared_factor", "factor"),
    "shared_full_matrix": ("shared_full_matrix", "full_matrix"),
    "shared_decompose_both": ("shared_decompose_both", "decompose_both"),
    "shared_dim": ("shared_dim",),
    "shared_alpha": ("shared_alpha",),
    "dora": ("dora_wd",),
    "wd_on_output": ("wd_on_output",),
}
# options of the source network that change its weights in a way routed-lokr does not reproduce
_SOURCE_REFUSED = ("unbalanced_factorization", "rs_lora", "rescaled", "use_scalar", "bypass_mode", "use_tucker",
                   "train_norm")


def _bilingual(problems: Sequence[Tuple[str, str]], head_en: str, head_ko: str) -> ValueError:
    shown = list(problems[:_SHOW])
    more = len(problems) - len(shown)
    en = "\n  ".join(p[0] for p in shown) + (f"\n  ... and {more} more" if more else "")
    ko = "\n  ".join(p[1] for p in shown) + (f"\n  ... 외 {more}개" if more else "")
    return ValueError(f"routed-lokr: {head_en} ({len(problems)}):\n  {en}\n / routed-lokr: {head_ko} ({len(problems)}개):\n  {ko}")


def _names(items: Sequence[str], limit: int = 8) -> str:
    items = list(items)
    return ", ".join(items[:limit]) + (f", ... (+{len(items) - limit})" if len(items) > limit else "")


# ======================================================================================================================
# source file & config
# ======================================================================================================================


def read_plain_lokr(path: str) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """(file metadata, parsed ss_network_args) of a plain LyCORIS LoKr .safetensors file. Raises bilingual ValueError."""
    p = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(p):
        raise rl._err(f"routed_shared_from={path!r}: file not found", f"routed_shared_from={path!r}: 파일이 없습니다")
    if os.path.splitext(p)[1].lower() != ".safetensors":
        raise rl._err(f"routed_shared_from={path!r}: must be a .safetensors file",
                      f"routed_shared_from={path!r}: .safetensors 파일이어야 합니다")
    from safetensors import safe_open

    with safe_open(p, framework="pt", device="cpu") as f:
        md = dict(f.metadata() or {})
    if md.get(rl.METADATA_CONFIG_KEY):
        raise rl._err(f"routed_shared_from={path!r} is a routed-lokr file, not a plain LoKr; to train on top of a routed"
                      " file use routed_parent=",
                      f"routed_shared_from={path!r} 는 routed-lokr 파일입니다(일반 LoKr 아님). routed 파일 위에 이어"
                      " 학습하려면 routed_parent= 를 쓰세요")
    raw = md.get("ss_network_args")
    if not raw:
        raise rl._err(f"routed_shared_from={path!r}: no ss_network_args metadata, so its LoKr structure (factor,"
                      " full_matrix, DoRA) is unknown",
                      f"routed_shared_from={path!r}: ss_network_args 메타데이터가 없어 LoKr 구조(factor, full_matrix,"
                      " DoRA)를 알 수 없습니다")
    try:
        net_args = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise rl._err(f"routed_shared_from={path!r}: unreadable ss_network_args ({exc})",
                      f"routed_shared_from={path!r}: ss_network_args 를 읽을 수 없습니다") from None
    if not isinstance(net_args, dict):
        raise rl._err(f"routed_shared_from={path!r}: ss_network_args is not a mapping",
                      f"routed_shared_from={path!r}: ss_network_args 형식이 다릅니다")
    return md, net_args


def plain_structure(md: Dict[str, str], net_args: Dict[str, Any]
                    ) -> Tuple[Dict[str, Any], set, List[Tuple[str, str]]]:
    """(RoutedLokrConfig fields the source fixes, fields without effect in it, refusals as (en, ko) pairs)."""
    problems: List[Tuple[str, str]] = []

    def flag(key: str, default: bool, src: Dict[str, Any] = net_args) -> bool:
        try:
            return rl._bool(src, key, default)
        except ValueError:
            problems.append((f"{key}={src.get(key)!r} is not a boolean", f"{key}={src.get(key)!r} 는 참/거짓 값이 아닙니다"))
            return default

    module = str(md.get("ss_network_module", "") or "")
    if module and not module.startswith("lycoris"):
        problems.append((f"ss_network_module={module!r}: not a LyCORIS network",
                         f"ss_network_module={module!r}: LyCORIS 네트워크가 아닙니다"))
    algo = str(net_args.get("algo", md.get("ss_lycoris_algo", "")) or "").strip().lower()
    if algo != "lokr":
        problems.append((f"algo={algo!r}: needs algo=lokr", f"algo={algo!r}: algo=lokr 여야 합니다"))
    try:
        factor = rl._int(net_args, "factor", -1)
    except ValueError:
        factor = -1
        problems.append((f"factor={net_args.get('factor')!r} is not an integer", f"factor={net_args.get('factor')!r} 는 정수가 아닙니다"))
    full_matrix = flag("full_matrix", False)
    decompose_both = flag("decompose_both", False)
    try:
        dim = rl._int(md, "ss_network_dim", None)
        alpha = rl._float_opt(md, "ss_network_alpha", None)
    except ValueError:
        dim, alpha = None, None
    if dim is None or dim < 1:
        problems.append((f"ss_network_dim={md.get('ss_network_dim')!r}: no LoKr dim in the metadata",
                         f"ss_network_dim={md.get('ss_network_dim')!r}: 메타데이터에 LoKr dim 이 없습니다"))
        dim = 1
    if alpha is None:
        alpha = float(dim)
    dora = flag("dora_wd", False)
    wd_on_output = flag("wd_on_output", flag("wd_on_output", False, md))
    if not dora:
        problems.append(("no DoRA (dora_wd=True needed: the routed shared branch is LoKr+DoRA)",
                         "DoRA 가 없습니다(dora_wd=True 필요: routed 공통 가지는 LoKr+DoRA)"))
    elif not wd_on_output:
        problems.append(("DoRA on the input axis (wd_on_output=False); routed-lokr normalises output rows",
                         "DoRA 가 입력 축입니다(wd_on_output=False). routed-lokr 는 출력 행 정규화만 지원합니다"))
    for key in _SOURCE_REFUSED:
        if flag(key, False):
            problems.append((f"{key}=True in the source network is not supported", f"원본 네트워크의 {key}=True 는 지원하지 않습니다"))
    if factor == 0 or factor < -1:
        problems.append((f"factor={factor}: use -1 or a positive integer", f"factor={factor}: -1 또는 양의 정수여야 합니다"))
    structure = {
        "shared_factor": int(factor),
        "shared_full_matrix": bool(full_matrix),
        "shared_decompose_both": bool(decompose_both),
        "shared_dim": int(dim),
        "shared_alpha": float(alpha),
        "dora": True,
        "wd_on_output": True,
    }
    # full_matrix: every module keeps lokr_w1 and lokr_w2 whole, LyCORIS then sets alpha = dim (scale 1)
    free = {"shared_alpha"} if full_matrix else set()
    return structure, free, problems


def _explicit(kw: dict, field: str) -> bool:
    for key in _EXPLICIT_KEYS[field]:
        if key not in kw or kw[key] is None:
            continue
        if isinstance(kw[key], str) and kw[key].strip().lower() in ("", "none"):
            continue
        return True
    return False


def merge_shared_from_config(kw: dict, values: Dict[str, Any], path: str) -> Dict[str, Any]:
    """RoutedLokrConfig fields with the shared structure of the plain LoKr file `path` (explicit disagreeing
    network_args are refused, every problem listed); unmatched_policy must be 'error' or 'skip'."""
    md, net_args = read_plain_lokr(path)
    structure, free, problems = plain_structure(md, net_args)
    out = dict(values)
    for field, src in structure.items():
        if _explicit(kw, field) and field not in free:
            own = values[field]
            same = float(own) == float(src) if isinstance(src, float) or isinstance(own, float) else own == src
            if not same:
                problems.append((f"{field}={own!r} (file {src!r})", f"{field}={own!r} (파일 {src!r})"))
        out[field] = src
    if values.get("unmatched_policy") == "shared_only":
        problems.append(("routed_unmatched=shared_only: the shared branch is frozen, so images without a trigger would"
                         " train nothing; use routed_unmatched=skip (drop them) or error",
                         "routed_unmatched=shared_only: 공통 가지가 얼려 있어 트리거 없는 그림은 아무것도 학습하지"
                         " 않습니다. routed_unmatched=skip(빼기) 또는 error 를 쓰세요"))
    if problems:
        raise _bilingual(problems, f"routed_shared_from={path!r} cannot be used",
                         f"routed_shared_from={path!r} 를 쓸 수 없습니다")
    out["shared_from_path"] = os.path.abspath(os.path.expanduser(path))
    if out["shared_from_path"] not in _LOGGED:  # parse_config runs more than once per process
        _LOGGED.add(out["shared_from_path"])
        epoch, _ = source_epoch(path, md)
        logger.info(
            f"routed-lokr: routed_shared_from {os.path.basename(path)} (epoch {epoch}): structure fits (LoKr factor"
            f" {out['shared_factor']}, full_matrix {out['shared_full_matrix']}, dim {out['shared_dim']}, DoRA on the output"
            f" axis); tensors are checked when the network is built / 구조 일치, 텐서는 네트워크를 만들 때 검사"
        )
    return out


_LOGGED: set = set()


def source_epoch(path: str, md: Dict[str, str]) -> Tuple[Optional[int], str]:
    """(epoch of the source file, where it was read: 'ss_epoch' / 'file name' / '')."""
    try:
        if md.get("ss_epoch") not in (None, ""):
            return int(md["ss_epoch"]), "ss_epoch"
    except (TypeError, ValueError):
        pass
    m = _EPOCH_RE.search(os.path.basename(path))
    if m:
        return int(m.group(1)), "file name"
    return None, ""


# ======================================================================================================================
# the frozen source
# ======================================================================================================================


def _net_suffix(src_suffix: str) -> str:
    return src_suffix if src_suffix == "dora_scale" else f"shared.{src_suffix}"


def _plain_scale(suffixes: Sequence[str], shapes: Dict[str, Tuple[int, ...]], alpha: float) -> float:
    """LyCORIS LokrModule's scale for a module with these tensors: 1 when w1 and w2 are whole, else alpha / dim."""
    use_w1, use_w2 = "lokr_w1" in suffixes, "lokr_w2" in suffixes
    if use_w1 and use_w2:
        return 1.0
    rank_from = "lokr_w2_b" if not use_w2 else "lokr_w1_b"
    rank = int(shapes[rank_from][0]) if rank_from in shapes and shapes[rank_from] else 0
    return float(alpha) / rank if rank else float("nan")


class SharedFromPlain:
    """The frozen plain LoKr source of the shared branch (records each tensor's SHA-256 at start). Same interface as
    routed_lokr_append.RoutedParent (stored in the same network attribute, so the same trainer hooks run)."""

    label = LABEL
    metadata_key = SHARED_FROM_METADATA_KEY
    k_old = 0  # no frozen experts
    run_base_sha256: str = ""

    def __init__(self, path: str, cfg: "rl.RoutedLokrConfig"):
        from safetensors import safe_open

        self.path = os.path.abspath(path)
        self.cfg = cfg
        self.metadata, self.net_args = read_plain_lokr(self.path)
        self.records: Dict[str, Tuple[str, Tuple[int, ...], str]] = {}
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                self.records[key] = (str(t.dtype), tuple(t.shape), rla.tensor_sha256(t))
        self.file_sha256 = rla.file_sha256(self.path)
        self.prefixes = sorted({k.split(".", 1)[0] for k in self.records})
        self.epoch, self.epoch_from = source_epoch(self.path, self.metadata)
        logger.info(
            f"{LABEL}: shared branch and m_S from {os.path.basename(self.path)} ({len(self.records)} tensors,"
            f" {len(self.prefixes)} modules, epoch {self.epoch if self.epoch is not None else '?'}, sha256"
            f" {self.file_sha256[:12]}), frozen; experts {list(cfg.triggers)} train"
        )

    # ------------------------------------------------------------------------------------------------- reading

    def _get(self, f, key: str) -> torch.Tensor:
        t = f.get_tensor(key)
        rec = self.records.get(key)
        if rec is None or rla.tensor_sha256(t) != rec[2]:
            raise rl._err(f"routed_shared_from {self.path!r} changed during the run ({key})",
                          f"학습 중에 routed_shared_from 파일 {self.path!r} 이 바뀌었습니다({key})")
        return t

    def _module_keys(self, prefix: str) -> List[str]:
        return [k for k in self.records if k.split(".", 1)[0] == prefix]

    def net_key(self, src_key: str) -> str:
        prefix, suffix = src_key.split(".", 1)
        return f"{prefix}.{_net_suffix(suffix)}"

    # ------------------------------------------------------------------------------------------------- loading

    @torch.no_grad()
    def load_into(self, mods: Sequence[nn.Module], partial: bool = False) -> int:
        """Check every module against the source (all mismatches listed in one error), copy the shared branch and m_S,
        and freeze them. `partial` (tests / tools): `mods` may be a subset of the source's modules. Returns the number of
        frozen tensors."""
        from safetensors import safe_open

        by_name = {m.lora_name: m for m in mods}
        problems: List[Tuple[str, str]] = []
        missing = sorted(set(by_name) - set(self.prefixes))
        extra = [] if partial else sorted(set(self.prefixes) - set(by_name))
        if missing:
            problems.append((f"{len(missing)} network modules are not in the file: {_names(missing)}",
                             f"네트워크 모듈 {len(missing)}개가 파일에 없습니다: {_names(missing)}"))
        if extra:
            problems.append((f"{len(extra)} file modules are not in this network: {_names(extra)} (use the source's"
                             " preset / target modules)",
                             f"파일 모듈 {len(extra)}개가 이 네트워크에 없습니다: {_names(extra)} (원본과 같은 preset /"
                             " 대상 모듈을 쓰세요)"))
        frozen = 0
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for name, m in by_name.items():
                if name in missing:
                    continue
                keys = self._module_keys(name)
                src_shapes = {k[len(name) + 1:]: self.records[k][1] for k in keys}
                src_dtypes = {k[len(name) + 1:]: self.records[k][0] for k in keys}
                want = {s: tuple(v.shape) for s, v in m.shared.state_dict().items()}
                got = {s: shp for s, shp in src_shapes.items() if s != "dora_scale"}
                bad: List[Tuple[str, str]] = []
                if set(got) != set(want):
                    bad.append((f"{name}: tensors {sorted(got)} in the file, {sorted(want)} here (factor / full_matrix /"
                                " decompose_both differ)",
                                f"{name}: 파일 텐서 {sorted(got)}, 이 네트워크 {sorted(want)} (factor / full_matrix /"
                                " decompose_both 가 다름)"))
                else:
                    for s in sorted(want):
                        if got[s] != want[s]:
                            bad.append((f"{name}.{s}: shape {list(got[s])} in the file, {list(want[s])} here (factorisation)",
                                        f"{name}.{s}: 파일 모양 {list(got[s])}, 이 네트워크 {list(want[s])} (인수분해가 다름)"))
                for s, dt in src_dtypes.items():
                    if dt not in ("torch.float32", "torch.float16", "torch.bfloat16"):
                        bad.append((f"{name}.{s}: dtype {dt} is not a float", f"{name}.{s}: dtype {dt} 는 실수형이 아닙니다"))
                if "dora_scale" not in src_shapes:
                    bad.append((f"{name}: no dora_scale in the file (DoRA)", f"{name}: 파일에 dora_scale 이 없습니다(DoRA)"))
                elif m.dora_scale is None or src_shapes["dora_scale"] != tuple(m.dora_scale.shape):
                    want_ds = None if m.dora_scale is None else list(m.dora_scale.shape)
                    bad.append((f"{name}.dora_scale: shape {list(src_shapes['dora_scale'])} in the file, {want_ds} here"
                                " (wd_on_output=True gives [out, 1])",
                                f"{name}.dora_scale: 파일 모양 {list(src_shapes['dora_scale'])}, 이 네트워크 {want_ds}"
                                " (wd_on_output=True 면 [out, 1])"))
                if not bad and "alpha" in got:
                    alpha = float(self._get(f, f"{name}.alpha").float())
                    mine = float(m.shared.alpha.float())
                    if alpha != mine:
                        bad.append((f"{name}.alpha: {alpha:g} in the file, {mine:g} here",
                                    f"{name}.alpha: 파일 {alpha:g}, 이 네트워크 {mine:g}"))
                    routed_scale = 1.0 if (m.shared.use_w1 and m.shared.use_w2) else alpha / m.shared.lora_dim
                    plain_scale = _plain_scale(list(got), got, alpha)
                    if routed_scale != plain_scale:
                        bad.append((f"{name}: scale {routed_scale:g} here, {plain_scale:g} in LyCORIS",
                                    f"{name}: scale 이 네트워크 {routed_scale:g}, LyCORIS {plain_scale:g}"))
                if bad:
                    problems.extend(bad)
                    continue
                shared = {s: self._get(f, f"{name}.{s}") for s in want}
                m.shared.load_state_dict(shared, strict=True)
                m.dora_scale.copy_(self._get(f, f"{name}.dora_scale").to(m.dora_scale.dtype))
                for s, t in shared.items():
                    if not rla._equal_exact(m.shared.state_dict()[s], t):
                        problems.append((f"{name}.shared.{s}: the network's {m.shared.state_dict()[s].dtype} cannot hold"
                                         f" the file's {t.dtype} values exactly",
                                         f"{name}.shared.{s}: 네트워크 dtype 이 파일 값을 그대로 담지 못합니다"))
                for _, p in rla._named_frozen(m, 0):
                    setattr(p, rla.FROZEN_ATTR, True)
                    p.requires_grad_(False)
                    frozen += 1
        if problems:
            raise _bilingual(problems, f"routed_shared_from {self.path!r} does not fit this network",
                             f"routed_shared_from 파일이 이 네트워크와 맞지 않습니다")
        return frozen

    # ------------------------------------------------------------------------------------------------- checks

    def verify_network(self, mods: Sequence[nn.Module], where: str) -> None:
        """The frozen tensors in memory equal the source's exactly and have no gradient."""
        from safetensors import safe_open

        problems: List[str] = []
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for m in mods:
                for pname, p in rla._named_frozen(m, 0):
                    if p.requires_grad or p.grad is not None:
                        problems.append(f"{pname}: requires_grad={p.requires_grad}, grad={'set' if p.grad is not None else None}")
                native = m.state_dict()
                for k in self._module_keys(m.lora_name):
                    suffix = _net_suffix(k[len(m.lora_name) + 1:])
                    cur = native.get(suffix)
                    if cur is None:
                        problems.append(f"{m.lora_name}.{suffix}: missing in the network")
                    elif not rla._equal_exact(cur, self._get(f, k)):
                        problems.append(f"{m.lora_name}.{suffix}: changed")
                if len(problems) >= 10:
                    break
        if problems:
            raise RuntimeError(
                f"{LABEL} ({where}): frozen shared tensors were modified or got gradients: {problems[:10]}"
                f" / {LABEL}({where}): 얼린 공통 텐서가 바뀌었거나 gradient 가 생겼습니다"
            )

    def verify_grads(self, mods: Sequence[nn.Module], where: str) -> None:
        bad = [n for m in mods for n, p in rla._named_frozen(m, 0) if p.requires_grad or p.grad is not None]
        if bad:
            raise RuntimeError(f"{LABEL} ({where}): frozen shared tensors are trainable or have gradients: {bad[:5]}"
                               f" / 얼린 공통 텐서가 학습 대상이거나 gradient 가 있습니다")

    # ------------------------------------------------------------------------------------------------- saving

    def lineage_json(self) -> str:
        return json.dumps(
            {
                "file": os.path.basename(self.path),
                "sha256": self.file_sha256,
                "epoch": self.epoch,
                "epoch_from": self.epoch_from,
                "frozen": True,
                "format": "lycoris-lokr",
                "modules": len(self.prefixes),
                "base_sha256": str(self.metadata.get("ss_new_sd_model_hash", "") or ""),
            },
            ensure_ascii=False, separators=(",", ":"),
        )

    def check_base(self, base_sha256: str, at_start: bool = False, log=None) -> None:
        mine = str(self.metadata.get("ss_new_sd_model_hash", "") or "")
        if mine and base_sha256 and mine != base_sha256:
            raise rl._err(f"routed_shared_from {self.path!r} was trained on another base model (sha256 {mine[:12]} !="
                          f" {base_sha256[:12]})",
                          f"routed_shared_from 파일의 베이스 모델이 다릅니다({mine[:12]} != {base_sha256[:12]})")
        if at_start:
            self.run_base_sha256 = str(base_sha256 or "")
            if log is not None:
                if mine and base_sha256:
                    log.info(f"{LABEL}: base model matches the source file (sha256 {mine[:12]})")
                else:
                    log.warning(f"{LABEL}: the base model could not be compared with the source file"
                                f" (file {mine[:12] or 'none'}, this run {base_sha256[:12] or 'none'})")

    def merge_for_save(
        self,
        mods: Sequence[nn.Module],
        converted: Dict[str, torch.Tensor],
        cast: Callable[[str, torch.Tensor], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """The routed file: the shared branch and m_S byte-exact from the source (under <prefix>.shared.* /
        <prefix>.dora_scale), the experts and expert_dora_delta cast by `cast`."""
        from safetensors import safe_open

        self.verify_grads(mods, "save")
        out: Dict[str, torch.Tensor] = {}
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for key in self.records:
                nk = self.net_key(key)
                cur = converted.get(nk)
                if cur is None:
                    raise RuntimeError(f"{LABEL} save: {nk} missing in the network / 저장: 네트워크에 {nk} 가 없습니다")
                ref = self._get(f, key)
                if not rla._equal_exact(cur, ref):
                    raise RuntimeError(f"{LABEL} save: frozen {nk} changed / 저장: 얼린 {nk} 가 바뀌었습니다")
                out[nk] = ref
        for key, value in converted.items():
            if key in out:
                continue
            if not (rla._EXPERT_KEY.match(key) or key.endswith(".expert_dora_delta")):
                raise RuntimeError(f"{LABEL} save: unexpected tensor {key} / 저장: 예상 밖 텐서 {key}")
            out[key] = cast(key, value)
        return out

    def verify_saved(self, path: str, expected: Dict[str, torch.Tensor]) -> None:
        """Re-read the written file: same key set, the source tensors byte-exact, metadata present."""
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if keys != set(expected):
                raise RuntimeError(f"{LABEL} save: written keys differ ({len(keys)} vs {len(expected)})"
                                   f" / 저장한 파일의 키가 다릅니다")
            for key, (_, _, sha) in self.records.items():
                if rla.tensor_sha256(f.get_tensor(self.net_key(key))) != sha:
                    raise RuntimeError(f"{LABEL} save: {self.net_key(key)} differs from the source in the written file"
                                       f" / 저장한 파일의 {self.net_key(key)} 가 원본과 다릅니다")
            md = f.metadata() or {}
            if not md.get(rl.METADATA_CONFIG_KEY) or not md.get(SHARED_FROM_METADATA_KEY):
                raise RuntimeError(f"{LABEL} save: metadata missing / 저장한 파일에 메타데이터가 없습니다")


def attach(network, mods: Sequence[nn.Module], log=logger, all_loras: Optional[Sequence[nn.Module]] = None
           ) -> Optional[SharedFromPlain]:
    """Load and freeze the shared branch from routed_shared_from (no-op without it)."""
    if not mods:
        return None
    cfg = mods[0].cfg
    if not getattr(cfg, "shared_from_path", ""):
        return None
    others = sorted({type(m).__name__ for m in (all_loras or ()) if not rl.is_routed_lokr(m)})
    if others:
        raise rl._err(f"routed_shared_from: the network also has {others} modules, which are not in the source file"
                      " and would train (set train_norm=False, no module_algo_map)",
                      f"routed_shared_from: 네트워크에 {others} 모듈도 있습니다. 원본 파일에 없고 학습됩니다"
                      "(train_norm=False, module_algo_map 없이)")
    src = SharedFromPlain(cfg.shared_from_path, cfg)
    n = src.load_into(mods)
    network.__dict__[rla.NETWORK_ATTR] = src
    log.info(f"{LABEL}: {n} shared tensors (LoKr factors, alpha excluded, and dora_scale) loaded and frozen in"
             f" {len(mods)} modules")
    return src
