# Routed-LoKr append mode (network_args `routed_parent=<routed-lokr .safetensors>`, user 2026-11-29: "train the shared
# branch thin once, freeze it, then only add artist experts; adding one must not change the others").
#
# routed_triggers lists only the NEW triggers. The run's trigger list is parent triggers + new triggers, so expert ids
# are the final file's ids (parent 0..P-1 keep theirs, new P..K-1). Structure (shared/expert LoKr shapes, DoRA mode,
# axis, artist, strip_trigger) is the parent's; an explicit network_arg that disagrees is refused.
#
# In memory the parent experts are ParentExpertStub (no tensors: 60 parent experts cost no VRAM). The shared branch,
# m_S (dora_scale) and the parent rows of expert_dora_delta are loaded from the parent and frozen (requires_grad False,
# re-applied after every requires_grad_(True) of the LyCORIS preparation). Only the new experts and their DoRA rows
# reach the optimizer.
#
# Integrity: the SHA-256 of every parent tensor is recorded at start. After the first backward and at every save the
# frozen tensors in memory must equal the parent's exactly (and have no gradient). A save copies every parent tensor
# byte-exact (no re-cast to the save precision), appends the new experts and DoRA rows, checks that the parent file did
# not change since the start, and re-reads the written file before it replaces the target.

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn

from library import routed_lokr as rl
from library.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

PARENT_METADATA_KEY = "ss_routed_parent"
FROZEN_ATTR = "_routed_frozen"
NETWORK_ATTR = "_routed_parent"

_EXPERT_KEY = re.compile(r"^(?P<prefix>[^.]+)\.experts\.(?P<e>\d+)\.(?P<rest>.+)$")


# ======================================================================================================================
# parent metadata & config
# ======================================================================================================================


def read_routed_metadata(path: str) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """(file metadata, parsed ss_routed_lokr) of a routed-lokr .safetensors file. Raises bilingual ValueError."""
    p = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(p):
        raise rl._err(f"routed_parent={path!r}: file not found", f"routed_parent={path!r}: 파일이 없습니다")
    if os.path.splitext(p)[1].lower() != ".safetensors":
        raise rl._err(f"routed_parent={path!r}: must be a .safetensors file",
                      f"routed_parent={path!r}: .safetensors 파일이어야 합니다")
    from safetensors import safe_open

    with safe_open(p, framework="pt", device="cpu") as f:
        md = dict(f.metadata() or {})
    raw = md.get(rl.METADATA_CONFIG_KEY)
    if not raw:
        raise rl._err(f"routed_parent={path!r} is not a routed-lokr file (no {rl.METADATA_CONFIG_KEY} metadata)",
                      f"routed_parent={path!r} 는 routed-lokr 파일이 아닙니다({rl.METADATA_CONFIG_KEY} 메타데이터 없음)")
    try:
        rc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise rl._err(f"routed_parent={path!r}: unreadable {rl.METADATA_CONFIG_KEY}: {exc}",
                      f"routed_parent={path!r}: {rl.METADATA_CONFIG_KEY} 를 읽을 수 없습니다") from None
    if rc.get("version") != rl.FORMAT_VERSION:
        raise rl._err(f"routed_parent={path!r}: format version {rc.get('version')!r}, expected {rl.FORMAT_VERSION}",
                      f"routed_parent={path!r}: 형식 버전 {rc.get('version')!r} (필요 {rl.FORMAT_VERSION})")
    if rc.get("packed"):
        raise rl._err(f"routed_parent={path!r} is a packed file (tools/routed_lokr_pack.py): its shared branch is zero, "
                      "not a trained parent; append on top of a routed file the trainer wrote",
                      f"routed_parent={path!r} 는 따로 구운 LoRA 를 묶은 파일(tools/routed_lokr_pack.py)이라 공통이 0 이고 "
                      "학습된 부모가 아닙니다; 학습기로 학습한 routed 파일 위에 추가하세요")
    triggers = rc.get("triggers")
    if not isinstance(triggers, list) or not triggers or not all(isinstance(t, str) and t for t in triggers):
        raise rl._err(f"routed_parent={path!r}: no trigger list in the metadata",
                      f"routed_parent={path!r}: 메타데이터에 트리거 목록이 없습니다")
    return md, rc


def _parent_labels(rc: Dict[str, Any]) -> Tuple[str, ...]:
    knots = rc.get("knots") or []
    by_expert = {int(k.get("expert", -1)): str(k.get("label", "")) for k in knots if isinstance(k, dict)}
    return tuple(by_expert.get(i) or f"expert_{i}" for i in range(len(rc["triggers"])))


def _configured_alpha(path: str, branch: str) -> Optional[float]:
    """The alpha the parent was configured with for `branch` ("shared" or "expert"), read from a module where that
    branch is low-rank (its stored .alpha is the configured value). None when the branch is full in every module
    (SharedLokrBranch stores alpha = dim there and never uses it: scale 1)."""
    from safetensors import safe_open

    tag = ".shared." if branch == "shared" else ".experts.0."
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if tag not in k:
                continue
            stem = k[: k.index(tag) + len(tag)]
            low_rank = any(f"{stem}{s}" in keys for s in ("lokr_w1_a", "lokr_w2_a", "lora_up.weight"))
            if low_rank and f"{stem}alpha" in keys:
                return float(f.get_tensor(f"{stem}alpha").float())
    return None


def _parent_structure(rc: Dict[str, Any], path: str) -> Tuple[Dict[str, Any], set]:
    """(RoutedLokrConfig fields the parent file fixes, fields whose value has no effect in the parent)."""
    try:
        sh = rc["shared"]
        ex = rc["expert"]
        dora_mode = str(rc.get("dora_mode", "none"))
        out: Dict[str, Any] = {
            "axis": str(rc.get("axis", "era")),
            "artist": str(rc.get("artist", "") or ""),
            "strip_trigger": bool(rc.get("strip_trigger", True)),
            "shared_factor": int(sh["factor"]),
            "shared_full_matrix": bool(sh["full_matrix"]),
            "shared_decompose_both": bool(sh["decompose_both"]),
            "shared_dim": int(sh["dim"]),
            "shared_alpha": float(sh["alpha"]),
            "expert_algo": str(ex["algo"]),
            "expert_dim": int(ex["dim"]),
            "expert_alpha": float(ex["alpha"]),
            "dora": dora_mode != "none",
        }
        if out["expert_algo"] == "lokr":
            out["expert_factor"] = int(ex["factor"])
            out["expert_full_matrix"] = bool(ex["full_matrix"])
            out["expert_decompose_both"] = bool(ex["decompose_both"])
        if dora_mode != "none":
            out["dora_mode"] = dora_mode
    except (KeyError, TypeError, ValueError) as exc:
        raise rl._err(f"routed_parent={path!r}: incomplete {rl.METADATA_CONFIG_KEY} ({exc!r})",
                      f"routed_parent={path!r}: {rl.METADATA_CONFIG_KEY} 가 불완전합니다") from None
    if out.get("dora_mode", "per_expert") not in ("per_expert", "shared") or out["expert_algo"] not in ("lokr", "lora"):
        raise rl._err(f"routed_parent={path!r}: unsupported dora_mode/expert algo in the metadata",
                      f"routed_parent={path!r}: 메타데이터의 dora_mode/전문가 algo 를 지원하지 않습니다")
    # The metadata alpha is the first module's stored .alpha: for a branch that is full there (full_matrix, or a
    # lora_dim large enough for that layer) it is the dim, not the configured alpha. Read the configured one.
    free = set()
    for branch, field in (("shared", "shared_alpha"), ("expert", "expert_alpha")):
        alpha = _configured_alpha(path, branch)
        if alpha is None:
            free.add(field)  # full everywhere: alpha has no effect
        else:
            out[field] = alpha
    return out, free


# cfg field -> network_args keys that set it explicitly (parse_config's own fallbacks included)
_EXPLICIT_KEYS: Dict[str, Tuple[str, ...]] = {
    "axis": ("routed_axis",),
    "artist": ("routed_artist",),
    "strip_trigger": ("routed_strip_trigger",),
    "shared_factor": ("shared_factor",),
    "shared_full_matrix": ("shared_full_matrix",),
    "shared_decompose_both": ("shared_decompose_both",),
    "shared_dim": ("shared_dim",),
    "shared_alpha": ("shared_alpha",),
    "expert_algo": ("expert_algo",),
    "expert_factor": ("expert_factor",),
    "expert_full_matrix": ("expert_full_matrix",),
    "expert_decompose_both": ("expert_decompose_both",),
    "expert_dim": ("expert_dim",),
    "expert_alpha": ("expert_alpha",),
    "dora": ("dora_wd",),
    "dora_mode": ("dora_mode",),
}


def _explicit(kw: dict, field: str) -> bool:
    for key in _EXPLICIT_KEYS[field]:
        if key not in kw or kw[key] is None:
            continue
        if field == "artist":
            return True  # routed_artist= (empty) explicitly means "no shared artist token"
        if isinstance(kw[key], str) and kw[key].strip().lower() in ("", "none"):
            continue
        return True
    return False


def merge_parent_config(kw: dict, values: Dict[str, Any], parent_path: str, labels_given: bool) -> Dict[str, Any]:
    """RoutedLokrConfig fields for an append run: parent triggers + values['triggers'] (the new ones), the parent's
    structure (explicit disagreeing network_args are refused), unmatched_policy 'error'."""
    _, rc = read_routed_metadata(parent_path)
    parent_triggers = tuple(str(t) for t in rc["triggers"])
    structure, free = _parent_structure(rc, parent_path)
    out = dict(values)

    conflicts = []
    for field, pval in structure.items():
        if _explicit(kw, field):
            own = values[field]
            if field in free:
                pass  # alpha of a branch that is full in every parent module: no effect (scale 1)
            elif isinstance(pval, float) or isinstance(own, float):
                if float(own) != float(pval):
                    conflicts.append(f"{field}={own!r} (parent {pval!r})")
            elif own != pval:
                conflicts.append(f"{field}={own!r} (parent {pval!r})")
        out[field] = pval
    for generic_key, field in (
        ("factor", "shared_factor"),
        ("full_matrix", "shared_full_matrix"),
        ("decompose_both", "shared_decompose_both"),
    ):
        if (
            generic_key in kw
            and not _explicit(kw, field)
            and field in structure
            and values.get(field) != structure[field]
        ):
            rl.logger.info(
                f"routed_parent: ignoring generic {generic_key}={kw[generic_key]!r} in favor of parent's frozen"
                f" {field}={structure[field]!r} / 부모의 동결 {field}={structure[field]!r} 를 그대로 유지하고 일반"
                f" {generic_key}={kw[generic_key]!r} 는 무시합니다"
            )
    if conflicts:
        raise rl._err(
            f"network_args disagree with routed_parent {parent_path!r}: {', '.join(conflicts)}; the new experts must have"
            " the parent's structure (remove these arguments or use the parent's values)",
            f"network_args 가 부모 파일과 다릅니다: {', '.join(conflicts)}. 새 전문가는 부모와 같은 구조여야 합니다"
            "(이 인자를 빼거나 부모 값으로 맞추세요)",
        )
    unmatched = str(kw.get("routed_unmatched", kw.get("unmatched_policy", "error")) or "error").strip().lower()
    if unmatched not in ("error", "skip"):
        raise rl._err("routed_unmatched=shared_only is not supported with routed_parent (the shared branch is frozen,"
                      " shared-only images would train nothing); use error or skip",
                      "routed_parent 에서는 routed_unmatched=shared_only 를 쓸 수 없습니다(공통이 얼려 있어 공통만 가는"
                      " 그림은 아무것도 학습하지 않음). error 또는 skip 을 쓰세요")
    out["unmatched_policy"] = unmatched

    new_triggers = tuple(values["triggers"])
    dup = [t for t in new_triggers if t in parent_triggers]
    if dup:
        raise rl._err(f"routed_triggers {dup} are already in routed_parent {parent_path!r} (its experts are frozen)",
                      f"routed_triggers {dup} 는 이미 부모 파일에 있습니다(부모 전문가는 얼려 있음)")
    p = len(parent_triggers)
    new_labels = tuple(values["labels"]) if labels_given else tuple(f"expert_{p + i}" for i in range(len(new_triggers)))
    out["triggers"] = parent_triggers + new_triggers
    out["labels"] = _parent_labels(rc) + new_labels
    out["parent_path"] = os.path.abspath(os.path.expanduser(parent_path))
    out["frozen_experts"] = p
    return out


# ======================================================================================================================
# hashing
# ======================================================================================================================


def tensor_sha256(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's dtype, shape and raw bytes (CPU, row-major)."""
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{t.dtype}|{tuple(t.shape)}|".encode("utf-8"))
    if t.numel():
        h.update(t.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def file_sha256(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _equal_exact(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Exact value equality across dtypes (fp16/bf16/fp32 values compare exactly in fp64)."""
    a = a.detach().cpu()
    b = b.detach().cpu()
    return tuple(a.shape) == tuple(b.shape) and torch.equal(a.to(torch.float64), b.to(torch.float64))


# ======================================================================================================================
# parent file
# ======================================================================================================================


class RoutedParent:
    """The frozen parent file of an append run (records each tensor's SHA-256 at start)."""

    def __init__(self, path: str, cfg: "rl.RoutedLokrConfig"):
        from safetensors import safe_open

        self.path = os.path.abspath(path)
        self.cfg = cfg
        self.k_old = int(cfg.frozen_experts)
        self.metadata, self.routed = read_routed_metadata(self.path)
        if tuple(self.routed["triggers"]) != tuple(cfg.triggers[: self.k_old]) or len(self.routed["triggers"]) != self.k_old:
            raise rl._err(f"routed_parent {self.path!r} changed after the configuration was read (triggers differ)",
                          f"설정을 읽은 뒤 부모 파일 {self.path!r} 이 바뀌었습니다(트리거가 다름)")
        self.records: Dict[str, Tuple[str, Tuple[int, ...], str]] = {}
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                self.records[key] = (str(t.dtype), tuple(t.shape), tensor_sha256(t))
        self.file_sha256 = file_sha256(self.path)
        self.prefixes = sorted({k.split(".", 1)[0] for k in self.records})
        logger.info(
            f"routed-lokr append: parent {self.path} ({len(self.records)} tensors, {self.k_old} experts"
            f" {list(self.routed['triggers'])}, sha256 {self.file_sha256[:12]}); new experts"
            f" {list(cfg.triggers[self.k_old:])} train on top of its frozen shared branch"
        )

    # ------------------------------------------------------------------------------------------------- reading

    def _get(self, f, key: str) -> torch.Tensor:
        t = f.get_tensor(key)
        rec = self.records.get(key)
        if rec is None or tensor_sha256(t) != rec[2]:
            raise rl._err(f"routed_parent {self.path!r} changed during the run ({key})",
                          f"학습 중에 부모 파일 {self.path!r} 이 바뀌었습니다({key})")
        return t

    def _module_keys(self, prefix: str) -> List[str]:
        return [k for k in self.records if k.split(".", 1)[0] == prefix]

    # ------------------------------------------------------------------------------------------------- loading

    @torch.no_grad()
    def load_into(self, mods: Sequence[nn.Module]) -> int:
        """Copy the parent's shared branch, m_S and parent DoRA rows into `mods`, check the parent's experts have the
        new experts' structure, and freeze those tensors. Returns the number of frozen tensors."""
        from safetensors import safe_open

        by_name = {m.lora_name: m for m in mods}
        missing = sorted(set(by_name) - set(self.prefixes))
        extra = sorted(set(self.prefixes) - set(by_name))
        if missing or extra:
            raise rl._err(
                f"routed_parent {self.path!r} adapts other layers than this network: {len(missing)} missing"
                f" (e.g. {missing[:3]}), {len(extra)} extra (e.g. {extra[:3]}); use the parent's preset/target modules",
                f"부모 파일과 이 네트워크의 대상 레이어가 다릅니다: 없음 {len(missing)}개(예: {missing[:3]}),"
                f" 남음 {len(extra)}개(예: {extra[:3]}). 부모와 같은 preset/대상 모듈을 쓰세요",
            )
        k_old, frozen = self.k_old, 0
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for name, m in by_name.items():
                keys = self._module_keys(name)
                shared = {k[len(name) + len(".shared."):]: self._get(f, k) for k in keys if k.startswith(f"{name}.shared.")}
                try:
                    m.shared.load_state_dict(shared, strict=True)
                except RuntimeError as exc:
                    raise rl._err(f"{name}: the parent's shared branch does not fit this network: {exc}",
                                  f"{name}: 부모의 공통 가지가 이 네트워크와 맞지 않습니다") from None
                known = {f"{name}.shared.{s}" for s in shared}
                if m.dora_scale is not None:
                    key = f"{name}.dora_scale"
                    if key not in self.records:
                        raise rl._err(f"{name}: the parent has no {key} (DoRA)", f"{name}: 부모에 {key} 가 없습니다")
                    t = self._get(f, key)
                    if tuple(t.shape) != tuple(m.dora_scale.shape):
                        raise rl._err(f"{key}: shape {tuple(t.shape)} != {tuple(m.dora_scale.shape)}",
                                      f"{key}: 모양이 다릅니다")
                    m.dora_scale.copy_(t.to(m.dora_scale.dtype))
                    known.add(key)
                if m.expert_dora_delta is not None:
                    key = f"{name}.expert_dora_delta"
                    want = (k_old, int(m.out_dim), 1)
                    t = self._get(f, key) if key in self.records else None
                    if t is None or tuple(t.shape) != want:
                        raise rl._err(f"{key}: expected {want} in the parent, got {None if t is None else tuple(t.shape)}",
                                      f"{key}: 부모에서 {want} 모양이어야 합니다")
                    for e in range(k_old):
                        m.expert_dora_delta[e].copy_(t[e].to(m.expert_dora_delta[e].dtype))
                    known.add(key)
                # parent experts: exactly 0..k_old-1, each with the new experts' tensor names and shapes
                want_expert = {s: tuple(v.shape) for s, v in m.experts[k_old].state_dict().items()}
                got: Dict[int, Dict[str, Tuple[int, ...]]] = {}
                for k in keys:
                    mt = _EXPERT_KEY.match(k)
                    if mt:
                        got.setdefault(int(mt.group("e")), {})[mt.group("rest")] = self.records[k][1]
                        known.add(k)
                if sorted(got) != list(range(k_old)) or any(got[e] != want_expert for e in range(k_old)):
                    bad = [e for e in sorted(got) if e >= k_old or got.get(e) != want_expert] or sorted(
                        set(range(k_old)) - set(got))
                    raise rl._err(
                        f"{name}: the parent's experts {bad} do not have the new experts' structure {want_expert}",
                        f"{name}: 부모 전문가 {bad} 의 구조가 새 전문가({want_expert})와 다릅니다",
                    )
                if k_old and f"{name}.experts.0.alpha" in self.records:
                    # same strength rule as the parent's experts in this layer (alpha / dim, or 1 when full)
                    pa = float(self._get(f, f"{name}.experts.0.alpha").float())
                    na = float(m.experts[k_old].alpha.float())
                    if pa != na:
                        raise rl._err(f"{name}: new expert alpha {na:g} != parent expert alpha {pa:g}",
                                      f"{name}: 새 전문가 alpha {na:g} 가 부모 전문가 alpha {pa:g} 와 다릅니다")
                unknown = sorted(set(keys) - known)
                if unknown:
                    raise rl._err(f"{name}: unknown tensors in the parent {unknown[:3]}",
                                  f"{name}: 부모에 알 수 없는 텐서가 있습니다 {unknown[:3]}")
                for p in frozen_params(m, k_old):
                    setattr(p, FROZEN_ATTR, True)
                    p.requires_grad_(False)
                    frozen += 1
        return frozen

    # ------------------------------------------------------------------------------------------------- checks

    def verify_network(self, mods: Sequence[nn.Module], where: str) -> None:
        """Frozen tensors in memory equal the parent's exactly and have no gradient; parent experts are placeholders."""
        from safetensors import safe_open

        problems: List[str] = []
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for m in mods:
                for e in range(self.k_old):
                    if not rl.is_parent_stub(m.experts[e]) or any(True for _ in m.experts[e].parameters()):
                        problems.append(f"{m.lora_name}.experts.{e} is not a parameter-free placeholder")
                for pname, p in _named_frozen(m, self.k_old):
                    if p.requires_grad or p.grad is not None:
                        problems.append(f"{pname}: requires_grad={p.requires_grad}, grad={'set' if p.grad is not None else None}")
                native = m.state_dict()
                for k in self._module_keys(m.lora_name):
                    if _EXPERT_KEY.match(k):
                        continue
                    suffix = k[len(m.lora_name) + 1:]
                    cur = native.get(suffix)
                    ref = self._get(f, k)
                    if cur is None:
                        problems.append(f"{k}: missing in the network")
                    elif suffix == "expert_dora_delta":
                        if cur.shape[0] < self.k_old or not _equal_exact(cur[: self.k_old], ref):
                            problems.append(f"{k}: parent rows changed")
                    elif not _equal_exact(cur, ref):
                        problems.append(f"{k}: changed")
                if len(problems) >= 10:
                    break
        if problems:
            raise RuntimeError(
                f"routed-lokr append ({where}): frozen parent tensors were modified or got gradients: {problems[:10]}"
                f" / routed-lokr 추가 학습({where}): 얼린 부모 텐서가 바뀌었거나 gradient 가 생겼습니다"
            )

    # ------------------------------------------------------------------------------------------------- saving

    def lineage_json(self) -> str:
        prev: List[Any] = []
        raw = self.metadata.get(PARENT_METADATA_KEY)
        if raw:
            try:
                prev = list(json.loads(raw).get("lineage") or [])
            except (json.JSONDecodeError, AttributeError, TypeError):
                prev = []
        entry = {"file": os.path.basename(self.path), "sha256": self.file_sha256, "experts": self.k_old}
        return json.dumps(
            {**entry, "triggers": list(self.routed["triggers"]), "lineage": prev + [entry]},
            ensure_ascii=False, separators=(",", ":"),
        )

    run_base_sha256: str = ""

    def check_base(self, base_sha256: str, at_start: bool = False, log=None) -> None:
        mine = str(self.routed.get("base_sha256") or "")
        if mine and base_sha256 and mine != base_sha256:
            raise rl._err(f"routed_parent {self.path!r} was trained on another base model (sha256 {mine[:12]} !="
                          f" {base_sha256[:12]})", f"부모 파일의 베이스 모델이 다릅니다({mine[:12]} != {base_sha256[:12]})")
        if at_start:
            self.run_base_sha256 = str(base_sha256 or "")
            if log is not None:
                if mine and base_sha256:
                    log.info(f"routed-lokr append: base model matches the parent (sha256 {mine[:12]})")
                else:
                    log.warning("routed-lokr append: the base model could not be compared with the parent"
                                f" (parent {mine[:12] or 'none'}, this run {base_sha256[:12] or 'none'})")

    def merge_for_save(
        self,
        mods: Sequence[nn.Module],
        converted: Dict[str, torch.Tensor],
        cast: Callable[[str, torch.Tensor], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """The append file: every parent tensor byte-exact, the new experts (and new DoRA rows) cast by `cast`.
        `converted` is the network's state (fp32 masters); its frozen tensors must equal the parent's."""
        from safetensors import safe_open

        self.verify_grads(mods, "save")
        k_full = int(self.cfg.num_experts)
        out: Dict[str, torch.Tensor] = {}
        with safe_open(self.path, framework="pt", device="cpu") as f:
            for key in self.records:
                ref = self._get(f, key)
                if _EXPERT_KEY.match(key):
                    out[key] = ref
                    continue
                cur = converted.get(key)
                if cur is None:
                    raise RuntimeError(f"routed-lokr append save: {key} missing in the network"
                                       f" / 저장: 네트워크에 {key} 가 없습니다")
                if key.endswith(".expert_dora_delta"):
                    if cur.shape[0] != k_full or not _equal_exact(cur[: self.k_old], ref):
                        raise RuntimeError(f"routed-lokr append save: {key} parent rows changed"
                                           f" / 저장: {key} 의 부모 행이 바뀌었습니다")
                    out[key] = torch.cat([ref, cur[self.k_old:].detach().cpu().to(ref.dtype)], dim=0).contiguous()
                else:
                    if not _equal_exact(cur, ref):
                        raise RuntimeError(f"routed-lokr append save: frozen {key} changed"
                                           f" / 저장: 얼린 {key} 가 바뀌었습니다")
                    out[key] = ref
        new_keys = 0
        for key, value in converted.items():
            if key in out:
                continue
            mt = _EXPERT_KEY.match(key)
            if not mt or int(mt.group("e")) < self.k_old or int(mt.group("e")) >= k_full:
                raise RuntimeError(f"routed-lokr append save: unexpected tensor {key} / 저장: 예상 밖 텐서 {key}")
            out[key] = cast(key, value)
            new_keys += 1
        expected_new = sum(
            len(m.experts[e].state_dict()) for m in mods for e in range(self.k_old, k_full)
        )
        if new_keys != expected_new:
            raise RuntimeError(f"routed-lokr append save: {new_keys} new expert tensors, expected {expected_new}"
                               f" / 저장: 새 전문가 텐서 {new_keys}개(필요 {expected_new}개)")
        return out

    def verify_grads(self, mods: Sequence[nn.Module], where: str) -> None:
        bad = [n for m in mods for n, p in _named_frozen(m, self.k_old) if p.requires_grad or p.grad is not None]
        if bad:
            raise RuntimeError(f"routed-lokr append ({where}): frozen parent tensors are trainable or have gradients:"
                               f" {bad[:5]} / 얼린 부모 텐서가 학습 대상이거나 gradient 가 있습니다")

    def verify_saved(self, path: str, expected: Dict[str, torch.Tensor]) -> None:
        """Re-read the written file: same key set, parent tensors byte-exact, parent DoRA rows unchanged, metadata
        triggers = this run's full list."""
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if keys != set(expected):
                raise RuntimeError(f"routed-lokr append save: written keys differ ({len(keys)} vs {len(expected)})"
                                   f" / 저장한 파일의 키가 다릅니다")
            with safe_open(self.path, framework="pt", device="cpu") as pf:
                for key, (_, _, sha) in self.records.items():
                    t = f.get_tensor(key)
                    if key.endswith(".expert_dora_delta"):
                        ref = self._get(pf, key)
                        ok = t.dtype == ref.dtype and _equal_exact(t[: self.k_old], ref)
                    else:
                        ok = tensor_sha256(t) == sha
                    if not ok:
                        raise RuntimeError(f"routed-lokr append save: {key} differs from the parent in the written file"
                                           f" / 저장한 파일의 {key} 가 부모와 다릅니다")
            rc = json.loads((f.metadata() or {}).get(rl.METADATA_CONFIG_KEY, "{}"))
            if list(rc.get("triggers") or []) != list(self.cfg.triggers):
                raise RuntimeError("routed-lokr append save: metadata triggers differ / 저장한 메타데이터의 트리거가 다릅니다")


# ======================================================================================================================
# frozen-parameter helpers
# ======================================================================================================================


def _named_frozen(m: nn.Module, k_old: int) -> Iterable[Tuple[str, nn.Parameter]]:
    for n, p in m.shared.named_parameters():
        yield f"{m.lora_name}.shared.{n}", p
    if getattr(m, "dora_scale", None) is not None:
        yield f"{m.lora_name}.dora_scale", m.dora_scale
    deltas = getattr(m, "expert_dora_delta", None)
    if deltas is not None:
        for e in range(min(k_old, len(deltas))):
            yield f"{m.lora_name}.expert_dora_delta.{e}", deltas[e]


def frozen_params(m: nn.Module, k_old: int) -> List[nn.Parameter]:
    return [p for _, p in _named_frozen(m, k_old)]


def refreeze(mods: Sequence[nn.Module]) -> int:
    """Re-apply requires_grad False to the frozen parent tensors (after a requires_grad_(True)). Returns how many."""
    n = 0
    for m in mods:
        for p in m.parameters():
            if getattr(p, FROZEN_ATTR, False) and p.requires_grad:
                p.requires_grad_(False)
                n += 1
    return n


def get_parent(network) -> Optional[RoutedParent]:
    return network.__dict__.get(NETWORK_ATTR) if network is not None else None


def attach(network, mods: Sequence[nn.Module], log=logger, all_loras: Optional[Sequence[nn.Module]] = None
           ) -> Optional[RoutedParent]:
    """Load and freeze the parent of an append run (no-op without routed_parent)."""
    if not mods:
        return None
    cfg = mods[0].cfg
    if not cfg.parent_path:
        return None
    others = sorted({type(m).__name__ for m in (all_loras or ()) if not rl.is_routed_lokr(m)})
    if others:
        # e.g. train_norm=True / module_algo_map: they would train and change every artist, and are not in the parent
        raise rl._err(f"routed_parent: the network also has {others} modules; an append run may only add experts"
                      " (set train_norm=False, no module_algo_map)",
                      f"routed_parent: 네트워크에 {others} 모듈도 있습니다. 추가 학습은 전문가만 더할 수 있습니다"
                      "(train_norm=False, module_algo_map 없이)")
    parent = RoutedParent(cfg.parent_path, cfg)
    n = parent.load_into(mods)
    network.__dict__[NETWORK_ATTR] = parent
    log.info(f"routed-lokr append: {n} parent tensors loaded and frozen in {len(mods)} modules")
    return parent


def check_after_first_backward(network, mods: Sequence[nn.Module], log=logger) -> None:
    parent = get_parent(network)
    if parent is None:
        return
    parent.verify_network(mods, "first backward")
    k_full = int(parent.cfg.num_experts)
    new = [p for m in mods for e in range(parent.k_old, k_full) for p in m.experts[e].parameters()]
    with_grad = sum(1 for p in new if p.grad is not None)
    log.info(f"{getattr(parent, 'label', 'routed-lokr append')}: first backward ok - frozen tensors unchanged with no"
             f" gradient; {with_grad}/{len(new)} trained expert tensors have gradients")


def frozen_sample_prompts(prompts: Sequence[Dict[str, Any]], cfg: "rl.RoutedLokrConfig", path: str) -> List[str]:
    """Sample prompts routed to a frozen parent expert (append runs cannot render those)."""
    bad = []
    for i, pd in enumerate(prompts):
        text = str(pd.get("prompt", "") or "")
        try:
            eid, _ = rl.parse_caption_trigger(text, cfg, path=f"{path} #{i + 1}", allow_unmatched=True)
        except ValueError as exc:
            bad.append(str(exc))
            continue
        if cfg.is_frozen_expert(eid):
            bad.append(f"#{i + 1} {cfg.triggers[eid]!r}: {text[:60]}")
    return bad
