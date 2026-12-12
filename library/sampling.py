"""Compatibility re-export of sampling and forced-sampling helpers from ``library.train_util``.

All mutable forced-sampling state lives inside ``library.train_util`` so callers using either
``library.sampling`` or ``library.train_util`` observe the exact same active state.
"""

from library import train_util as _train_util
from library.train_util import (
    FORCED_PROMPT_ENUM_OFFSET,
    PROMPT_TE_OUTPUTS_FORMAT,
    PROMPT_TE_OUTPUTS_VERSION,
    _saved_sample_collectors,
    build_forced_prompts,
    collect_saved_samples,
    force_sample_prompts,
    get_sample_prompts,
    has_sample_prompts,
    is_reserved_prompt,
    line_to_prompt_dict,
    load_prompt_te_outputs,
    load_prompts,
    notify_sample_saved,
    sample_image_inference,
    sample_images_check,
    sample_images_common,
    save_prompt_te_outputs,
    should_sample_images,
    verify_forced_prompts_are_cached,
    verify_prompt_te_outputs,
)


def __getattr__(name: str):
    if name == "_forced_prompts":
        return _train_util._forced_prompts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "FORCED_PROMPT_ENUM_OFFSET",
    "PROMPT_TE_OUTPUTS_FORMAT",
    "PROMPT_TE_OUTPUTS_VERSION",
    "build_forced_prompts",
    "collect_saved_samples",
    "force_sample_prompts",
    "get_sample_prompts",
    "has_sample_prompts",
    "is_reserved_prompt",
    "line_to_prompt_dict",
    "load_prompt_te_outputs",
    "load_prompts",
    "notify_sample_saved",
    "sample_image_inference",
    "sample_images_check",
    "sample_images_common",
    "save_prompt_te_outputs",
    "should_sample_images",
    "verify_forced_prompts_are_cached",
    "verify_prompt_te_outputs",
]
