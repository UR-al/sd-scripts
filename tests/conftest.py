"""Keep process-wide LyCORIS test patches local to the test module that requested them."""
import sys

import pytest


@pytest.fixture(scope="module", autouse=True)
def isolate_lycoris_patches():
    # Several suites import Routed LoKr's _env fixture, while MOSS compares
    # the unwrapped fast forward with stock LyCORIS. Leave an existing patch
    # alone and avoid importing the optional package for unrelated tests.
    name = "library.lycoris_algo_fixes"
    fixes = sys.modules.get(name)
    active = bool(fixes and fixes.patched_targets())
    yield
    fixes = sys.modules.get(name)
    if not active and fixes and fixes.patched_targets():
        fixes._revert_module_patches()
