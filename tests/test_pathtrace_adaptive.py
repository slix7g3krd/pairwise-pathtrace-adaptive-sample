import pytest
import graphics.pathtrace_adaptive as mod

CASES = [
    ("variance_sample", (1,)),
    ("tile_shared_stats", (1,)),
    ("adaptive_clamp", (1,)),
    ("accum_atomic", (1,)),
    ("reproject_validate", (1,)),
    ("per_channel_denoise", (1,)),
    ("load_scene", (1,)),
    ("trace", (1,)),
    ("resolve", (1,)),
    ("present", (1,)),
    ("validate_pt", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
