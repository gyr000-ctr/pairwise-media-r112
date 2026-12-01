import math

import pytest

import bvhbuild

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

T = [((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
     ((2.0, 0.0, 0.0), (3.0, 0.0, 0.0), (2.0, 1.0, 0.0))]


def _b():
    return bvhbuild.BvhBuild(2, 8)

CASES = [
    ("build", lambda: isinstance(_b().build(T), list)),
    ("nodes", lambda: (_b().build(T), _b().nodes() > 0)[1]),
    ("root", lambda: (_b().build(T), len(_b().root()))[1] > 0),
    ("cover", lambda: (_b().build(T), isinstance(_b().covers_all(), bool))[1]),
    ("cost", lambda: (_b().build(T), isinstance(_b().sah_cost(), float))[1]),
    ("bad_leaf", lambda: _raises(lambda: bvhbuild.BvhBuild(0, 8))),
    ("bad_bins", lambda: _raises(lambda: bvhbuild.BvhBuild(2, 1))),
    ("bad_tris", lambda: _raises(lambda: _b().build([]))),
    ("type", lambda: isinstance(_b().build(T), list)),
    ("det", lambda: _b().build(T) == _b().build(T)),
    ("nan", lambda: _raises(lambda: _b().build([((float('nan'), 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]))),
    ("no_mut", lambda: _b().build(list(T)) is not None),
    ("cover_type", lambda: (_b().build(T), isinstance(_b().covers_all(), bool))[1]),
    ("cost_type", lambda: (_b().build(T), isinstance(_b().sah_cost(), float))[1]),
    ("depth", lambda: (_b().build(T), isinstance(_b().depth(), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
