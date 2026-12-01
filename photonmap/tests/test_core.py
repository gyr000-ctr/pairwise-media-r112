import math

import pytest

import photonmap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return photonmap.PhotonMap()

CASES = [
    ("insert", lambda: isinstance(_p().insert((0.0, 0.0, 0.0), 1.0), bool)),
    ("query", lambda: (_p().insert((0.0, 0.0, 0.0), 1.0), isinstance(_p().query((0.0, 0.0, 0.0), 1.0, 4), list))[1]),
    ("hit", lambda: (_p().insert((0.0, 0.0, 0.0), 1.0), len(_p().query((0.0, 0.0, 0.0), 1.0, 4)) == 1)[1]),
    ("empty", lambda: _p().query((0.0, 0.0, 0.0), 1.0, 4) == []),
    ("depth", lambda: (_p().insert((0.0, 0.0, 0.0), 1.0), isinstance(_p().depth(), int))[1]),
    ("bad_radius", lambda: _raises(lambda: _p().query((0.0, 0.0, 0.0), 0.0, 4))),
    ("bad_k", lambda: _raises(lambda: _p().query((0.0, 0.0, 0.0), 1.0, 0))),
    ("bad_point", lambda: _raises(lambda: _p().insert((0.0, 0.0), 1.0))),
    ("type", lambda: isinstance(_p().insert((0.0, 0.0, 0.0), 1.0), bool)),
    ("det", lambda: (_p().insert((0.0, 0.0, 0.0), 1.0), _p().query((0.0, 0.0, 0.0), 1.0, 4))[1] == (_p().insert((0.0, 0.0, 0.0), 1.0), _p().query((0.0, 0.0, 0.0), 1.0, 4))[1]),
    ("nan", lambda: _raises(lambda: _p().query((float('nan'), 0.0, 0.0), 1.0, 4))),
    ("no_mut", lambda: _p().insert((0.0, 0.0, 0.0), 1.0) is not None),
    ("depth_type", lambda: isinstance(_p().depth(), int)),
    ("size", lambda: isinstance(_p().size(), int)),
    ("list_type", lambda: _p().query((0.0, 0.0, 0.0), 1.0, 4) == []),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
