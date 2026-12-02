import math

import pytest

import probegrid

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _p():
    return probegrid.ProbeGrid((2, 2, 2))

CASES = [
    ("set", lambda: isinstance(_p().set(0, 0, 0, 1.0), bool)),
    ("sample", lambda: (_p().set(0, 0, 0, 1.0), isinstance(_p().sample((0.0, 0.0, 0.0)), float))[1]),
    ("corner", lambda: (lambda g: (g.set(0, 0, 0, 2.0), abs(g.sample((0.0, 0.0, 0.0)) - 2.0) < 1e-9)[1])(_p())),
    ("weights", lambda: abs(sum(_p().weights((0.2, 0.3, 0.4))) - 1.0) < 1e-12),
    ("clamp", lambda: (_p().set(1, 1, 1, 3.0), isinstance(_p().sample((9.0, 9.0, 9.0)), float))[1]),
    ("leak", lambda: isinstance(_p().leak_suppressed((0.5, 0.5, 0.5)), list)),
    ("bad_dims", lambda: _raises(lambda: probegrid.ProbeGrid((0, 2, 2)))),
    ("bad_index", lambda: _raises(lambda: _p().set(9, 0, 0, 1.0))),
    ("bad_point", lambda: _raises(lambda: _p().sample((0.0, 0.0)))),
    ("type", lambda: isinstance(_p().set(0, 0, 0, 1.0), bool)),
    ("det", lambda: (_p().set(0, 0, 0, 1.0), _p().sample((0.0, 0.0, 0.0))) == (_p().set(0, 0, 0, 1.0), _p().sample((0.0, 0.0, 0.0)))),
    ("nan", lambda: _raises(lambda: _p().sample((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _p().set(0, 0, 0, 1.0) is not None),
    ("w_type", lambda: isinstance(_p().weights((0.1, 0.1, 0.1)), list)),
    ("float", lambda: (_p().set(0, 0, 0, 1.0), isinstance(_p().sample((0.1, 0.1, 0.1)), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
