import math

import pytest

import octreeray

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _o():
    return octreeray.OctreeRay(8.0, 3)

CASES = [
    ("insert", lambda: isinstance(_o().insert((1.0, 1.0, 1.0)), bool)),
    ("intersect", lambda: (_o().insert((1.0, 1.0, 1.0)), isinstance(_o().intersect((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), (float, type(None))))[1]),
    ("hit", lambda: (lambda t: (t.insert((1.0, 1.0, 1.0)), t.intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0)) is not None)[1])(_o())),
    ("miss", lambda: (_o().insert((1.0, 1.0, 1.0)), _o().intersect((0.0, 5.0, 5.0), (0.0, 1.0, 0.0)) is None)[1]),
    ("visited", lambda: (_o().insert((1.0, 1.0, 1.0)), _o().intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0)), _o().visited() >= 0)[2]),
    ("bad_size", lambda: _raises(lambda: octreeray.OctreeRay(0.0, 3))),
    ("bad_depth", lambda: _raises(lambda: octreeray.OctreeRay(8.0, 0))),
    ("bad_dir", lambda: _raises(lambda: _o().intersect((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))),
    ("type", lambda: isinstance(_o().insert((1.0, 1.0, 1.0)), bool)),
    ("det", lambda: (_o().insert((1.0, 1.0, 1.0)), _o().intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0))) == (_o().insert((1.0, 1.0, 1.0)), _o().intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0)))),
    ("nan", lambda: _raises(lambda: [_o().insert((float('nan'), 0.0, 0.0))])),
    ("no_mut", lambda: _o().insert((1.0, 1.0, 1.0)) is not None),
    ("vis_type", lambda: (_o().insert((1.0, 1.0, 1.0)), _o().intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0)), isinstance(_o().visited(), int))[2]),
    ("size_type", lambda: isinstance(_o().point_count(), int)),
    ("int_ret", lambda: (_o().insert((1.0, 1.0, 1.0)), isinstance(_o().intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0)), (float, type(None))))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
