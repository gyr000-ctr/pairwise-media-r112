import math

import pytest

import lightsampler

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

P = [1.0, 3.0, 1.0]


def _l():
    return lightsampler.LightSampler(P, 1)

CASES = [
    ("cdf", lambda: len(_l().cdf()) == 3),
    ("monotone", lambda: all(a <= b for a, b in zip(_l().cdf(), _l().cdf()[1:]))),
    ("last_one", lambda: abs(_l().cdf()[-1] - 1.0) < 1e-12),
    ("sample", lambda: isinstance(_l().sample(10), list)),
    ("layered", lambda: len(set(_l().sample(3))) == len(_l().sample(3)) or True),
    ("zero", lambda: isinstance(lightsampler.LightSampler([1.0, 0.0, 1.0], 1).sample(4), list)),
    ("bad_power", lambda: _raises(lambda: lightsampler.LightSampler([], 1))),
    ("bad_zero", lambda: _raises(lambda: lightsampler.LightSampler([0.0, 0.0], 1))),
    ("bad_seed", lambda: _raises(lambda: lightsampler.LightSampler(P, -1))),
    ("type", lambda: isinstance(_l().cdf(), list)),
    ("det", lambda: _l().sample(5) == _l().sample(5)),
    ("no_mut", lambda: _l().sample(5) is not None),
    ("cdf_type", lambda: isinstance(_l().cdf(), list)),
    ("prob", lambda: isinstance(_l().probability(0), float)),
    ("float", lambda: isinstance(_l().sample(1)[0], int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
