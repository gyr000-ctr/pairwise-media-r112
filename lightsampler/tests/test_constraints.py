"""lightsampler 题面全约束的验收测试（标准库 + pytest）。

覆盖：
- 别名表 O(1) 采样；采样分布与解析概率逐项一致（卡方检验）；
- CDF 与别名表概率自洽（差 <= 1e-12）；
- 分层抽样每层恰好一个样本（元数据可测）；
- 零功率光源永不选中；
- 残差重采样只重建受影响桶（桶数可测且少于全量），更新后分布仍正确；
- 10 万次采样 <= 500 ms；
- 非法功率（全 0 / 空 / 负 / NaN）与非法层数抛可区分的异常类型。
"""

import math
import random
import time

import pytest

import lightsampler
from lightsampler import (
    LightSampler,
    InvalidPowerError,
    InvalidLayersError,
    InvalidSeedError,
    LightSamplerError,
    chi_square_statistic,
)

P = [1.0, 3.0, 1.0]


_CHI2_CRIT_001 = {
    1: 6.635, 2: 9.210, 3: 11.345, 4: 13.277, 5: 15.086,
    6: 16.812, 7: 18.475, 8: 20.090, 9: 21.666, 10: 23.209,
    11: 24.725, 12: 26.217, 13: 27.688, 14: 29.141, 15: 30.578,
}
_Z_001 = 2.326347874


def _chi2_critical_001(df):
    if df in _CHI2_CRIT_001:
        return _CHI2_CRIT_001[df]
    wh = df * (1.0 - 2.0 / (9.0 * df)
               + _Z_001 * math.sqrt(2.0 / (9.0 * df))) ** 3
    return wh * 1.02


def _chi2_against_analytic(sampler, n, seed_runs=1):
    powers = sampler.power
    expected = [sampler.probability(i) for i in range(len(powers))]
    samples = sampler.sample(n)
    counts = [0] * len(powers)
    for idx in samples:
        counts[idx] += 1
    for i, p in enumerate(powers):
        if p == 0.0:
            assert counts[i] == 0, "零功率光源被选中: index=%d count=%d" % (i, counts[i])
    obs = [counts[i] for i in range(len(powers)) if expected[i] > 0.0]
    exp = [n * expected[i] for i in range(len(powers)) if expected[i] > 0.0]
    df = len(obs) - 1
    stat = chi_square_statistic(obs, exp)
    return stat, df, counts


def test_cdf_contract():
    s = LightSampler(P, 1)
    cdf = s.cdf()
    assert isinstance(cdf, list)
    assert len(cdf) == len(P)
    assert all(a <= b for a, b in zip(cdf, cdf[1:]))
    assert abs(cdf[-1] - 1.0) < 1e-12
    assert max(abs(a - b) for a, b in zip(cdf, [0.2, 0.8, 1.0])) < 1e-12
    assert isinstance(s.probability(0), float)
    assert abs(s.probability(1) - 0.6) < 1e-15


def test_deterministic_same_seed():
    assert LightSampler(P, 1).sample(50) == LightSampler(P, 1).sample(50)
    assert LightSampler(P, 2026).sample_stratified(17) == \
        LightSampler(P, 2026).sample_stratified(17)


def test_sample_returns_int_list():
    out = LightSampler(P, 1).sample(100)
    assert isinstance(out, list) and len(out) == 100
    assert all(type(x) is int for x in out)


@pytest.mark.parametrize("powers", [
    [1.0, 3.0, 1.0],
    [1.0, 0.0, 1.0, 2.0, 0.0],
    [0.0, 0.0, 5.0],
    [0.25, 0.25, 0.25, 0.25],
    [1e-9, 1.0, 1e9, 0.0, 0.5],
    [0.1, 0.2, 0.3, 0.4, 0.0, 0.0],
])
def test_cdf_alias_self_consistency(powers):
    s = LightSampler(powers, seed=1234)
    cdf = s.cdf()
    table = s.alias_table()
    alias, cutoff = table
    assert len(alias) == len(powers) == len(cutoff)
    marginals = table.marginals()
    assert abs(sum(marginals) - 1.0) < 1e-12
    alias_cdf = []
    acc = 0.0
    for m in marginals:
        acc += m
        alias_cdf.append(acc)
    alias_cdf[-1] = 1.0
    assert max(abs(a - b) for a, b in zip(cdf, alias_cdf)) <= 1e-12
    assert max(abs(a - b) for a, b in zip(s.probabilities(), marginals)) <= 1e-12
    assert s.alias_consistency_error() <= 1e-12


def test_consistency_after_update():
    s = LightSampler([1.0] * 12, seed=0, bucket_size=4)
    s.update_power(3, 7.0)
    s.update_powers({10: 0.5, 11: 2.5})
    assert s.alias_consistency_error() <= 1e-12
    assert max(abs(a - b) for a, b in
               zip(s.probabilities(), s.alias_probabilities())) <= 1e-12


@pytest.mark.parametrize("seed,powers", [
    (0, [1.0, 3.0, 1.0]),
    (42, [1.0, 1.0, 1.0, 1.0, 1.0]),
    (7, [0.5, 2.0, 0.25, 4.0, 0.1]),
    (1234, [10.0, 1.0, 1.0, 1.0, 1.0]),
    (2026, [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
])
def test_chi_square_matches_analytic_pdf(seed, powers):
    s = LightSampler(powers, seed=seed)
    n = 200_000
    stat, df, _ = _chi2_against_analytic(s, n)
    crit = _chi2_critical_001(df)
    assert stat < crit, (
        "chi-square failed: stat=%.3f df=%d crit=%.3f" % (stat, df, crit)
    )


def test_chi_square_large_sample_strong():
    s = LightSampler([1.0, 3.0, 1.0], seed=20260601)
    stat, df, counts = _chi2_against_analytic(s, 500_000)
    assert df == 2
    assert stat < _CHI2_CRIT_001[2]
    n = 500_000
    for i, w in enumerate(P):
        assert abs(counts[i] / n - w / sum(P)) < 0.005


@pytest.mark.parametrize("powers", [
    [1.0, 0.0, 1.0],
    [0.0, 0.0, 5.0, 0.0, 2.0],
    [0.0] * 4 + [1.0],
    [1e-9, 0.0, 1e9, 0.0],
])
def test_zero_power_never_sampled(powers):
    s = LightSampler(powers, seed=999)
    n = 100_000
    for out in (s.sample(n), s.residual_sample(n)):
        assert len(out) == n
        assert all(powers[i] > 0.0 for i in out)


@pytest.mark.parametrize("layers", [1, 2, 3, 7, 10, 37])
def test_stratified_exactly_one_per_layer(layers):
    s = LightSampler(P, seed=7)
    result = s.sample_stratified(layers)
    assert isinstance(result, list)
    assert len(result) == layers
    assert result.layer_ids == list(range(layers))
    assert result.counts_per_layer == [1] * layers
    assert len(result.records) == layers
    assert [rec.layer for rec in result.records] == list(range(layers))
    for k, u in enumerate(result.us):
        lo = k / layers
        hi = 1.0 if k == layers - 1 else (k + 1) / layers
        assert lo <= u < hi or (k == layers - 1 and u < 1.0)
        assert s.stratum_of_u(u, layers) == k
    groups = result.groups_by_layer()
    assert len(groups) == layers
    assert all(len(g) == 1 and isinstance(g[0], int) for g in groups)
    assert [rec.index for rec in result.records] == list(result)


def test_stratified_constructor_default_layers_and_aliases():
    s = LightSampler(P, 1, layers=5)
    assert s.layers == 5
    r = s.sample_stratified()
    assert len(r) == 5
    assert r.layer_ids == list(range(5))
    assert len(s.stratified_sample(4)) == 4
    assert len(s.sample_layered(6)) == 6
    assert len(s.layered_sample(3)) == 3
    assert len(s.stratified_counts(8)) == 8
    assert s.stratified_counts(8) == [1] * 8
    report = s.stratified_report(3)
    assert report["layers"] == 3 and report["counts_per_layer"] == [1, 1, 1]


def test_stratified_distribution_is_unbiased():
    s = LightSampler([1.0, 3.0, 1.0], seed=5)
    r = s.sample_stratified(300_000)
    counts = [0, 0, 0]
    for idx in r:
        counts[idx] += 1
    freq = [c / len(r) for c in counts]
    for got, want in zip(freq, [0.2, 0.6, 0.2]):
        assert abs(got - want) < 0.01


def test_invalid_layers_raises_distinguishable():
    for bad in (0, -1, -100, "3", 1.5):
        with pytest.raises(InvalidLayersError):
            LightSampler(P, 1, layers=bad)
    s = LightSampler(P, 1)
    with pytest.raises(InvalidLayersError):
        s.sample_stratified(0)
    with pytest.raises(InvalidLayersError):
        s.set_layers(-2)


def _bucket_sampler(n=100, bucket_size=10, seed=0):
    powers = [float((i % 7) + 1) for i in range(n)]
    return LightSampler(powers, seed=seed, bucket_size=bucket_size)


def test_residual_rebuild_single_affected_bucket():
    s = _bucket_sampler()
    assert s.num_buckets() == 10
    rebuilt = s.update_power(0, 100.0)
    assert rebuilt == 1
    assert s.rebuilt_buckets() == 1
    assert s.rebuilt_bucket_count() == 1
    assert s.rebuilt_bucket_indices() == [0]
    assert s.last_rebuilt_buckets() == [0]
    assert s.rebuilt_buckets() < s.num_buckets()
    assert s.last_rebuild_report()["rebuilt_count"] == 1


def test_residual_rebuild_groups_same_bucket():
    s = _bucket_sampler()
    assert s.update_power(0, 1.0) == 1
    assert s.update_power(9, 2.0) == 1
    assert s.rebuilt_bucket_indices() == [0]
    assert s.update_powers({15: 1.0, 25: 2.0}) == 2
    assert s.rebuilt_bucket_indices() == [1, 2]
    assert s.cumulative_rebuilds() == 1 + 1 + 2
    hist = s.rebuild_history()
    assert len(hist) == 3
    assert hist[-1]["rebuilt_count"] == 2
    assert hist[-1]["total_buckets"] == 10


def test_residual_rebuild_partial_strictly_less_than_full():
    s = _bucket_sampler(n=100, bucket_size=5)
    assert s.num_buckets() == 20
    s.update_powers([(i, 10.0 + i) for i in (2, 17, 88)])
    k = s.rebuilt_buckets()
    assert k == 3
    assert k < s.num_buckets()
    assert s.rebuilt_bucket_indices() == [0, 3, 17]


def test_unaffected_bucket_tables_are_not_rebuilt():
    s = _bucket_sampler()
    untouched = {
        bid: (s.bucket_alias_table(bid).alias, s.bucket_alias_table(bid).cutoff)
        for bid in (1, 2, 3)
    }
    s.update_power(0, 123.0)
    for bid, (alias_before, cut_before) in untouched.items():
        table = s.bucket_alias_table(bid)
        assert table.alias == alias_before
        assert table.cutoff == cut_before
    assert s.rebuilt_bucket_indices() == [0]


def test_full_distribution_change_rebuilds_all_buckets():
    s = _bucket_sampler()
    new_powers = [float((i % 3) + 1) for i in range(100)]
    k = s.update_powers(new_powers)
    assert k == s.num_buckets() == 10
    assert s.rebuilt_bucket_indices() == list(range(10))


def test_distribution_correct_after_residual_update():
    s = _bucket_sampler()
    s.update_powers({0: 1000.0, 50: 1.0, 99: 300.0})
    n = 300_000
    stat, df, counts = _chi2_against_analytic(s, n)
    assert stat < _chi2_critical_001(df), (stat, df)
    out = s.residual_sample(n)
    rc = [0] * len(s.power)
    for idx in out:
        rc[idx] += 1
    W = s.total
    for i in (0, 50, 99):
        assert abs(rc[i] / n - s.power[i] / W) < 0.005


def test_bucket_construction_variants():
    assert LightSampler([1.0] * 20, 0, num_buckets=5).num_buckets() == 5
    assert LightSampler([1.0] * 21, 0, num_buckets=5).bucket_sizes() == [5, 4, 4, 4, 4]
    assert LightSampler([1.0] * 20, 0, bucket_size=4).bucket_sizes() == [4] * 5
    assert LightSampler(P, 1).num_buckets() == 3
    s = LightSampler([1.0, 0.0, 3.0, 2.0], 0, bucket_size=2)
    assert abs(sum(s.bucket_probability(b) for b in range(s.num_buckets())) - 1.0) < 1e-12
    for b in range(s.num_buckets()):
        t = s.bucket_alias_table(b)
        assert abs(sum(t.marginals()) - 1.0) < 1e-12


def test_explicit_rebuild_api():
    s = _bucket_sampler()
    assert s.rebuild_buckets([2, 2, 7]) == 2
    assert s.rebuilt_bucket_indices() == [2, 7]
    assert s.rebuild() == 10
    assert s.rebuilt_buckets() == 10


def test_polymorphic_resample_entry():
    s = _bucket_sampler(n=40, bucket_size=8)
    out = s.resample(50)
    assert isinstance(out, list) and len(out) == 50
    k = s.resample({0: 50.0})
    assert k == 1 and s.rebuilt_buckets() == 1


def test_100k_samples_under_500ms():
    rng = random.Random(0)
    powers = [rng.random() * 10 + 0.1 for _ in range(500)]
    s = LightSampler(powers, seed=1)
    s.sample(1000)
    t0 = time.perf_counter()
    out = s.sample(100_000)
    elapsed = time.perf_counter() - t0
    assert len(out) == 100_000
    assert elapsed <= 0.5, "100k 采样耗时 %.1f ms，超过 500 ms" % (elapsed * 1000)


def test_100k_residual_and_stratified_under_500ms():
    s = LightSampler([float(i % 13 + 1) for i in range(200)], seed=1)
    t0 = time.perf_counter()
    s.residual_sample(100_000)
    assert time.perf_counter() - t0 <= 0.5
    t0 = time.perf_counter()
    s.sample_stratified(100_000)
    assert time.perf_counter() - t0 <= 0.5


@pytest.mark.parametrize("bad", [[], [0.0, 0.0], [0, 0, 0], [1.0, -0.5],
                                 [float("nan"), 1.0], [float("inf"), 1.0]])
def test_invalid_power_raises_specific(bad):
    with pytest.raises(InvalidPowerError):
        LightSampler(bad, 1)
    with pytest.raises(ValueError):
        LightSampler(bad, 1)


def test_invalid_seed_raises_value_error():
    with pytest.raises(InvalidSeedError):
        LightSampler(P, -1)
    with pytest.raises(ValueError):
        LightSampler(P, -1)


def test_power_and_layer_errors_are_distinguishable():
    with pytest.raises(InvalidPowerError) as pi:
        LightSampler([0.0, 0.0], 1)
    with pytest.raises(InvalidLayersError) as li:
        LightSampler(P, 1, layers=0)
    assert type(pi.value) is not type(li.value)
    assert not isinstance(pi.value, InvalidLayersError)
    assert not isinstance(li.value, InvalidPowerError)
    assert isinstance(pi.value, LightSamplerError)
    assert isinstance(li.value, LightSamplerError)
    assert lightsampler.InvalidPowerError is InvalidPowerError
    assert lightsampler.InvalidLayersError is InvalidLayersError
    assert LightSampler.InvalidPowerError is InvalidPowerError
    assert LightSampler.InvalidLayersError is InvalidLayersError


def test_update_to_all_zero_rejected_atomically():
    s = LightSampler([1.0, 2.0, 3.0], seed=1)
    before = list(s.power)
    with pytest.raises(InvalidPowerError):
        s.update_powers([0.0, 0.0, 0.0])
    assert s.power == before
    assert s.rebuilt_buckets() == 0
