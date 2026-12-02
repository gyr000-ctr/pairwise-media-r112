"""probegrid 题面全约束的量化对拍测试（标准库 + pytest）。

每条题面约束都有独立参照：
- 规则网格 + 三线性插值：权重和 <= 1e-12；sample 与“按 weights() 逐权重
  暴力累加”一致（<= 1e-9），并与独立的教科书式可分离三线性实现对拍；
- 相邻探针边差值超过阈值 -> leak_suppressed 按权重回压，回压索引、系数、
  归一化与阈值单调性逐点可测；
- 越界查询逐轴钳制到边界探针，用仿射场（三线性对仿射函数精确）逐点验证
  钳制后的连续坐标，证明不外推；
- 空网格（未 set）任意查询返回 0.0；
- 1 万次 sample <= 500 ms；
- 非法维度 / 非法索引 / 非法探针值 / 非法查询点抛出互不相同、且属于
  ValueError 家族的异常类型。
"""

import math
import random
import time

import pytest

import probegrid
from probegrid import (
    ProbeGrid,
    ProbeGridError,
    GridDimensionError,
    GridIndexError,
    ProbeValueError,
    QueryPointError,
)

WEIGHT_SUM_TOL = 1e-12
ACCUM_TOL = 1e-9
PERF_LIMIT_SECONDS = 0.5
QUERIES = 10_000


# --------------------------------------------------------------------- #
# 独立参照实现：不调用被测代码的定位/权重逻辑，只用教科书三线性公式。
# 角点顺序与题面约定一致：c = di*4 + dj*2 + dk（k 最快）。
# --------------------------------------------------------------------- #
def _clamp_coord(c, n):
    upper = float(n - 1)
    if c < 0.0:
        return 0.0
    if c > upper:
        return upper
    return float(c)


def oracle_locate(dims, p):
    nx, ny, nz = dims
    cx = _clamp_coord(float(p[0]), nx)
    cy = _clamp_coord(float(p[1]), ny)
    cz = _clamp_coord(float(p[2]), nz)

    if nx == 1:
        i0 = i1 = 0
        fx = 0.0
    else:
        i0 = min(math.floor(cx), nx - 2)
        i1 = i0 + 1
        fx = cx - i0
    if ny == 1:
        j0 = j1 = 0
        fy = 0.0
    else:
        j0 = min(math.floor(cy), ny - 2)
        j1 = j0 + 1
        fy = cy - j0
    if nz == 1:
        k0 = k1 = 0
        fz = 0.0
    else:
        k0 = min(math.floor(cz), nz - 2)
        k1 = k0 + 1
        fz = cz - k0

    corners = [
        (i0, j0, k0), (i0, j0, k1), (i0, j1, k0), (i0, j1, k1),
        (i1, j0, k0), (i1, j0, k1), (i1, j1, k0), (i1, j1, k1),
    ]
    wx = (1.0 - fx, fx)
    wy = (1.0 - fy, fy)
    wz = (1.0 - fz, fz)
    weights = [wx[di] * wy[dj] * wz[dk]
               for di in (0, 1) for dj in (0, 1) for dk in (0, 1)]
    clamped = (cx, cy, cz)
    return corners, weights, clamped


def oracle_sample(grid, dims, p):
    corners, weights, _ = oracle_locate(dims, p)
    return sum(w * grid.get(i, j, k)
               for w, (i, j, k) in zip(weights, corners))


def _random_points(seed, dims, count, oob=True):
    rng = random.Random(seed)
    nx, ny, nz = dims
    pts = []
    for _ in range(count):
        if oob and rng.random() < 0.35:
            # 故意取到网格外/负方向的坐标，后面还会随机把某轴推得更远。
            x = rng.uniform(-4.0, float(nx) + 4.0)
            y = rng.uniform(-4.0, float(ny) + 4.0)
            z = rng.uniform(-4.0, float(nz) + 4.0)
            # 让一部分点明显越界。
            if rng.random() < 0.5:
                axis = rng.randrange(3)
                big = rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 50.0)
                if axis == 0:
                    x = big
                elif axis == 1:
                    y = big
                else:
                    z = big
            pts.append((x, y, z))
        else:
            pts.append((
                rng.uniform(0.0, max(0.0, nx - 1)),
                rng.uniform(0.0, max(0.0, ny - 1)),
                rng.uniform(0.0, max(0.0, nz - 1)),
            ))
    return pts


def _filled_grid(dims, seed, lo=-10.0, hi=10.0):
    rng = random.Random(seed)
    g = ProbeGrid(dims)
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                g.set(i, j, k, rng.uniform(lo, hi))
    return g


# --------------------------------------------------------------------- #
# 权重契约
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("dims", [(1, 1, 1), (1, 3, 2), (2, 2, 2), (3, 4, 5), (6, 3, 7)])
def test_weights_sum_to_one_and_are_convex(dims):
    g = ProbeGrid(dims)
    pts = [
        (0.0, 0.0, 0.0),
        tuple(float(n - 1) for n in dims),
        (0.5, 0.5, 0.5),
        (0.2, 0.3, 0.4),
        (-9.0, 9.0, 0.25),  # 越界点同样要给出合法权重
    ]
    pts += _random_points(1000 + dims[0], dims, 40)
    for p in pts:
        ws = g.weights(p)
        assert isinstance(ws, list) and len(ws) == 8
        assert all(isinstance(w, float) and math.isfinite(w) for w in ws)
        assert all(w >= 0.0 for w in ws)
        assert abs(sum(ws) - 1.0) <= WEIGHT_SUM_TOL, (dims, p, sum(ws))
        assert max(ws) <= 1.0 + 1e-15


def test_weights_match_independent_oracle():
    dims = (4, 5, 6)
    g = ProbeGrid(dims)
    for p in _random_points(7, dims, 120):
        got = g.weights(p)
        _, expected, _ = oracle_locate(dims, p)
        assert max(abs(a - b) for a, b in zip(got, expected)) <= 1e-12


def test_corner_coordinates_match_oracle():
    dims = (3, 4, 5)
    g = ProbeGrid(dims)
    for p in _random_points(11, dims, 60):
        got = g.corner_coordinates(p)
        corners, _, _ = oracle_locate(dims, p)
        assert got == corners


# --------------------------------------------------------------------- #
# 插值一致性：sample == 逐权重暴力累加 == 教科书三线性
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(6))
def test_sample_matches_weighted_brute_force(seed):
    dims = (4, 5, 6)
    g = _filled_grid(dims, seed=100 + seed)
    for p in _random_points(200 + seed, dims, 80):
        ws = g.weights(p)
        corners = g.corner_coordinates(p)
        # 完全通过公共 API 的“逐权重暴力累加”。
        brute = 0.0
        for w, (i, j, k) in zip(ws, corners):
            brute += w * g.get(i, j, k)
        got = g.sample(p)
        assert abs(got - brute) <= ACCUM_TOL, (seed, p, got, brute)
        # 与独立教科书实现对拍。
        oracle = oracle_sample(g, dims, p)
        assert abs(got - oracle) <= ACCUM_TOL, (seed, p, got, oracle)


def test_sample_at_exact_probe_returns_probe_value():
    g = ProbeGrid((3, 3, 3))
    g.set(1, 2, 0, 42.0)
    assert g.sample((1.0, 2.0, 0.0)) == 42.0
    assert g.sample((1, 2, 0)) == 42.0  # 整数坐标也接受


# --------------------------------------------------------------------- #
# 越界钳制：逐点可测，绝不外推
# --------------------------------------------------------------------- #
def test_affine_field_clamped_point_by_point():
    # 仿射场 v(i,j,k) = i*100 + j*10 + k：三线性插值对仿射函数精确，
    # 因此任意查询点的结果应等于“钳制后连续坐标”代入仿射式。
    dims = (4, 5, 6)
    nx, ny, nz = dims
    g = ProbeGrid(dims)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                g.set(i, j, k, float(i * 100 + j * 10 + k))

    cases = [
        (0.0, 0.0, 0.0, 0.0),
        (float(nx - 1), float(ny - 1), float(nz - 1), 300.0 + 40.0 + 5.0),
        (-2.3, 0.7, 1.2, 0.0 * 100 + 0.7 * 10 + 1.2),   # x 钳到 0
        (1.5, -4.0, 2.5, 1.5 * 100 + 0.0 * 10 + 2.5),   # y 钳到 0
        (2.5, 3.5, 99.0, 2.5 * 100 + 3.5 * 10 + 5.0),   # z 钳到 5
        (100.0, 200.0, 300.0, 3.0 * 100 + 4.0 * 10 + 5.0),
        (-100.0, -200.0, -300.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0),        # 若外推会得到 -100
        (nx - 1 + 0.9, ny - 1 + 0.9, nz - 1 + 0.9,
         (nx - 1) * 100 + (ny - 1) * 10 + (nz - 1)),
    ]
    for x, y, z, expected in cases:
        got = g.sample((x, y, z))
        assert abs(got - expected) <= ACCUM_TOL, ((x, y, z), got, expected)

    # 明确证明没有外推：(-1,0,0) 钳制后是边界值 0，而不是外推的 -100。
    assert g.sample((-1.0, 0.0, 0.0)) == pytest.approx(0.0, abs=1e-12)
    assert g.sample((-1.0, 0.0, 0.0)) != pytest.approx(-100.0, abs=1e-6)


def test_oob_clamps_to_boundary_probe_exact():
    g = ProbeGrid((3, 3, 3))
    # 整个 i=0 边界面统一为 2.0（面内任意坐标插值都还是 2），
    # 另一个远角 (2,2,2) 单独为 5.0。
    for j in range(3):
        for k in range(3):
            g.set(0, j, k, 2.0)
    g.set(2, 2, 2, 5.0)
    cases = [
        ((-10.0, -10.0, -10.0), 2.0),   # 三轴都钳到 (0,0,0)
        ((10.0, 10.0, 10.0), 5.0),      # 三轴都钳到 (2,2,2)
        ((-1.0, 0.5, 0.5), 2.0),        # x 钳到 i=0 面，面内常量
        ((-0.2, 1.5, 0.25), 2.0),       # 同上，面内任意分数坐标
        ((2.0, 2.0, 3.0), 5.0),         # z 钳到 2，x/y 恰在远端角
    ]
    for p, expected in cases:
        assert g.sample(p) == pytest.approx(expected, abs=1e-12), p


def test_clamping_matches_oracle_on_random_oob_points():
    dims = (5, 4, 3)
    g = _filled_grid(dims, seed=77)
    for p in _random_points(88, dims, 150):
        assert abs(g.sample(p) - oracle_sample(g, dims, p)) <= ACCUM_TOL


# --------------------------------------------------------------------- #
# 空网格全零
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("dims", [(1, 1, 1), (2, 2, 2), (3, 5, 4), (8, 8, 8)])
def test_empty_grid_returns_all_zeros(dims):
    g = ProbeGrid(dims)  # 未调用 set
    pts = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5),
           (float(dims[0] - 1), float(dims[1] - 1), float(dims[2] - 1)),
           (-7.0, 1e3, -1e3)]
    pts += _random_points(31, dims, 20)
    for p in pts:
        v = g.sample(p)
        assert isinstance(v, float)
        assert v == 0.0, (dims, p, v)
        assert g.suppressed_sample(p) == 0.0
        ws = g.weights(p)
        assert abs(sum(ws) - 1.0) <= WEIGHT_SUM_TOL
        assert g.leak_suppressed(p) == ws  # 全零 -> 无差值 -> 不抑制


# --------------------------------------------------------------------- #
# 性能：1 万次查询 <= 500 ms
# --------------------------------------------------------------------- #
def test_10000_queries_under_500ms():
    dims = (16, 16, 16)
    g = _filled_grid(dims, seed=20261203, lo=0.0, hi=1.0)
    rng = random.Random(99)
    pts = [
        (rng.uniform(-0.5, dims[0] - 0.5),
         rng.uniform(-0.5, dims[1] - 0.5),
         rng.uniform(-0.5, dims[2] - 0.5))
        for _ in range(QUERIES)
    ]
    for p in pts[:200]:  # 预热
        g.sample(p)
    t0 = time.perf_counter()
    acc = 0.0
    for p in pts:
        acc += g.sample(p)
    elapsed = time.perf_counter() - t0
    print("\n[perf] %d queries sample: %.1f ms (acc=%.3f)"
          % (QUERIES, elapsed * 1000.0, acc))
    assert elapsed <= PERF_LIMIT_SECONDS, (
        "1 万次查询耗时 %.1f ms，超过 500 ms" % (elapsed * 1000.0)
    )


# --------------------------------------------------------------------- #
# 异常：非法维度 / 索引 / 探针值 / 查询点 可区分
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [
    (0, 2, 2), (2, 0, 2), (2, 2, 0),
    (-1, 2, 2), (2, -3, 2), (2, 2, -7),
    (1, 2), (1, 2, 3, 4), (),
    (2.0, 2, 2), (1.5, 2, 2),
    (True, 2, 2), (False, 2, 2),
    "222", None, ([1], [2], [3]),
])
def test_invalid_dimensions_raise_grid_dimension_error(bad):
    with pytest.raises(GridDimensionError):
        ProbeGrid(bad)
    with pytest.raises(ValueError):  # 粗粒度家族契约
        ProbeGrid(bad)


@pytest.mark.parametrize("idx", [
    (9, 0, 0), (-1, 0, 0), (0, 2, 0), (0, 0, -1),
    (0, 0, 2), ("0", 0, 0), (True, 0, 0), (0, 1.0, 0),
])
def test_invalid_index_raises_grid_index_error(idx):
    g = ProbeGrid((2, 2, 2))
    with pytest.raises(GridIndexError):
        g.set(*idx, 1.0)
    with pytest.raises(ValueError):
        g.set(*idx, 1.0)


@pytest.mark.parametrize("bad_value", [
    float("nan"), float("inf"), float("-inf"),
    "1.0", None, 1 + 2j, True, False,
])
def test_invalid_probe_value_raises_probe_value_error(bad_value):
    g = ProbeGrid((2, 2, 2))
    with pytest.raises(ProbeValueError):
        g.set(0, 0, 0, bad_value)
    with pytest.raises(ValueError):
        g.set(0, 0, 0, bad_value)
    # 失败写入不得污染网格。
    assert g.get(0, 0, 0) == 0.0


@pytest.mark.parametrize("bad_point", [
    (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (),
    ("a", 0.0, 0.0), (0.0, True, 0.0),
    (float("nan"), 0.0, 0.0), (0.0, float("inf"), 0.0),
    None, "origin",
])
def test_invalid_query_point_raises_query_point_error(bad_point):
    g = ProbeGrid((2, 2, 2))
    with pytest.raises(QueryPointError):
        g.sample(bad_point)
    with pytest.raises(ValueError):
        g.sample(bad_point)


def test_error_categories_are_distinguishable_types():
    with pytest.raises(GridDimensionError) as e_dim:
        ProbeGrid((0, 2, 2))
    g = ProbeGrid((2, 2, 2))
    with pytest.raises(GridIndexError) as e_idx:
        g.set(9, 0, 0, 1.0)
    with pytest.raises(ProbeValueError) as e_val:
        g.set(0, 0, 0, float("nan"))
    with pytest.raises(QueryPointError) as e_pnt:
        g.sample((1.0, 2.0))

    types = {type(e.value) for e in (e_dim, e_idx, e_val, e_pnt)}
    assert len(types) == 4
    for e in (e_dim, e_idx, e_val, e_pnt):
        assert isinstance(e.value, ProbeGridError)
        assert isinstance(e.value, ValueError)

    # 兄弟类型互不吞并：维度错误不能被探针值处理器捕获，反之亦然。
    assert not isinstance(e_dim.value, ProbeValueError)
    assert not isinstance(e_val.value, GridDimensionError)
    assert not isinstance(e_idx.value, GridDimensionError)
    assert probegrid.GridDimensionError is GridDimensionError
    assert probegrid.ProbeValueError is ProbeValueError


def test_set_return_flag_and_get_roundtrip():
    g = ProbeGrid((2, 2, 2))
    assert g.set(0, 0, 0, 1.0) is True      # 首次写入 = 变化
    assert g.set(0, 0, 0, 1.0) is False     # 相同值 = 无变化
    assert g.set(0, 0, 0, 2.5) is True      # 改值 = 变化
    assert g.get(0, 0, 0) == 2.5
    assert isinstance(g.get(0, 0, 0), float)
    assert g.dims == (2, 2, 2) and g.shape == (2, 2, 2)


# --------------------------------------------------------------------- #
# 泄漏抑制：可测的回压契约
# --------------------------------------------------------------------- #
def _single_hot_grid():
    g = ProbeGrid((2, 2, 2), leak_threshold=1.0)
    g.set(0, 0, 0, 100.0)  # 其余 7 个探针保持 0.0
    return g


def test_leak_suppressed_returns_eight_convex_weights():
    g = _filled_grid((3, 3, 3), seed=5)
    for p in _random_points(5, (3, 3, 3), 40):
        lw = g.leak_suppressed(p)
        assert isinstance(lw, list) and len(lw) == 8
        assert all(isinstance(w, float) and math.isfinite(w) and w >= 0.0
                   for w in lw)
        assert abs(sum(lw) - 1.0) <= WEIGHT_SUM_TOL


def test_leak_idle_when_all_adjacent_diffs_below_threshold():
    g = ProbeGrid((4, 4, 4), leak_threshold=1.0)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                g.set(i, j, k, 0.1 * i + 0.1 * j + 0.1 * k)  # 边差最大 0.1
    for p in [(0.5, 0.5, 0.5), (1.2, 2.3, 0.7), (3.0, 3.0, 3.0),
              (-2.0, 5.0, 1.0)]:
        report = g.leak_report(p)
        assert report["suppressed_indices"] == []
        assert all(f == 1.0 for f in report["factors"])
        assert max(abs(a - b) for a, b in
                   zip(report["weights"], g.weights(p))) <= 1e-15


def test_leak_sharp_edge_backpressure_exact_numbers():
    g = _single_hot_grid()
    p = (0.5, 0.5, 0.5)
    report = g.leak_report(p, threshold=1.0)
    ws = report["raw_weights"]
    out = report["weights"]

    # 热点角点 0 的三条棱连向角点 1/2/4，边差都是 100；
    # 因此 {0,1,2,4} 四个角点 D_i=100 被回压，其余四个不抑制。
    assert report["suppressed_indices"] == [0, 1, 2, 4]
    assert [report["factors"][i] for i in (0, 1, 2, 4)] == \
        pytest.approx([0.01, 0.01, 0.01, 0.01])
    assert [report["factors"][i] for i in (3, 5, 6, 7)] == [1.0] * 4
    assert sorted(report["edge_diffs"], reverse=True)[:3] == [100.0, 100.0, 100.0]
    assert max(report["edge_diffs"]) == 100.0

    # 归一化前：4 个被压权重各 0.125*0.01=0.00125，4 个正常权重各 0.125；
    # 总和 S = 4*0.00125 + 4*0.125 = 0.505。
    assert abs(sum(out) - 1.0) <= WEIGHT_SUM_TOL
    assert out[0] == pytest.approx(0.00125 / 0.505, rel=1e-12)
    assert out[0] < ws[0]          # 热点权重被实际回压
    assert out[0] < 0.01           # 回压后热点份额降到 1% 以下

    # 普通三线性在中心为 12.5；抑制后只剩约 0.2475，泄漏被压到阈值量级。
    assert report["raw_value"] == pytest.approx(12.5, abs=1e-12)
    assert report["suppressed_value"] == pytest.approx(out[0] * 100.0, rel=1e-12)
    assert report["suppressed_value"] < 1.0
    assert report["suppressed_value"] < 0.1 * report["raw_value"]

    # leak_suppressed 与 report["weights"] 同源同值。
    assert g.leak_suppressed(p, 1.0) == out
    assert g.suppressed_sample(p, 1.0) == pytest.approx(
        report["suppressed_value"], rel=1e-12)


def test_leak_threshold_monotonicity():
    g = _single_hot_grid()
    p = (0.5, 0.5, 0.5)
    hot_shares = []
    for t in (0.5, 1.0, 10.0, 1000.0):
        out = g.leak_suppressed(p, threshold=t)
        hot_shares.append(out[0])
    # 阈值越大，回压越轻，热点归一化份额严格单调不减；t=1000 时完全不抑制。
    assert hot_shares[0] < hot_shares[1] < hot_shares[2] < hot_shares[3]
    assert hot_shares[3] == pytest.approx(0.125, abs=1e-15)


def test_leak_invalid_threshold_rejected():
    g = ProbeGrid((2, 2, 2))
    for bad in (0.0, -1.0, float("nan"), float("inf"), "1", True):
        with pytest.raises(ValueError):
            g.leak_suppressed((0.5, 0.5, 0.5), threshold=bad)
    with pytest.raises(ValueError):
        ProbeGrid((2, 2, 2), leak_threshold=0.0)


def test_leak_random_grids_always_convex():
    rng = random.Random(2026)
    for seed in range(10):
        dims = (3, 3, 3)
        g = ProbeGrid(dims)
        for _ in range(rng.randrange(1, 8)):  # 随机稀疏尖峰
            g.set(rng.randrange(3), rng.randrange(3), rng.randrange(3),
                  rng.choice([-100.0, 100.0]))
        for p in _random_points(seed, dims, 15):
            out = g.leak_suppressed(p)
            assert all(w >= 0.0 for w in out)
            assert abs(sum(out) - 1.0) <= WEIGHT_SUM_TOL
            assert all(w <= 1.0 + 1e-12 for w in out)


# --------------------------------------------------------------------- #
# 确定性
# --------------------------------------------------------------------- #
def test_repeated_queries_deterministic():
    g = _filled_grid((3, 4, 5), seed=3)
    pts = _random_points(123, (3, 4, 5), 30)
    first = [g.sample(p) for p in pts]
    second = [g.sample(p) for p in pts]
    assert first == second
    assert [g.weights(p) for p in pts] == [g.weights(p) for p in pts]
