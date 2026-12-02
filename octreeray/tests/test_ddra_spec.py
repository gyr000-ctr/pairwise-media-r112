"""题面硬约束的量化对拍测试（标准库 only）：

- 命中参数 t 与解析最近接近解 <= 1e-9
- 命中结果为最小 t：与暴力全扫描逐射线对拍，差异 <= 1e-12 / None 一致
- 空节点跳过：visited() 严格小于全遍历 N^3；规范射线给出确定格数
- 未命中返回 None 且不越界（随机大量射线 + 护栏）
- 1 万次求交 <= 700 ms
- 零方向抛 InvalidDirectionError（可与普通 ValueError 区分）
"""

import math
import random
import time

import pytest

import octreeray
from octreeray import OctreeRay, InvalidDirectionError

SIZE = 8.0
DEPTH = 3
N = 2 ** DEPTH
HIT_RADIUS = 1e-3


def _brute_force(points, o, d):
    """暴力全扫描：与实现相同的解析判定，返回最小 tc 或 None。"""
    dx, dy, dz = d
    dd = dx * dx + dy * dy + dz * dz
    best = math.inf
    for px, py, pz in points:
        vx, vy, vz = o[0] - px, o[1] - py, o[2] - pz
        tc = -(vx * dx + vy * dy + vz * dz) / dd
        if tc < 0.0:
            continue
        perp2 = (vx * vx + vy * vy + vz * vz) - tc * tc * dd
        if perp2 <= HIT_RADIUS * HIT_RADIUS and tc < best:
            best = tc
    return None if best == math.inf else best


def _analytic_tc(p, o, d):
    dx, dy, dz = d
    dd = dx * dx + dy * dy + dz * dz
    vx, vy, vz = o[0] - p[0], o[1] - p[1], o[2] - p[2]
    return -(vx * dx + vy * dy + vz * dz) / dd


def _random_points(seed, count=120):
    rng = random.Random(seed)
    return [(rng.uniform(0.0, SIZE), rng.uniform(0.0, SIZE),
             rng.uniform(0.0, SIZE)) for _ in range(count)]


# --------------------------------------------------------------------- #
# 命中参数 t 与解析解一致
# --------------------------------------------------------------------- #
def test_hit_matches_analytic_along_axis():
    tree = OctreeRay(SIZE, DEPTH)
    p = (3.5, 2.0, 2.0)
    tree.insert(p)
    o = (0.5, 2.0, 2.0)
    d = (1.0, 0.0, 0.0)
    t = tree.intersect(o, d)
    assert t is not None
    assert abs(t - _analytic_tc(p, o, d)) <= 1e-9


def test_hit_matches_analytic_diagonal():
    tree = OctreeRay(SIZE, DEPTH)
    p = (4.0, 4.0, 4.0)
    tree.insert(p)
    o = (1.0, 2.0, 3.0)
    d = (3.0, 2.0, 1.0)
    t = tree.intersect(o, d)
    assert t is not None
    assert abs(t - _analytic_tc(p, o, d)) <= 1e-9
    # 命中点确实落在目标点 1e-3 邻域内
    hp = tuple(o[i] + t * d[i] for i in range(3))
    assert math.dist(hp, p) <= HIT_RADIUS + 1e-12


def test_hit_with_non_unit_direction_parametrization():
    # 非单位方向：t 是相对原始 d 的参数，不能偷偷归一化
    tree = OctreeRay(SIZE, DEPTH)
    p = (6.0, 1.0, 1.0)
    tree.insert(p)
    o = (2.0, 1.0, 1.0)
    t = tree.intersect(o, (2.0, 0.0, 0.0))
    assert t is not None
    assert abs(t - 2.0) <= 1e-12


# --------------------------------------------------------------------- #
# 最小 t：与暴力全扫描对拍
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(8))
def test_min_t_matches_brute_force(seed):
    rng = random.Random(1000 + seed)
    points = _random_points(seed, count=80)
    tree = OctreeRay(SIZE, DEPTH)
    for p in points:
        tree.insert(p)

    # 一半射线瞄准随机点（保证有命中样本），一半完全随机
    rays = []
    for i in range(125):
        if i % 2 == 0:
            target = points[rng.randrange(len(points))]
            o = (rng.uniform(-2.0, 10.0), rng.uniform(-2.0, 10.0),
                 rng.uniform(-2.0, 10.0))
            d = tuple(target[k] - o[k] + rng.gauss(0.0, 1e-5) for k in range(3))
        else:
            o = tuple(rng.uniform(-3.0, 11.0) for _ in range(3))
            d = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
            if all(v == 0.0 for v in d):
                d = (1.0, 0.0, 0.0)
        rays.append((o, d))

    for o, d in rays:
        got = tree.intersect(o, d)
        ref = _brute_force(points, o, d)
        if ref is None:
            assert got is None
        else:
            assert got is not None
            assert abs(got - ref) <= 1e-12


def test_returns_nearest_of_two_points():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((6.0, 1.0, 1.0))
    tree.insert((3.0, 1.0, 1.0))
    t = tree.intersect((0.0, 1.0, 1.0), (1.0, 0.0, 0.0))
    assert abs(t - 3.0) <= 1e-12


# --------------------------------------------------------------------- #
# 空节点跳过：访问节点数可测且少于全遍历
# --------------------------------------------------------------------- #
def test_visited_skips_empty_cells_axis_ray():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((1.0, 1.0, 1.0))
    tree.intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0))
    # 横轴射线从 x=2 到 x=0 只经过 3 个叶子格，全遍历为 N^3 = 512
    assert tree.visited() == 3
    assert tree.visited() < N ** 3


def test_visited_canonical_diagonal_ray():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((7.5, 7.5, 7.5))
    t = tree.intersect((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    # 三轴同时打平、同步推进：依次进入 8 个对角叶子格
    assert tree.visited() == 8
    assert t is not None
    assert abs(t - 7.5) <= 1e-9


def test_visited_always_below_full_scan_random():
    rng = random.Random(7)
    tree = OctreeRay(SIZE, DEPTH)
    for p in _random_points(7, count=30):
        tree.insert(p)
    for _ in range(100):
        o = tuple(rng.uniform(-2.0, 10.0) for _ in range(3))
        d = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
        tree.intersect(o, d)
        assert 0 <= tree.visited() <= 3 * N  # DDA 步数上界
        assert tree.visited() < N ** 3


def test_visited_resets_per_ray():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((1.0, 1.0, 1.0))
    tree.intersect((2.0, 1.0, 1.0), (-1.0, 0.0, 0.0))
    first = tree.visited()
    tree.intersect((9.0, 5.0, 5.0), (0.0, 1.0, 0.0))  # 完全错过树
    second = tree.visited()
    assert first > second >= 0
    assert second == 0
    assert isinstance(first, int) and isinstance(second, int)


def test_empty_tree_visits_nothing_on_miss():
    tree = OctreeRay(SIZE, DEPTH)
    assert tree.intersect((9.0, 9.0, 9.0), (1.0, 0.0, 0.0)) is None
    assert tree.visited() == 0


# --------------------------------------------------------------------- #
# 未命中返回 None，且不越界
# --------------------------------------------------------------------- #
def test_miss_returns_none():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((1.0, 1.0, 1.0))
    assert tree.intersect((0.0, 5.0, 5.0), (0.0, 1.0, 0.0)) is None


def test_ray_behind_box_returns_none():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((1.0, 1.0, 1.0))
    # 原点在盒外且射线背向盒子
    assert tree.intersect((-1.0, -1.0, -1.0), (-1.0, -1.0, -1.0)) is None
    assert tree.visited() == 0


def test_no_out_of_bounds_across_random_rays():
    rng = random.Random(42)
    tree = OctreeRay(SIZE, DEPTH)
    for p in _random_points(42, count=200):
        tree.insert(p)
    for _ in range(2000):
        o = tuple(rng.uniform(-4.0, 12.0) for _ in range(3))
        d = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
        result = tree.intersect(o, d)
        assert result is None or result >= 0.0
        assert tree.visited() <= 3 * N + 2


def test_parallel_axis_rays_on_boundaries():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((4.0, 0.0, 4.0))
    tree.insert((4.0, 8.0, 4.0))
    # 沿坐标面滑行的射线（贴 y=0 / y=8 边界面）不应越界且能命中面上的点
    t = tree.intersect((0.0, 0.0, 4.0), (1.0, 0.0, 0.0))
    assert t is not None
    assert abs(t - 4.0) <= 1e-9
    t = tree.intersect((0.0, 8.0, 4.0), (1.0, 0.0, 0.0))
    assert t is not None
    assert abs(t - 4.0) <= 1e-9
    # 略高于上表面的平行射线必然脱靶
    assert tree.intersect((0.0, 8.0 + 1e-9, 4.0), (1.0, 0.0, 0.0)) is None
    assert tree.visited() == 0


def test_diagonal_ray_hits_points_on_cell_corners():
    # 贴主对角线的射线，命中点全部落在网格角点上：打平必须多轴同推
    tree = OctreeRay(SIZE, DEPTH)
    for k in (2.0, 4.0, 6.0):
        tree.insert((k, k, k))
    t = tree.intersect((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert t is not None
    assert abs(t - 2.0) <= 1e-12
    assert tree.visited() == 8


# --------------------------------------------------------------------- #
# 性能：1 万次求交 <= 700 ms
# --------------------------------------------------------------------- #
def test_performance_10k_rays_under_700ms():
    rng = random.Random(99)
    tree = OctreeRay(SIZE, DEPTH)
    for p in _random_points(99, count=150):
        tree.insert(p)
    rays = []
    for _ in range(10000):
        o = tuple(rng.uniform(-1.0, 9.0) for _ in range(3))
        d = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
        rays.append((o, d))

    start = time.perf_counter()
    for o, d in rays:
        tree.intersect(o, d)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 700.0, f"10k intersections took {elapsed_ms:.1f} ms"


# --------------------------------------------------------------------- #
# 非法输入：零方向可区分报错
# --------------------------------------------------------------------- #
def test_zero_direction_raises_distinguishable_error():
    tree = OctreeRay(SIZE, DEPTH)
    tree.insert((1.0, 1.0, 1.0))
    with pytest.raises(InvalidDirectionError):
        tree.intersect((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    # 仍是 ValueError，兼容按 ValueError 捕获
    with pytest.raises(ValueError):
        tree.intersect((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_zero_direction_distinct_from_nan_error():
    tree = OctreeRay(SIZE, DEPTH)
    # NaN 是普通 ValueError，不是 InvalidDirectionError
    try:
        tree.intersect((float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0))
    except InvalidDirectionError:
        pytest.fail("NaN must not be reported as InvalidDirectionError")
    except ValueError:
        pass
    else:
        pytest.fail("NaN origin must raise ValueError")


def test_bad_constructor_args():
    with pytest.raises(ValueError):
        OctreeRay(0.0, 3)
    with pytest.raises(ValueError):
        OctreeRay(-1.0, 3)
    with pytest.raises(ValueError):
        OctreeRay(8.0, 0)


def test_nan_point_rejected():
    tree = OctreeRay(SIZE, DEPTH)
    with pytest.raises(ValueError):
        tree.insert((float("nan"), 0.0, 0.0))


def test_out_of_bounds_point_rejected():
    tree = OctreeRay(SIZE, DEPTH)
    with pytest.raises(ValueError):
        tree.insert((8.5, 0.0, 0.0))
    with pytest.raises(ValueError):
        tree.insert((0.0, -0.1, 0.0))


# --------------------------------------------------------------------- #
# 边界与确定性
# --------------------------------------------------------------------- #
def test_points_on_cell_and_cube_boundaries():
    tree = OctreeRay(SIZE, DEPTH)
    for p in ((0.0, 0.0, 0.0), (8.0, 8.0, 8.0), (4.0, 4.0, 4.0)):
        assert tree.insert(p) is True
    assert tree.point_count() == 3
    # 最高面点必须落在最后一个叶子格并可被命中
    t = tree.intersect((8.0, 8.0, 6.0), (0.0, 0.0, 1.0))
    assert t is not None
    assert abs(t - 2.0) <= 1e-9
    t0 = tree.intersect((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    assert t0 is not None
    assert abs(t0 - 1.0) <= 1e-9


def test_determinism():
    def build_and_shoot():
        tree = OctreeRay(SIZE, DEPTH)
        for p in _random_points(5, count=50):
            tree.insert(p)
        return tree.intersect((-1.0, 2.0, 3.0), (1.0, 0.5, -0.25))

    assert build_and_shoot() == build_and_shoot()


def test_insert_returns_bool_and_count_grows():
    tree = OctreeRay(SIZE, DEPTH)
    assert tree.point_count() == 0
    assert tree.insert((1.0, 2.0, 3.0)) is True
    assert tree.point_count() == 1
    tree.insert((2.0, 2.0, 3.0))
    assert tree.point_count() == 2
    assert isinstance(tree.point_count(), int)
