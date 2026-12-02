"""probegrid 核心 API：规则探针网格 + 三线性插值 + 泄漏抑制 + 越界钳制。

坐标约定
--------
探针 ``(i, j, k)`` 存放在索引空间的整数坐标 ``(i, j, k)`` 处，网格覆盖
``[0, nx-1] × [0, ny-1] × [0, nz-1]``。查询点直接使用同一套索引坐标。

三条硬约束的落点
----------------
1. 插值只用规则网格上的 8 个角点做三线性加权，权重由 ``weights()`` 返回，
   顺序固定为 ``(di, dj, dk)`` 按 ``dk`` 最快的字典序；权重和在浮点误差
   范围内为 1（< 1e-12）。``sample()`` 直接按这 8 个权重逐项暴力累加
   ``Σ w·v``，因此与任何基于 ``weights()`` 的逐权重累加逐位一致。
2. 查询坐标先逐轴钳制到 ``[0, 维度-1]`` 再定位单元，越界点永远落在边界
   探针构成的单元里，不会外推。
3. ``leak_suppressed()`` 检查单元 12 条相邻探针边的差值；某角点关联的最大
   相邻边差值超过阈值时，按 ``w' = w · threshold / D`` 对该角点权重回压，
   然后重新归一化使权重和仍为 1（保持凸组合）。完整中间量见
   ``leak_report()``，可逐点测量。

空网格（构造后未写入任何探针）的探针值全部为 0.0，``sample()`` 返回 0.0。

仅使用 Python 标准库。
"""

import math

__all__ = [
    "ProbeGrid",
    "ProbeGridError",
    "GridDimensionError",
    "GridIndexError",
    "ProbeValueError",
    "QueryPointError",
    "InvalidGridDimensionError",
    "InvalidProbeValueError",
    "InvalidQueryPointError",
]


class ProbeGridError(Exception):
    """probegrid 所有校验错误的共同基类。"""


class GridDimensionError(ProbeGridError, ValueError):
    """非法网格维度：dims 不是长度为 3 的正整数序列。

    同时属于 ``ValueError`` 家族，粗粒度的 ``except ValueError`` 可以捕获；
    与探针值错误 ``ProbeValueError`` 是互不相交的具体类型，可分别捕获。
    """


class GridIndexError(ProbeGridError, ValueError):
    """探针索引非法：不是整数或超出 ``[0, 维度)`` 范围。"""


class ProbeValueError(ProbeGridError, ValueError):
    """非法探针值：非数值、布尔、NaN 或 Inf 等非有限实数。

    与 ``GridDimensionError`` 一样是 ``ValueError`` 子类，但类型不同，
    因此“非法网格维度”和“非法探针值”可以用
    ``except GridDimensionError`` / ``except ProbeValueError`` 区分。
    """


class QueryPointError(ProbeGridError, ValueError):
    """非法查询点：长度不是 3、坐标非数值或非有限（NaN/Inf）。"""


# 兼容性别名：不同调用方可能按自己的命名习惯导入。
InvalidGridDimensionError = GridDimensionError
InvalidProbeValueError = ProbeValueError
InvalidQueryPointError = QueryPointError

# 单元 8 个角点的编号采用位编码：bit0 = dk，bit1 = dj，bit2 = di，
# 即编号 c = di*4 + dj*2 + dk，与 _locate() 产出的权重/索引顺序一致。
# 12 条相邻探针边（立方体的棱），每条是一对角点编号。
_CELL_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),  # k 方向（dk 翻转）
    (0, 2), (1, 3), (4, 6), (5, 7),  # j 方向（dj 翻转）
    (0, 4), (1, 5), (2, 6), (3, 7),  # i 方向（di 翻转）
)


def _as_positive_int(value, what):
    """把维度/索引校验为正整数（拒绝 bool 与非 int）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise GridDimensionError("%s 必须是整数，收到 %r" % (what, value))
    if value <= 0:
        raise GridDimensionError("%s 必须为正整数，收到 %d" % (what, value))
    return value


def _as_finite_threshold(value):
    """校验泄漏阈值：正的有限数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("leak_threshold 必须是正的有限数，收到 %r" % (value,))
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError("leak_threshold 必须是正的有限数，收到 %r" % (value,))
    return f


class ProbeGrid:
    """规则三维探针网格。

    参数
    ----
    dims : (nx, ny, nz)
        三个方向的探针数，必须是长度为 3 的正整数序列。
    leak_threshold : float
        泄漏抑制阈值（相邻探针差值），必须为正有限数，默认 1.0。
    """

    # 允许 ``ProbeGrid.GridDimensionError`` 这类嵌套访问。
    GridDimensionError = GridDimensionError
    GridIndexError = GridIndexError
    ProbeValueError = ProbeValueError
    QueryPointError = QueryPointError
    ProbeGridError = ProbeGridError

    def __init__(self, dims, leak_threshold=1.0):
        if isinstance(dims, (tuple, list)):
            raw = dims
        else:
            raise GridDimensionError(
                "dims 必须是长度为 3 的 (nx, ny, nz) 序列，收到 %r" % (dims,)
            )
        if len(raw) != 3:
            raise GridDimensionError(
                "dims 必须是长度为 3 的 (nx, ny, nz) 序列，收到长度 %d：%r"
                % (len(raw), dims)
            )

        nx = _as_positive_int(raw[0], "nx")
        ny = _as_positive_int(raw[1], "ny")
        nz = _as_positive_int(raw[2], "nz")

        self._dims = (nx, ny, nz)
        self._nx, self._ny, self._nz = nx, ny, nz
        # 扁平存储的步长：pos = i*(ny*nz) + j*nz + k。
        self._sy = nz
        self._sx = ny * nz
        self._leak_threshold = _as_finite_threshold(leak_threshold)
        # 探针初值全为 0.0：空网格（从未 set）查询恒为 0。
        self._data = [0.0] * (nx * ny * nz)

    # ------------------------------------------------------------------ #
    # 只读属性
    # ------------------------------------------------------------------ #
    @property
    def dims(self):
        """返回 ``(nx, ny, nz)``。"""
        return self._dims

    @property
    def shape(self):
        """``dims`` 的别名。"""
        return self._dims

    @property
    def nx(self):
        return self._nx

    @property
    def ny(self):
        return self._ny

    @property
    def nz(self):
        return self._nz

    @property
    def leak_threshold(self):
        """构造时设定的默认泄漏抑制阈值（float）。"""
        return self._leak_threshold

    def __repr__(self):
        return "ProbeGrid(dims=%r, leak_threshold=%r)" % (
            self._dims, self._leak_threshold,
        )

    # ------------------------------------------------------------------ #
    # 校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_point(p):
        """校验查询点，返回三个有限 float 坐标；非法点抛 QueryPointError。"""
        if isinstance(p, (tuple, list)):
            raw = p
        else:
            raise QueryPointError("查询点必须是长度为 3 的 (x, y, z) 序列，收到 %r" % (p,))
        if len(raw) != 3:
            raise QueryPointError(
                "查询点必须是长度为 3 的 (x, y, z) 序列，收到长度 %d" % len(raw)
            )
        coords = []
        for name, c in zip(("x", "y", "z"), raw):
            if isinstance(c, bool) or not isinstance(c, (int, float)):
                raise QueryPointError(
                    "查询坐标 %s 必须是数值，收到 %r" % (name, c)
                )
            try:
                f = float(c)
            except (OverflowError, ValueError):
                raise QueryPointError(
                    "查询坐标 %s 超出可表示范围，收到 %r" % (name, c)
                )
            if not math.isfinite(f):
                raise QueryPointError("查询坐标 %s 必须有限，收到 %r" % (name, c))
            coords.append(f)
        return coords[0], coords[1], coords[2]

    def _check_index(self, name, idx, n):
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise GridIndexError(
                "%s 索引必须是整数，收到 %r" % (name, idx)
            )
        if idx < 0 or idx >= n:
            raise GridIndexError(
                "%s 索引 %d 越界（该维度探针数为 %d，合法范围 0..%d）"
                % (name, idx, n, n - 1)
            )

    # ------------------------------------------------------------------ #
    # 定位：逐轴钳制 + 三线性权重
    # ------------------------------------------------------------------ #
    def _locate(self, x, y, z):
        """计算查询点所在单元的 8 个三线性权重与扁平探针索引。

        坐标先逐轴钳制到 ``[0, 维度-1]``，所以越界点不会外推。
        返回 ``(weights, ids)``，两者等长 8，角点顺序为
        ``(di,dj,dk)`` 字典序（dk 最快）。
        """
        nx, ny, nz = self._nx, self._ny, self._nz

        # 1) 越界钳制到边界探针坐标。
        if x < 0.0:
            x = 0.0
        elif x > float(nx - 1):
            x = float(nx - 1)
        if y < 0.0:
            y = 0.0
        elif y > float(ny - 1):
            y = float(ny - 1)
        if z < 0.0:
            z = 0.0
        elif z > float(nz - 1):
            z = float(nz - 1)

        # 2) 定位单元下限；维度为 1 时该方向只有一个探针，权重恒在它上面。
        if nx == 1:
            i0 = i1 = 0
            fx = 0.0
        else:
            i0 = math.floor(x)
            top = nx - 2
            if i0 > top:
                i0 = top
            i1 = i0 + 1
            fx = x - i0
        if ny == 1:
            j0 = j1 = 0
            fy = 0.0
        else:
            j0 = math.floor(y)
            top = ny - 2
            if j0 > top:
                j0 = top
            j1 = j0 + 1
            fy = y - j0
        if nz == 1:
            k0 = k1 = 0
            fz = 0.0
        else:
            k0 = math.floor(z)
            top = nz - 2
            if k0 > top:
                k0 = top
            k1 = k0 + 1
            fz = z - k0

        sx, sy = self._sx, self._sy
        base = i0 * sx + j0 * sy + k0
        di = (i1 - i0) * sx
        dj = (j1 - j0) * sy
        dk = k1 - k0

        # 角点编号 c = di_bit*4 + dj_bit*2 + dk_bit 对应的扁平索引。
        ids = (
            base,            # 0: (i0,   j0,   k0)
            base + dk,       # 1: (i0,   j0,   k1)
            base + dj,       # 2: (i0,   j1,   k0)
            base + dj + dk,  # 3: (i0,   j1,   k1)
            base + di,       # 4: (i1,   j0,   k0)
            base + di + dk,  # 5: (i1,   j0,   k1)
            base + di + dj,  # 6: (i1,   j1,   k0)
            base + di + dj + dk,  # 7: (i1,   j1,   k1)
        )

        wx0, wx1 = 1.0 - fx, fx
        wy0, wy1 = 1.0 - fy, fy
        wz0, wz1 = 1.0 - fz, fz
        # 直接按 8 个角点展开乘积：这份列表就是 sample() 暴力累加的权重。
        weights = [
            wx0 * wy0 * wz0,  # 0
            wx0 * wy0 * wz1,  # 1
            wx0 * wy1 * wz0,  # 2
            wx0 * wy1 * wz1,  # 3
            wx1 * wy0 * wz0,  # 4
            wx1 * wy0 * wz1,  # 5
            wx1 * wy1 * wz0,  # 6
            wx1 * wy1 * wz1,  # 7
        ]
        return weights, ids

    def _corner_coords(self, x, y, z):
        """与 ``_locate`` 同定位的 8 个角点的整数坐标 ``(i,j,k)`` 列表。"""
        nx, ny, nz = self._nx, self._ny, self._nz
        if x < 0.0:
            x = 0.0
        elif x > float(nx - 1):
            x = float(nx - 1)
        if y < 0.0:
            y = 0.0
        elif y > float(ny - 1):
            y = float(ny - 1)
        if z < 0.0:
            z = 0.0
        elif z > float(nz - 1):
            z = float(nz - 1)

        i0 = 0 if nx == 1 else min(math.floor(x), nx - 2)
        j0 = 0 if ny == 1 else min(math.floor(y), ny - 2)
        k0 = 0 if nz == 1 else min(math.floor(z), nz - 2)
        i1 = i0 if nx == 1 else i0 + 1
        j1 = j0 if ny == 1 else j0 + 1
        k1 = k0 if nz == 1 else k0 + 1
        return [
            (i0, j0, k0), (i0, j0, k1), (i0, j1, k0), (i0, j1, k1),
            (i1, j0, k0), (i1, j0, k1), (i1, j1, k0), (i1, j1, k1),
        ]

    # ------------------------------------------------------------------ #
    # 公共 API：写入 / 读取探针
    # ------------------------------------------------------------------ #
    def set(self, i, j, k, v):
        """写入探针 ``(i, j, k)`` 的值 ``v``。

        返回 ``True`` 表示值相对旧值发生了变化，``False`` 表示写入相同值。
        索引非法抛 ``GridIndexError``；值非法（NaN/Inf/非数值/bool）抛
        ``ProbeValueError``；维度本身非法在构造时抛 ``GridDimensionError``。
        """
        self._check_index("i", i, self._nx)
        self._check_index("j", j, self._ny)
        self._check_index("k", k, self._nz)

        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ProbeValueError("探针值必须是有限数值，收到 %r" % (v,))
        try:
            fv = float(v)
        except (OverflowError, ValueError):
            raise ProbeValueError("探针值超出可表示范围，收到 %r" % (v,))
        if not math.isfinite(fv):
            raise ProbeValueError("探针值必须有限（不能是 NaN/Inf），收到 %r" % (v,))

        pos = i * self._sx + j * self._sy + k
        changed = self._data[pos] != fv
        self._data[pos] = fv
        return changed

    def get(self, i, j, k):
        """读取探针 ``(i, j, k)`` 的当前值（float）；索引非法抛 GridIndexError。"""
        self._check_index("i", i, self._nx)
        self._check_index("j", j, self._ny)
        self._check_index("k", k, self._nz)
        return self._data[i * self._sx + j * self._sy + k]

    # ------------------------------------------------------------------ #
    # 公共 API：权重与插值
    # ------------------------------------------------------------------ #
    def weights(self, p):
        """返回查询点 ``p`` 的 8 个三线性权重（list[float]，顺序见模块文档）。

        权重为非负且和为 1（浮点误差 ≤ 1e-12）；越界点按钳制后的坐标计算，
        与 :meth:`sample` 完全同源。
        """
        x, y, z = self._check_point(p)
        ws, _ = self._locate(x, y, z)
        return ws

    def corner_coordinates(self, p):
        """返回 ``p`` 所在单元 8 个角点的 ``(i, j, k)`` 整数坐标（与 weights 同序）。"""
        x, y, z = self._check_point(p)
        return self._corner_coords(x, y, z)

    def sample(self, p):
        """三线性插值取值，返回 float。

        实现就是 ``Σ weights(p)[t] · probe_value(corner_t)`` 的逐权重暴力
        累加，因此与用 :meth:`weights` 和网格探针值做的暴力累加一致
        （误差仅来自浮点结合顺序，远小于 1e-9）。越界先钳制，绝不外推；
        空网格返回 0.0。
        """
        x, y, z = self._check_point(p)
        ws, ids = self._locate(x, y, z)
        data = self._data
        total = 0.0
        for w, idx in zip(ws, ids):
            total += w * data[idx]
        return total

    # ------------------------------------------------------------------ #
    # 泄漏抑制
    # ------------------------------------------------------------------ #
    def leak_report(self, p, threshold=None):
        """计算泄漏抑制的完整中间量，供逐点测量与核对。

        返回 dict：
        - ``weights``：回压并重新归一化后的 8 个权重（和为 1）；
        - ``raw_weights``：未经抑制的三线性权重（与 :meth:`weights` 同源）；
        - ``factors``：每个角点的回压系数 ``min(1, threshold/D_i)``；
        - ``edge_pairs``：12 条边对应的角点编号对；
        - ``edge_diffs``：12 条相邻探针边的绝对差值；
        - ``corner_max_diffs``：每个角点关联边的最大差值 ``D_i``；
        - ``suppressed_indices``：实际被回压（factor < 1）的角点编号；
        - ``threshold``：本次使用的阈值；
        - ``raw_value``：普通三线性插值结果；
        - ``suppressed_value``：用抑制后权重做的加权结果。
        """
        x, y, z = self._check_point(p)
        if threshold is None:
            threshold = self._leak_threshold
        else:
            threshold = _as_finite_threshold(threshold)

        ws, ids = self._locate(x, y, z)
        vals = [self._data[idx] for idx in ids]

        edge_diffs = []
        corner_max = [0.0] * 8
        for a, b in _CELL_EDGES:
            d = abs(vals[a] - vals[b])
            edge_diffs.append(d)
            if d > corner_max[a]:
                corner_max[a] = d
            if d > corner_max[b]:
                corner_max[b] = d

        factors = [1.0] * 8
        scaled = [0.0] * 8
        suppressed_indices = []
        for i in range(8):
            dmax = corner_max[i]
            if dmax > threshold:
                factor = threshold / dmax
                factors[i] = factor
                suppressed_indices.append(i)
                scaled[i] = ws[i] * factor
            else:
                scaled[i] = ws[i]

        if not suppressed_indices:
            # 没有任何相邻边超阈值：权重原样返回，保证与 weights(p) 一致。
            out = list(ws)
        else:
            total = 0.0
            for w in scaled:
                total += w
            # total 必为正：被回压角点的原始权重若非零，factor 也恒为正。
            inv = 1.0 / total
            out = [w * inv for w in scaled]

        raw_value = 0.0
        suppressed_value = 0.0
        for i in range(8):
            raw_value += ws[i] * vals[i]
            suppressed_value += out[i] * vals[i]

        return {
            "weights": out,
            "raw_weights": list(ws),
            "factors": factors,
            "edge_pairs": list(_CELL_EDGES),
            "edge_diffs": edge_diffs,
            "corner_max_diffs": corner_max,
            "suppressed_indices": suppressed_indices,
            "threshold": threshold,
            "raw_value": raw_value,
            "suppressed_value": suppressed_value,
        }

    def leak_suppressed(self, p, threshold=None):
        """返回泄漏抑制后的 8 个权重（list[float]，顺序与 :meth:`weights` 一致）。

        规则见模块文档与 :meth:`leak_report`。无相邻探针差值超过阈值时，
        返回值与 :meth:`weights` 完全相同；有抑制时各权重按
        ``w' ∝ w · threshold/D_i`` 回压并归一化，权重和仍为 1。
        """
        return self.leak_report(p, threshold)["weights"]

    def suppressed_sample(self, p, threshold=None):
        """用泄漏抑制后的权重做加权取值，返回 float。"""
        report = self.leak_report(p, threshold)
        return report["suppressed_value"]
