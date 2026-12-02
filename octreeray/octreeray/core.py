"""八叉树光线求交：3D DDA（Amanatides-Woo）逐叶子格遍历 + 空节点跳过。

仅使用 Python 标准库。

结构与语义：
- 根节点覆盖立方体 [0, size]^3；depth 层八叉树，每轴 N = 2**depth 个叶子格。
- 插入点按 floor(p / h)（h = size / N）归入叶子格，格线归高侧，
  立方体最高面钳制到最后一格；八叉树节点按需惰性创建。
- intersect 先用 slab 法做射线-包围盒求交，再用 3D DDA 按 t 递增顺序
  逐叶子格步进；空节点（未创建的子树）直接跳过、不产生访问。
- 叶子内逐点做解析最近接近求交：tc = -((o-p)·d) / |d|^2，
  垂直距离 <= HIT_RADIUS 且 tc >= 0 视为命中，全程取最小 tc。
- 零方向抛 InvalidDirectionError（ValueError 子类，可按类型区分）。
"""

import math

__all__ = ["OctreeRay", "InvalidDirectionError"]

# 点命中的垂直距离容差（与解析求交一致）
HIT_RADIUS = 1e-3
_HIT_RADIUS2 = HIT_RADIUS * HIT_RADIUS


class InvalidDirectionError(ValueError):
    """射线方向为零向量。继承 ValueError，既可按具体类型区分，也兼容 ValueError 捕获。"""


class _Node:
    __slots__ = ("children", "points")

    def __init__(self):
        # 内部节点：children 为长度 8 的列表，空槽位表示该子树不存在（空节点）
        self.children = None
        # 叶子节点：points 为该叶子格内的点列表
        self.points = None


class OctreeRay:
    def __init__(self, size, depth):
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            raise ValueError("size must be a positive number")
        size = float(size)
        if not math.isfinite(size) or size <= 0.0:
            raise ValueError("size must be a positive finite number")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")

        self.size = size
        self.depth = depth
        self.n = 1 << depth
        self.h = size / self.n
        self.root = _Node()
        self._count = 0
        self._visited = 0

    # ------------------------------------------------------------------ #
    # 校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_vec(v, direction=False):
        try:
            x = float(v[0])
            y = float(v[1])
            z = float(v[2])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("expected a 3-component numeric vector") from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError("vector components must be finite")
        if direction and x == 0.0 and y == 0.0 and z == 0.0:
            raise InvalidDirectionError("ray direction must be a non-zero vector")
        return x, y, z

    # ------------------------------------------------------------------ #
    # 插入
    # ------------------------------------------------------------------ #
    def insert(self, p):
        """插入一个点，成功返回 True；NaN / 越界等非法输入抛 ValueError。"""
        x, y, z = self._validate_vec(p)
        size = self.size
        if not (0.0 <= x <= size and 0.0 <= y <= size
                and 0.0 <= z <= size):
            raise ValueError("point is outside the octree cube")

        n, h = self.n, self.h
        last = n - 1
        ix = int(x / h)
        iy = int(y / h)
        iz = int(z / h)
        if ix > last:
            ix = last
        if iy > last:
            iy = last
        if iz > last:
            iz = last

        node = self.root
        shift = self.depth - 1
        for _ in range(self.depth):
            octant = (((ix >> shift) & 1) << 2
                      | ((iy >> shift) & 1) << 1
                      | ((iz >> shift) & 1))
            shift -= 1
            if node.children is None:
                node.children = [None] * 8
                node.points = None
            child = node.children[octant]
            if child is None:
                child = _Node()
                node.children[octant] = child
            node = child

        if node.points is None:
            node.points = []
        node.points.append((x, y, z))
        self._count += 1
        return True

    # ------------------------------------------------------------------ #
    # 光线求交
    # ------------------------------------------------------------------ #
    def intersect(self, o, d):
        """射线 r(t) = o + t*d（t >= 0）与树内点的最近命中参数 t；未命中返回 None。"""
        ox, oy, oz = self._validate_vec(o)
        dx, dy, dz = self._validate_vec(d, direction=True)
        self._visited = 0

        size = self.size

        # ---- slab 法：射线与根立方体求交，得到 [tmin, tmax] ----
        tmin = -math.inf
        tmax = math.inf

        if dx == 0.0:
            if ox < 0.0 or ox > size:
                return None
        else:
            t1 = -ox / dx
            t2 = (size - ox) / dx
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2

        if dy == 0.0:
            if oy < 0.0 or oy > size:
                return None
        else:
            t1 = -oy / dy
            t2 = (size - oy) / dy
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2

        if dz == 0.0:
            if oz < 0.0 or oz > size:
                return None
        else:
            t1 = -oz / dz
            t2 = (size - oz) / dz
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2

        if tmax < tmin or tmax < 0.0:
            return None
        t_start = tmin if tmin > 0.0 else 0.0

        # ---- DDA 初始化：入口所在叶子格 + 各轴步进参数 ----
        n = self.n
        h = self.h
        depth = self.depth
        last = n - 1

        ex = ox + t_start * dx
        ey = oy + t_start * dy
        ez = oz + t_start * dz
        ix = int(ex / h)
        iy = int(ey / h)
        iz = int(ez / h)
        if ix > last:
            ix = last
        if iy > last:
            iy = last
        if iz > last:
            iz = last
        # 入口理论上在立方体内，防御性钳制下界
        if ix < 0:
            ix = 0
        if iy < 0:
            iy = 0
        if iz < 0:
            iz = 0

        if dx > 0.0:
            step_x = 1
            tmax_x = ((ix + 1) * h - ox) / dx
            tdelta_x = h / dx
        elif dx < 0.0:
            step_x = -1
            tmax_x = (ix * h - ox) / dx
            tdelta_x = h / -dx
        else:
            step_x = 0
            tmax_x = math.inf
            tdelta_x = math.inf

        if dy > 0.0:
            step_y = 1
            tmax_y = ((iy + 1) * h - oy) / dy
            tdelta_y = h / dy
        elif dy < 0.0:
            step_y = -1
            tmax_y = (iy * h - oy) / dy
            tdelta_y = h / -dy
        else:
            step_y = 0
            tmax_y = math.inf
            tdelta_y = math.inf

        if dz > 0.0:
            step_z = 1
            tmax_z = ((iz + 1) * h - oz) / dz
            tdelta_z = h / dz
        elif dz < 0.0:
            step_z = -1
            tmax_z = (iz * h - oz) / dz
            tdelta_z = h / -dz
        else:
            step_z = 0
            tmax_z = math.inf
            tdelta_z = math.inf

        dd = dx * dx + dy * dy + dz * dz
        r2 = _HIT_RADIUS2
        root = self.root
        best = math.inf
        visited = 0
        # 射线穿越的格数有上界 3N，硬护栏保证不会越界/死循环
        max_steps = 3 * n + 2

        while 0 <= ix <= last and 0 <= iy <= last and 0 <= iz <= last:
            visited += 1

            # 沿八叉树定位该叶子格；中途遇到空子树即跳过（空节点不访问）
            node = root
            shift = depth - 1
            cx, cy, cz = ix, iy, iz
            for _ in range(depth):
                children = node.children
                if children is None:
                    node = None
                    break
                node = children[(((cx >> shift) & 1) << 2)
                                | (((cy >> shift) & 1) << 1)
                                | ((cz >> shift) & 1)]
                if node is None:
                    break
                shift -= 1

            if node is not None and node.points:
                # 叶子内逐点解析求交，取最小 tc
                for px, py, pz in node.points:
                    vx = ox - px
                    vy = oy - py
                    vz = oz - pz
                    vd = vx * dx + vy * dy + vz * dz
                    tc = -vd / dd
                    if tc >= 0.0:
                        # 垂直距离平方 = |o-p|^2 - (tc*|d|)^2
                        perp2 = (vx * vx + vy * vy + vz * vz) - tc * tc * dd
                        if perp2 <= r2 and tc < best:
                            best = tc

            # DDA 步进：进入 t 最小的下一网格面；
            # 多轴同时打平时必须一起推进，否则会跳过射线贴边经过的格子
            # （例如沿主对角线 (t,t,t) 的射线永远进不了 (k,k,k) 格）
            m = tmax_x
            if tmax_y < m:
                m = tmax_y
            if tmax_z < m:
                m = tmax_z
            tol = 1e-12 * (1.0 + abs(m))
            if tmax_x <= m + tol:
                ix += step_x
                tmax_x += tdelta_x
            if tmax_y <= m + tol:
                iy += step_y
                tmax_y += tdelta_y
            if tmax_z <= m + tol:
                iz += step_z
                tmax_z += tdelta_z

            if visited >= max_steps:
                break

        self._visited = visited
        return None if best == math.inf else best

    # ------------------------------------------------------------------ #
    # 观测接口
    # ------------------------------------------------------------------ #
    def visited(self):
        """最近一次 intersect 中 DDA 进入的叶子格数（每次求交前重置）。"""
        return int(self._visited)

    def point_count(self):
        """已插入点总数。"""
        return int(self._count)
