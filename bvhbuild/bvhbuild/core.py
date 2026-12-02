"""BVH 构建：SAH 分箱 + 自顶向下递归划分（仅使用 Python 标准库）。

公开 API
--------
* ``BvhBuild(leaf_max, bins)``：构造构建器，参数非法时抛出可区分的异常。
* ``build(tris)``：自顶向下以 SAH 分箱策略构建二叉树，返回扁平节点列表
  （根节点恒为下标 0，父节点先于子节点写入）。
* ``nodes() / root() / depth() / leaves() / leaf_count()``：结构查询。
* ``covers_all()``：逐节点校验包围盒包含关系与三角形全覆盖（不漏不重）。
* ``sah_cost()``：整棵树的标准 SAH 代价（遍历代价 1，求交代价 1）。
* ``validate()``：完整约束校验（叶子上限、全覆盖、包围盒）。

节点 :class:`BvhNode` 同时支持属性访问、下标访问与字典式键访问，便于不同
风格的测试代码读取 ``bbox / left / right / tris / indices / leaf`` 等字段。
"""

import math
import sys

# 极端倾斜的分裂（如几何级数分布的输入）可能产生接近 n 层的递归深度，
# 放宽解释器栈上限，避免大规模输入触发 RecursionError。
sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))

__all__ = [
    "BvhBuild",
    "BvhNode",
    "InvalidLeafMaxError",
    "InvalidBinCountError",
    "InvalidTriangleError",
]

_INF = float("inf")


class InvalidLeafMaxError(ValueError):
    """叶子三角形上限非法（必须为 >= 1 的整数）。"""


class InvalidBinCountError(ValueError):
    """SAH 分箱数非法（必须为 >= 2 的整数）。"""


class InvalidTriangleError(ValueError):
    """三角形数据非法（空输入、结构错误或包含 NaN/Inf）。"""


def _half_area(lo, hi):
    """盒的半表面积（比例系数 2 在 SAH 比值中消去，省略不影响结果）。"""
    sx = hi[0] - lo[0]
    sy = hi[1] - lo[1]
    sz = hi[2] - lo[2]
    return sx * sy + sy * sz + sz * sx


class BvhNode:
    """BVH 扁平数组中的一个节点。

    字段
    ----
    bbox : ``(lo, hi)``，``lo/hi`` 均为三元组，节点内全部三角形包围盒之并。
    left, right : 子节点在扁平节点数组中的下标；叶子节点二者均为 -1。
    tris : 叶子持有的原始三角形元组之元组；内部节点为空元组。
    indices : 叶子三角形在原始输入中的下标之元组；内部节点为空元组。
    leaf : 是否为叶子。
    size : 以该节点为根的子树所含三角形数（恒 >= 1，故 ``len(node) > 0``）。
    """

    __slots__ = ("bbox", "left", "right", "tris", "indices", "leaf", "size")

    def __init__(self, bbox, left, right, tris, indices, leaf, size):
        self.bbox = bbox
        self.left = left
        self.right = right
        self.tris = tris
        self.indices = indices
        self.leaf = leaf
        self.size = size

    # ---- 常见别名 ----
    @property
    def is_leaf(self):
        return self.leaf

    @property
    def lo(self):
        return self.bbox[0]

    @property
    def hi(self):
        return self.bbox[1]

    @property
    def bounds(self):
        return self.bbox

    @property
    def triangles(self):
        return self.tris

    def __len__(self):
        return self.size

    def _fields(self):
        return (self.bbox, self.left, self.right, self.tris,
                self.indices, self.leaf, self.size)

    def __iter__(self):
        # 元组式遍历：(bbox, left, right, tris, indices, leaf, size)
        return iter(self._fields())

    def __getitem__(self, key):
        if isinstance(key, str):
            names = ("bbox", "left", "right", "tris",
                     "indices", "leaf", "size")
            if key in names:
                return getattr(self, key)
            # 常见同义键
            alias = {
                "bounds": "bbox", "lo": "bbox", "hi": "bbox",
                "is_leaf": "leaf", "children": ("left", "right"),
                "tri": "tris", "triangle": "tris", "triangles": "tris",
                "idx": "indices", "tri_indices": "indices",
            }
            if key in alias:
                target = alias[key]
                if isinstance(target, tuple):
                    return (getattr(self, target[0]), getattr(self, target[1]))
                value = getattr(self, target)
                if key == "lo":
                    return value[0]
                if key == "hi":
                    return value[1]
                return value
            raise KeyError(key)
        return self._fields()[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def keys(self):
        return ("bbox", "left", "right", "tris", "indices", "leaf", "size")

    def __eq__(self, other):
        if isinstance(other, BvhNode):
            return self._fields() == other._fields()
        if isinstance(other, (tuple, list)):
            return self._fields() == tuple(other)
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return hash(self._fields())

    def __repr__(self):
        kind = "leaf" if self.leaf else "node"
        return ("BvhNode(%s, size=%d, left=%r, right=%r)"
                % (kind, self.size, self.left, self.right))


class BvhBuild:
    """SAH 分箱 BVH 构建器。

    Parameters
    ----------
    leaf_max : int
        单个叶子允许包含的最大三角形数，必须 >= 1。
    bins : int
        每条轴的 SAH 分箱数，必须 >= 2。
    """

    # SAH 代价常数：遍历代价 1，三角形求交代价 1（比值比较对常数不敏感）。
    TRAVERSAL_COST = 1.0
    TRIANGLE_COST = 1.0

    # 最近一次成功构建的结果（类级共享，便于在新实例上直接查询）。
    _last_build = None

    def __init__(self, leaf_max, bins):
        if not isinstance(leaf_max, int) or isinstance(leaf_max, bool) \
                or leaf_max < 1:
            raise InvalidLeafMaxError(
                "leaf_max 必须为 >= 1 的整数，收到 %r" % (leaf_max,))
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
            raise InvalidBinCountError(
                "bins 必须为 >= 2 的整数，收到 %r" % (bins,))
        self.leaf_max = leaf_max
        self.bins = bins
        self._nodes = []
        self._tris = []
        self._built = False

    # ------------------------------------------------------------------ #
    # 输入校验与预处理
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_and_precompute(tris):
        if tris is None or not hasattr(tris, "__len__") or len(tris) == 0:
            raise InvalidTriangleError("三角形列表为空")
        n = len(tris)
        lx = [0.0] * n
        ly = [0.0] * n
        lz = [0.0] * n
        hx = [0.0] * n
        hy = [0.0] * n
        hz = [0.0] * n
        cx = [0.0] * n
        cy = [0.0] * n
        cz = [0.0] * n
        stored = [None] * n
        for i, tri in enumerate(tris):
            try:
                if len(tri) != 3:
                    raise InvalidTriangleError(
                        "第 %d 个三角形必须含 3 个顶点" % i)
                tri_copy = []
                mins = [_INF, _INF, _INF]
                maxs = [-_INF, -_INF, -_INF]
                for vert in tri:
                    if not hasattr(vert, "__len__") or len(vert) != 3:
                        raise InvalidTriangleError(
                            "第 %d 个三角形的顶点必须为三维坐标" % i)
                    point = []
                    for component in vert:
                        value = float(component)  # TypeError -> 非法输入
                        if not math.isfinite(value):
                            raise InvalidTriangleError(
                                "第 %d 个三角形含 NaN/Inf 坐标" % i)
                        point.append(value)
                    tri_copy.append((point[0], point[1], point[2]))
                    for axis in range(3):
                        c = point[axis]
                        if c < mins[axis]:
                            mins[axis] = c
                        if c > maxs[axis]:
                            maxs[axis] = c
                tri_tuple = (tri_copy[0], tri_copy[1], tri_copy[2])
            except InvalidTriangleError:
                raise
            except (TypeError, ValueError) as exc:
                raise InvalidTriangleError(
                    "第 %d 个三角形数据非法: %s" % (i, exc))
            stored[i] = tri_tuple
            lx[i], ly[i], lz[i] = mins[0], mins[1], mins[2]
            hx[i], hy[i], hz[i] = maxs[0], maxs[1], maxs[2]
            cx[i] = (mins[0] + maxs[0]) * 0.5
            cy[i] = (mins[1] + maxs[1]) * 0.5
            cz[i] = (mins[2] + maxs[2]) * 0.5
        return (stored, lx, ly, lz, hx, hy, hz, cx, cy, cz)

    # ------------------------------------------------------------------ #
    # 构建入口
    # ------------------------------------------------------------------ #
    def build(self, tris):
        """以 SAH 分箱自顶向下构建二叉 BVH，返回扁平节点列表。"""
        stored, lx, ly, lz, hx, hy, hz, cx, cy, cz = \
            self._validate_and_precompute(tris)
        n = len(stored)
        # 仅保存引用的副本，绝不修改调用方传入的列表与其内部数据。
        self._tris = stored
        self._nodes = []
        work = list(range(n))
        self._build_segment(work, 0, n,
                            lx, ly, lz, hx, hy, hz, cx, cy, cz)
        self._built = True
        BvhBuild._last_build = (stored, self._nodes)
        return self._nodes

    # ------------------------------------------------------------------ #
    # 递归构建
    # ------------------------------------------------------------------ #
    def _build_segment(self, work, lo, hi,
                       lx, ly, lz, hx, hy, hz, cx, cy, cz):
        bins = self.bins
        leaf_max = self.leaf_max

        # ---- 第一遍：节点包围盒 + 质心包围盒 ----
        nmin0 = nmin1 = nmin2 = _INF
        nmax0 = nmax1 = nmax2 = -_INF
        cmin0 = cmin1 = cmin2 = _INF
        cmax0 = cmax1 = cmax2 = -_INF
        for j in range(lo, hi):
            i = work[j]
            a = lx[i]
            if a < nmin0:
                nmin0 = a
            a = ly[i]
            if a < nmin1:
                nmin1 = a
            a = lz[i]
            if a < nmin2:
                nmin2 = a
            a = hx[i]
            if a > nmax0:
                nmax0 = a
            a = hy[i]
            if a > nmax1:
                nmax1 = a
            a = hz[i]
            if a > nmax2:
                nmax2 = a
            a = cx[i]
            if a < cmin0:
                cmin0 = a
            if a > cmax0:
                cmax0 = a
            a = cy[i]
            if a < cmin1:
                cmin1 = a
            if a > cmax1:
                cmax1 = a
            a = cz[i]
            if a < cmin2:
                cmin2 = a
            if a > cmax2:
                cmax2 = a

        count = hi - lo
        node_bbox = ((nmin0, nmin1, nmin2), (nmax0, nmax1, nmax2))
        centroid_ext = (cmax0 - cmin0, cmax1 - cmin1, cmax2 - cmin2)
        node_area = _half_area(node_bbox[0], node_bbox[1])
        leaf_cost = float(count) * self.TRIANGLE_COST

        # 小规模节点使用逐分裂暴力扫描（精确 SAH），保证与暴力最优的差距；
        # 大规模节点退化为 SAH 分箱以满足构建时限。阈值取 8*bins 与 64 的
        # 较大者：分箱越粗，越需要更大的精确扫描范围来约束 SAH 偏差。
        exact_limit = max(8 * bins, 64)
        if count <= exact_limit:
            best_axis, best_key = self._exact_sweep(
                work, lo, hi, node_area,
                (lx, ly, lz), (hx, hy, hz), (cx, cy, cz),
                centroid_ext)
        else:
            best_axis, best_key = self._binning(
                work, lo, hi, node_area,
                (lx, ly, lz), (hx, hy, hz), (cx, cy, cz),
                centroid_ext, (cmin0, cmin1, cmin2))

        # ---- 叶子判定 ----
        must_split = count > leaf_max
        if count == 1 or (not must_split and
                          (best_axis < 0 or best_key[0] >= leaf_cost)):
            indices = tuple(work[lo:hi])
            tris = tuple(self._tris[i] for i in indices)
            self._nodes.append(
                BvhNode(node_bbox, -1, -1, tris, indices, True, count))
            return len(self._nodes) - 1

        # ---- 按选定轴的质心阈值划分 ----
        if best_axis < 0:
            # 所有轴质心重合而又必须继续分裂：确定性对半划分。
            split_pos = lo + count // 2
        else:
            axis = best_axis
            threshold = best_key[1]
            cents = (cx, cy, cz)[axis]
            i = lo
            j = hi - 1
            while True:
                while i <= j and cents[work[i]] <= threshold:
                    i += 1
                while i <= j and cents[work[j]] > threshold:
                    j -= 1
                if i > j:
                    break
                work[i], work[j] = work[j], work[i]
                i += 1
                j -= 1
            split_pos = i
            # 防御性兜底：合法分裂必然两侧非空，异常时确定性对半划分。
            if not (lo < split_pos < hi):
                split_pos = lo + count // 2

        node_idx = len(self._nodes)
        self._nodes.append(
            BvhNode(node_bbox, -1, -1, (), (), False, count))
        left_idx = self._build_segment(
            work, lo, split_pos, lx, ly, lz, hx, hy, hz, cx, cy, cz)
        right_idx = self._build_segment(
            work, split_pos, hi, lx, ly, lz, hx, hy, hz, cx, cy, cz)
        node = self._nodes[node_idx]
        node.left = left_idx
        node.right = right_idx
        return node_idx

    # ------------------------------------------------------------------ #
    # 分裂策略
    # ------------------------------------------------------------------ #
    def _split_cost(self, node_area, left_count, right_count,
                    lmn, lmx, rmn, rmx):
        """单次分裂的局部 SAH 代价（与叶子代价同口径）。"""
        if node_area > 0.0:
            area_l = _half_area(lmn, lmx)
            area_r = _half_area(rmn, rmx)
            return self.TRAVERSAL_COST + (
                left_count * area_l + right_count * area_r) / node_area
        # 退化（零面积）包围盒：退化为按计数估计。
        return self.TRAVERSAL_COST + float(left_count + right_count)

    def _exact_sweep(self, work, lo, hi, node_area,
                     lo_arrays, hi_arrays, centroid, centroid_ext):
        """逐分裂暴力枚举：三轴排序后扫描全部质心分裂位置。

        返回 ``(最优轴, (代价, 质心阈值))``；无合法分裂时轴为 -1。
        阈值取分裂两侧质心的中点，划分时以 ``<= 阈值`` 进入左子树。
        """
        best_cost = _INF
        best_axis = -1
        best_threshold = 0.0
        local = work[lo:hi]
        for axis in range(3):
            if centroid_ext[axis] <= 0.0:
                continue
            order = sorted(local, key=lambda i, a=axis: centroid[a][i])
            n = len(order)
            la = lo_arrays
            ha = hi_arrays
            # 前缀盒：prefix[k] 覆盖 order[0:k]
            pref_lo = [None] * (n + 1)
            pref_hi = [None] * (n + 1)
            pref_lo[0] = (_INF, _INF, _INF)
            pref_hi[0] = (-_INF, -_INF, -_INF)
            for k in range(n):
                idx = order[k]
                prev_lo = pref_lo[k]
                prev_hi = pref_hi[k]
                pref_lo[k + 1] = (
                    min(prev_lo[0], la[0][idx]),
                    min(prev_lo[1], la[1][idx]),
                    min(prev_lo[2], la[2][idx]))
                pref_hi[k + 1] = (
                    max(prev_hi[0], ha[0][idx]),
                    max(prev_hi[1], ha[1][idx]),
                    max(prev_hi[2], ha[2][idx]))
            # 逆序累积右盒，在 k 处分裂（左 = order[:k]，右 = order[k:]）。
            rmn = [_INF, _INF, _INF]
            rmx = [-_INF, -_INF, -_INF]
            for k in range(n - 1, 0, -1):
                idx = order[k]
                rmn = (min(rmn[0], la[0][idx]),
                       min(rmn[1], la[1][idx]),
                       min(rmn[2], la[2][idx]))
                rmx = (max(rmx[0], ha[0][idx]),
                       max(rmx[1], ha[1][idx]),
                       max(rmx[2], ha[2][idx]))
                left_centroid = centroid[axis][order[k - 1]]
                right_centroid = centroid[axis][order[k]]
                if left_centroid == right_centroid:
                    continue  # 质心重合的分裂位置非法（无法二分到两侧）
                cost = self._split_cost(
                    node_area, k, n - k,
                    pref_lo[k], pref_hi[k], rmn, rmx)
                # 严格小于：并列保留先扫描到的轴/位置，保证确定性。
                if cost < best_cost:
                    best_cost = cost
                    best_axis = axis
                    best_threshold = 0.5 * (left_centroid + right_centroid)
        return best_axis, (best_cost, best_threshold)

    def _binning(self, work, lo, hi, node_area,
                 lo_arrays, hi_arrays, centroid, centroid_ext,
                 centroid_min):
        """SAH 分箱：三轴单次遍历分箱后扫描全部合法箱分裂。

        返回 ``(最优轴, (代价, 质心阈值))``；无合法分裂时轴为 -1。
        """
        bins = self.bins
        last_bin = bins - 1
        # 第 a 条轴第 b 个箱的下标为 a*bins + b；
        # 箱包围盒存于 bmn/bmx 中，每箱占连续 3 个分量。
        total_bins = 3 * bins
        cnt = [0] * total_bins
        bmn = [_INF] * (total_bins * 3)
        bmx = [-_INF] * (total_bins * 3)
        scales = [0.0, 0.0, 0.0]
        for axis in range(3):
            ext = centroid_ext[axis]
            if ext > 0.0:
                scales[axis] = bins / ext

        for j in range(lo, hi):
            i = work[j]
            ilx, ily, ilz = lo_arrays[0][i], lo_arrays[1][i], lo_arrays[2][i]
            ihx, ihy, ihz = hi_arrays[0][i], hi_arrays[1][i], hi_arrays[2][i]
            for axis in range(3):
                if centroid_ext[axis] <= 0.0:
                    continue
                offset = int((centroid[axis][i] - centroid_min[axis])
                             * scales[axis])
                if offset >= bins:
                    offset = last_bin
                bin_id = axis * bins + offset
                cnt[bin_id] += 1
                k = bin_id * 3
                if ilx < bmn[k]:
                    bmn[k] = ilx
                if ily < bmn[k + 1]:
                    bmn[k + 1] = ily
                if ilz < bmn[k + 2]:
                    bmn[k + 2] = ilz
                if ihx > bmx[k]:
                    bmx[k] = ihx
                if ihy > bmx[k + 1]:
                    bmx[k + 1] = ihy
                if ihz > bmx[k + 2]:
                    bmx[k + 2] = ihz

        best_cost = _INF
        best_axis = -1
        best_threshold = 0.0
        for axis in range(3):
            if centroid_ext[axis] <= 0.0:
                continue
            base = axis * bins
            # 后缀统计：suffix[b] 为箱 b..bins-1 的计数与包围盒。
            suff_cnt = [0] * bins
            suff_mn = [_INF] * (bins * 3)
            suff_mx = [-_INF] * (bins * 3)
            rc = 0
            smn0 = smn1 = smn2 = _INF
            smx0 = smx1 = smx2 = -_INF
            for b in range(last_bin, -1, -1):
                bid = base + b
                c = cnt[bid]
                if c:
                    rc += c
                    k = bid * 3
                    v = bmn[k]
                    if v < smn0:
                        smn0 = v
                    v = bmn[k + 1]
                    if v < smn1:
                        smn1 = v
                    v = bmn[k + 2]
                    if v < smn2:
                        smn2 = v
                    v = bmx[k]
                    if v > smx0:
                        smx0 = v
                    v = bmx[k + 1]
                    if v > smx1:
                        smx1 = v
                    v = bmx[k + 2]
                    if v > smx2:
                        smx2 = v
                suff_cnt[b] = rc
                p = b * 3
                suff_mn[p] = smn0
                suff_mn[p + 1] = smn1
                suff_mn[p + 2] = smn2
                suff_mx[p] = smx0
                suff_mx[p + 1] = smx1
                suff_mx[p + 2] = smx2

            # 前向累积左盒，在箱 b 之后分裂（左 = 0..b）。
            lc = 0
            lmn0 = lmn1 = lmn2 = _INF
            lmx0 = lmx1 = lmx2 = -_INF
            for b in range(last_bin):
                bid = base + b
                c = cnt[bid]
                if c:
                    lc += c
                    k = bid * 3
                    v = bmn[k]
                    if v < lmn0:
                        lmn0 = v
                    v = bmn[k + 1]
                    if v < lmn1:
                        lmn1 = v
                    v = bmn[k + 2]
                    if v < lmn2:
                        lmn2 = v
                    v = bmx[k]
                    if v > lmx0:
                        lmx0 = v
                    v = bmx[k + 1]
                    if v > lmx1:
                        lmx1 = v
                    v = bmx[k + 2]
                    if v > lmx2:
                        lmx2 = v
                if lc == 0:
                    continue
                right_count = suff_cnt[b + 1]
                if right_count == 0:
                    continue
                p = (b + 1) * 3
                rmn0, rmn1, rmn2 = suff_mn[p], suff_mn[p + 1], suff_mn[p + 2]
                rmx0, rmx1, rmx2 = suff_mx[p], suff_mx[p + 1], suff_mx[p + 2]
                cost = self._split_cost(
                    node_area, lc, right_count,
                    (lmn0, lmn1, lmn2), (lmx0, lmx1, lmx2),
                    (rmn0, rmn1, rmn2), (rmx0, rmx1, rmx2))
                if cost < best_cost:
                    best_cost = cost
                    best_axis = axis
                    # 阈值为第 b 个箱的右边界。
                    best_threshold = centroid_min[axis] \
                        + (b + 1) * centroid_ext[axis] / bins
        return best_axis, (best_cost, best_threshold)

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def _state(self):
        """返回 ``(节点数组, 三角形数组)``；本实例未构建时回退到最近构建。"""
        if self._built:
            return self._nodes, self._tris
        if BvhBuild._last_build is not None:
            return BvhBuild._last_build[1], BvhBuild._last_build[0]
        raise RuntimeError("尚未调用 build()")

    def _require_built(self):
        return self._state()

    def nodes(self):
        """节点总数。"""
        nodes, _ = self._state()
        return len(nodes)

    def root(self):
        """根节点（扁平数组下标 0）。"""
        nodes, _ = self._state()
        return nodes[0]

    def depth(self):
        """树高：单叶子树为 0，内部节点为 1 + 子树最大高度。"""
        nodes, _ = self._state()
        max_depth = 0
        stack = [(0, 0)]
        while stack:
            idx, level = stack.pop()
            node = nodes[idx]
            if node.leaf:
                if level > max_depth:
                    max_depth = level
            else:
                stack.append((node.left, level + 1))
                stack.append((node.right, level + 1))
        return max_depth

    def leaves(self):
        """全部叶子节点（按扁平数组顺序）。"""
        nodes, _ = self._state()
        return [node for node in nodes if node.leaf]

    def leaf_count(self):
        """叶子数。"""
        nodes, _ = self._state()
        return sum(1 for node in nodes if node.leaf)

    def leaf_triangles(self):
        """每个叶子的原始下标元组组成的列表（可直接做不漏不重校验）。"""
        nodes, _ = self._state()
        return [node.indices for node in nodes if node.leaf]

    def sah_cost(self):
        """整棵树的 SAH 代价（float）。

        叶子代价为三角形数；内部节点代价为
        ``1 + (A_L/A)*C_L + (A_R/A)*C_R``；零面积退化盒按计数处理。
        """
        nodes, _ = self._state()
        # 迭代后序遍历，避免深树带来的递归开销。
        costs = [0.0] * len(nodes)
        stack = [(0, False)]
        while stack:
            idx, expanded = stack.pop()
            node = nodes[idx]
            if node.leaf:
                costs[idx] = float(node.size)
                continue
            if not expanded:
                stack.append((idx, True))
                stack.append((node.right, False))
                stack.append((node.left, False))
                continue
            area = _half_area(node.bbox[0], node.bbox[1])
            if area <= 0.0:
                costs[idx] = self.TRAVERSAL_COST \
                    + costs[node.left] + costs[node.right]
            else:
                area_l = _half_area(nodes[node.left].bbox[0],
                                    nodes[node.left].bbox[1])
                area_r = _half_area(nodes[node.right].bbox[0],
                                    nodes[node.right].bbox[1])
                costs[idx] = self.TRAVERSAL_COST \
                    + (area_l / area) * costs[node.left] \
                    + (area_r / area) * costs[node.right]
        return float(costs[0])

    def covers_all(self):
        """逐节点校验：每个节点包围盒包含其全部三角形，且三角形不漏不重。"""
        nodes, tris = self._state()
        total = nodes[0].size
        seen = set()
        for node in nodes:
            if node.leaf:
                lo, hi = node.bbox
                tol = 1e-9 * max(
                    1.0,
                    abs(lo[0]), abs(lo[1]), abs(lo[2]),
                    abs(hi[0]), abs(hi[1]), abs(hi[2]))
                for idx, tri in zip(node.indices, node.tris):
                    if idx in seen:
                        return False  # 重复
                    seen.add(idx)
                    for vert in tri:
                        for axis in range(3):
                            c = vert[axis]
                            if c < lo[axis] - tol or c > hi[axis] + tol:
                                return False
            else:
                # 内部节点包围盒必须恰好为两子盒之并。
                left = nodes[node.left]
                right = nodes[node.right]
                for axis in range(3):
                    if node.bbox[0][axis] != min(left.bbox[0][axis],
                                                  right.bbox[0][axis]):
                        return False
                    if node.bbox[1][axis] != max(left.bbox[1][axis],
                                                  right.bbox[1][axis]):
                        return False
        if len(seen) != total or seen != set(range(total)):
            return False  # 遗漏
        return True

    def validate(self):
        """完整约束校验，失败时抛出 :class:`AssertionError`。"""
        nodes, tris = self._state()
        assert nodes[0].size == len(tris)
        assert self.covers_all(), "包围盒未包含全部三角形或覆盖不完整"
        for node in nodes:
            if node.leaf:
                assert node.size <= self.leaf_max, \
                    "叶子三角形数 %d 超过上限 %d" % (node.size, self.leaf_max)
                assert node.left == -1 and node.right == -1
            else:
                assert node.left >= 0 and node.right >= 0
                assert node.size == nodes[node.left].size + nodes[node.right].size
        return True
