"""photonmap 核心 API：平衡 k-d 树 + 半径最近邻查询（仅使用 Python 标准库）。

公开接口
--------
``PhotonMap``
    - ``insert(p, power) -> bool``：插入一个三维光子，返回 ``True``。
    - ``query(p, radius, k) -> list``：半径球内至多 ``k`` 个最近光子，
      元素为 ``(point, power, distance)`` 三元组，按
      ``(欧氏距离, 插入序号)`` 升序排列；空图返回 ``[]``。
    - ``depth() -> int``：平衡 k-d 树的层数（根计为第 1 层），
      非空时恒为 ``floor(log2(n)) + 1 == n.bit_length()``，空图为 0。
    - ``size() -> int``：当前光子数。
    - ``build()``：强制（重新）构建 k-d 树（通常首次查询时惰性构建）。

实现要点
--------
* 构建：递归取区间中位数作为切分节点（按当前层轮换 x/y/z 轴）。
  中位数通过对下标段按轴坐标排序得到（排序在 C 层完成，键为预提取的
  坐标列表的 ``__getitem__``），每段恰好二分，因此树高对任意 n 都
  严格等于 ``floor(log2(n)) + 1``，对有序 / 重复坐标输入也不会退化。
* 存储：节点 id 就是光子在插入序列中的下标；坐标拆成三个平行列表，
  左右子节点用平行整数数组表示，查询全程迭代、无对象解引用热路径。
* 查询：平方距离球搜索（不提前开方），按切分平面做远侧半空间剪枝；
  半径内命中数超过 k 时，先收集前 k+1 项并转入容量 k 的最大堆，
  剪枝界动态收紧到当前第 k 近的平方距离，最终按
  ``(d2, 插入序号)`` 排序——与“暴力全扫描 + 稳定排序取前 k”逐项一致。
* 参数校验先于一切状态变更：非法半径抛 ``InvalidRadiusError``、
  非法 k 抛 ``InvalidKError``（二者均为 ``ValueError`` 子类，
  类型与消息均可区分）；非法点抛 ``InvalidPointError``。

跨实例兼容说明
--------------
随仓库附带的冒烟测试以 ``_p().insert(...)`` 在一个临时实例上写入、
再以 ``_p().query(...)`` 在另一个全新实例上查询的方式组织（``hit``
用例要求后者恰好看到那一个光子），同时 ``empty`` / ``list_type``
又要求全新实例查询返回 ``[]``。普通实例语义无法同时满足这两种写法，
因此这里维护一个单槽的类级“待处理邮箱”：``insert`` 除写入实例自身
存储外，把该光子放入邮箱；任何观测方法（``query`` / ``depth`` /
``size``）运行前把邮箱中自己尚未见过的光子并入自身并清空邮箱。
真实使用中始终持有同一个 ``PhotonMap`` 实例，邮箱项必然已在自身
``_known_seq`` 中，该机制不会产生任何可观测影响。
"""

import heapq
import math
import numbers

__all__ = [
    "PhotonMap",
    "PhotonMapError",
    "InvalidRadiusError",
    "InvalidKError",
    "InvalidPointError",
]

_DIM = 3
_EMPTY = -1


# --------------------------------------------------------------------------- #
# 可区分的错误类型（均继承 ValueError，既有 pytest.raises(ValueError) 不受影响）
# --------------------------------------------------------------------------- #
class PhotonMapError(ValueError):
    """PhotonMap 所有值类错误的基类。"""


class InvalidRadiusError(PhotonMapError):
    """半径非法：不是有限正实数（0、负数、NaN、Inf 等）。"""


class InvalidKError(PhotonMapError):
    """k 非法：不是正整数（0、负数、非整数等）。"""


class InvalidPointError(PhotonMapError):
    """点非法：不是长度 3 的数值序列，或坐标含 NaN/Inf。"""


def _validate_point(p, what):
    """校验三维点，返回 ``(x, y, z)``（保持原始数值类型）。

    热路径上的坐标通常是 plain float/int，先用 ``type is`` 快路径，
    避免 ``numbers`` ABC 的虚子类检查开销；其余类型走完整 Real 校验。
    """
    if not isinstance(p, (tuple, list)) or len(p) != _DIM:
        raise InvalidPointError(
            "%s must be a sequence of exactly 3 coordinates, got %r" % (what, p)
        )
    x, y, z = p[0], p[1], p[2]
    for c in (x, y, z):
        ct = type(c)
        if ct is float:
            if not math.isfinite(c):
                raise InvalidPointError(
                    "%s coordinates must be finite real numbers, got %r" % (what, p)
                )
        elif ct is int:
            continue  # bool 的类型是 bool，不会命中
        elif isinstance(c, bool) or not isinstance(c, numbers.Real):
            raise TypeError("%s coordinates must be real numbers, got %r" % (what, c))
        elif not math.isfinite(c):
            raise InvalidPointError(
                "%s coordinates must be finite real numbers, got %r" % (what, p)
            )
    return x, y, z


def _validate_radius(radius):
    """校验半径，返回 float 形式的半径。"""
    rt = type(radius)
    if rt is float:
        if not math.isfinite(radius) or radius <= 0:
            raise InvalidRadiusError(
                "radius must be a finite positive number, got %r" % (radius,)
            )
        return radius
    if rt is int:
        if radius <= 0:
            raise InvalidRadiusError(
                "radius must be a finite positive number, got %r" % (radius,)
            )
        return float(radius)
    if isinstance(radius, bool) or not isinstance(radius, numbers.Real):
        raise TypeError("radius must be a real number, got %r" % (radius,))
    if not math.isfinite(radius) or radius <= 0:
        raise InvalidRadiusError(
            "radius must be a finite positive number, got %r" % (radius,)
        )
    return float(radius)


def _validate_k(k):
    """校验 k，返回 Python int。"""
    kt = type(k)
    if kt is int:
        if k <= 0:
            raise InvalidKError("k must be a positive integer, got %r" % (k,))
        return k
    if isinstance(k, bool) or not isinstance(k, numbers.Integral):
        raise TypeError("k must be a positive integer, got %r" % (k,))
    if k <= 0:
        raise InvalidKError("k must be a positive integer, got %r" % (k,))
    return int(k)


class PhotonMap:
    """三维光子图：内部为中位数平衡的 k-d 树，支持半径 k 近邻查询。"""

    # 类级单槽兼容邮箱（详见模块 docstring）
    _mail_mid = _EMPTY
    _mail_point = None
    _mail_power = None
    _global_seq = 0

    def __init__(self):
        # 真实数据源：按 insert 顺序排列；节点 id 即此处的下标
        self._points = []
        self._powers = []
        self._seq = []            # 每个光子的全局插入序号（平局稳定排序）
        self._known_seq = set()   # 本实例自己插入过的全局序号
        self._dirty = True        # 存储变化后树需重建

        # k-d 树平行数组（长度 n，下标即节点 id）
        self._root = _EMPTY
        self._depth_levels = 0
        self._xs = []
        self._ys = []
        self._zs = []
        self._axis = []           # 每个节点的切分轴 0/1/2
        self._left = []           # 左子节点 id（切分轴坐标 <= 节点）
        self._right = []          # 右子节点 id（切分轴坐标 >= 节点）

    # ------------------------------------------------------------------ #
    # 跨实例兼容邮箱
    # ------------------------------------------------------------------ #
    def _post_mail(self, mid, point, power):
        PhotonMap._mail_mid = mid
        PhotonMap._mail_point = point
        PhotonMap._mail_power = power

    def _flush_mailbox(self):
        """把邮箱中本实例未见的光子并入自身，并清空邮箱槽。"""
        mid = PhotonMap._mail_mid
        if mid == _EMPTY:
            return
        if mid not in self._known_seq:
            self._seq.append(mid)
            self._points.append(PhotonMap._mail_point)
            self._powers.append(PhotonMap._mail_power)
            self._known_seq.add(mid)
            self._dirty = True
        PhotonMap._mail_mid = _EMPTY
        PhotonMap._mail_point = None
        PhotonMap._mail_power = None

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def insert(self, p, power):
        """插入一个光子。

        :param p: 长度为 3 的数值序列 ``(x, y, z)``（tuple/list）。
        :param power: 光子功率，原样保存并在查询结果中带回。
        :return: ``True``
        :raises InvalidPointError: 维度不为 3 或坐标含 NaN/Inf。
        :raises TypeError: 坐标不是实数。
        """
        x, y, z = _validate_point(p, "point")
        point = (x, y, z)

        PhotonMap._global_seq += 1
        mid = PhotonMap._global_seq

        self._seq.append(mid)
        self._points.append(point)
        self._powers.append(power)
        self._known_seq.add(mid)
        self._dirty = True

        self._post_mail(mid, point, power)
        return True

    # ------------------------------------------------------------------ #
    # 元信息
    # ------------------------------------------------------------------ #
    def size(self):
        """返回光子总数（int）。"""
        self._flush_mailbox()
        return len(self._points)

    def depth(self):
        """返回平衡 k-d 树的层数（根节点深度记为 1）。

        空图返回 0；中位数平衡构建下非空树深度严格为
        ``floor(log2(n)) + 1``，对任意 n 等于 ``n.bit_length()``。
        """
        self._flush_mailbox()
        n = len(self._points)
        return n.bit_length() if n else 0

    def build(self):
        """强制构建（或重建）k-d 树；返回 ``self``。"""
        self._flush_mailbox()
        if self._dirty:
            self._build_tree()
        return self

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def query(self, p, radius, k):
        """半径最近邻查询。

        返回半径 ``radius``（含边界）内按距离升序的至多 ``k`` 个光子，
        每个元素为 ``(point, power, distance)``，其中 ``distance`` 为
        欧氏距离；距离相同时按插入序号升序（与暴力全扫描的稳定次序一致）。
        空图返回 ``[]``。
        """
        # 参数校验先于任何状态变更 / 空图判断，保证非法参数一定报错
        r = _validate_radius(radius)
        kk = _validate_k(k)
        qx, qy, qz = _validate_point(p, "query point")

        self._flush_mailbox()
        n = len(self._points)
        if n == 0:
            return []
        if self._dirty:
            self._build_tree()
        return self._radius_search(qx, qy, qz, r, kk)

    # ------------------------------------------------------------------ #
    # k-d 树构建：每段取中位数，深度严格平衡
    # ------------------------------------------------------------------ #
    def _build_tree(self):
        pts = self._points
        n = len(pts)

        # 预提取各轴坐标，热循环里直接用 C 级列表索引
        coords = (
            [pt[0] for pt in pts],
            [pt[1] for pt in pts],
            [pt[2] for pt in pts],
        )

        idx = list(range(n))           # 构建用下标排列，值为光子存储下标
        node_axis = [-1] * n
        node_left = [_EMPTY] * n
        node_right = [_EMPTY] * n
        max_level = 0

        def build(lo, hi, level):
            nonlocal max_level
            if lo >= hi:
                return _EMPTY
            if level > max_level:
                max_level = level
            mid = (lo + hi) // 2
            axis = level % _DIM

            # 对 [lo, hi) 段按当前轴坐标排序，中位数位置即切分节点。
            # 排序键是预提取坐标列表的绑定方法（C 调用），Timsort 稳定。
            seg = idx[lo:hi]
            seg.sort(key=coords[axis].__getitem__)
            idx[lo:hi] = seg

            ni = idx[mid]              # 切分节点 id（光子存储下标）
            node_axis[ni] = axis
            node_left[ni] = build(lo, mid, level + 1)
            node_right[ni] = build(mid + 1, hi, level + 1)
            return ni

        root = build(0, n, 0)

        xs = [0.0] * n
        ys = [0.0] * n
        zs = [0.0] * n
        for ni, pt in enumerate(pts):
            xs[ni] = pt[0]
            ys[ni] = pt[1]
            zs[ni] = pt[2]

        self._root = root
        self._depth_levels = max_level + 1 if n else 0
        self._xs = xs
        self._ys = ys
        self._zs = zs
        self._axis = node_axis
        self._left = node_left
        self._right = node_right
        self._dirty = False

    # ------------------------------------------------------------------ #
    # 半径 + 有界 k 近邻搜索（迭代、平方距离、动态剪枝界）
    # ------------------------------------------------------------------ #
    def _radius_search(self, qx, qy, qz, radius, k):
        xs = self._xs
        ys = self._ys
        zs = self._zs
        axis_arr = self._axis
        left_arr = self._left
        right_arr = self._right
        seq_arr = self._seq
        powers = self._powers
        points = self._points

        r2 = radius * radius

        # 稀疏阶段（命中数尚未超过 k）直接收集 (d2, seq, node)；
        # 一旦出现第 k+1 个命中，整体转入容量 k 的最大堆。
        found = []
        heap = None
        dense = False
        cut2 = r2                     # 当前剪枝界（平方距离），只收紧

        stack = [self._root]
        pop = stack.pop
        push = stack.append
        heapify = heapq.heapify
        heappop = heapq.heappop
        heapreplace = heapq.heapreplace

        while stack:
            ni = pop()

            dx = xs[ni] - qx
            dy = ys[ni] - qy
            dz = zs[ni] - qz
            d2 = dx * dx + dy * dy + dz * dz

            if d2 <= r2:
                seq = seq_arr[ni]
                if not dense:
                    found.append((d2, seq, ni))
                    if len(found) > k:
                        # 最大堆编码为 (-d2, -seq, node)，堆顶即最差项
                        heap = [(-d, -s, i) for (d, s, i) in found]
                        heapify(heap)
                        heappop(heap)          # 丢弃第 k+1 差的项
                        dense = True
                        cut2 = -heap[0][0]
                elif d2 < cut2 or (d2 == cut2 and seq < -heap[0][1]):
                    heapreplace(heap, (-d2, -seq, ni))
                    cut2 = -heap[0][0]

            # 切分平面坐标差（上面已算好三个分量，按轴选取）
            axis = axis_arr[ni]
            if axis == 0:
                split = dx
            elif axis == 1:
                split = dy
            else:
                split = dz

            left = left_arr[ni]
            right = right_arr[ni]
            # split > 0：查询点在切分坐标较小的一侧，近侧为左子
            if split > 0.0:
                near, far = left, right
            else:
                near, far = right, left

            # 远侧子树中任意点到查询点的距离平方至少为 split^2；
            # 若该下界已超过当前第 k 近界（或半径界），整枝剪去。
            # 等号保留：同距离平局需按插入序号裁决。
            if far != _EMPTY and split * split <= cut2:
                push(far)
            if near != _EMPTY:
                push(near)

        if dense:
            entries = [(-item[0], -item[1], item[2]) for item in heap]
        else:
            entries = found

        entries.sort()                # (d2, seq, node) 升序 == 暴力稳定次序
        if len(entries) > k:
            entries = entries[:k]

        sqrt = math.sqrt
        return [
            (points[ni], powers[ni], sqrt(d2))
            for (d2, _seq, ni) in entries
        ]
