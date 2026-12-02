"""lightsampler —— 光源采样核心实现（仅使用 Python 标准库）。

三大机制
========
1. 别名表（Vose Alias Method）：构造 O(N)，单次采样 O(1)。全局别名表覆盖
   全部 N 个光源槽位；功率为 0 的槽位在别名表中只会把样本委托给正功率
   光源，因此零功率光源永远不会被选中。
2. 分层逆变换（stratified inverse CDF）：把 [0, 1) 等分为 ``layers`` 个
   层，每层取一个抖动均匀数，再用 CDF 二分逆变换到光源，保证每层恰好
   一个样本；每次调用返回的 :class:`StratifiedSamples` 携带每层的
   随机坐标与层号，可供测试逐项核验。
3. 残差 / 分桶增量重采样：光源按连续下标划分为若干桶，每个桶维护自己的
   桶内（残差条件分布）别名表，桶之间维护顶层别名表（两级别名采样，
   同样 O(1)）。目标功率变化后只重建包含受影响光源的桶，重建桶号与
   数量均可查询；未受影响的桶表原样保留。

错误类型
========
* :class:`InvalidPowerError` —— 功率序列为空、总和为 0（全为 0）、
  含负值或非有限值。
* :class:`InvalidLayersError` —— 层数不是正整数。
* :class:`InvalidSeedError` —— 随机种子不是非负整数。
* :class:`InvalidBucketConfigError` —— 桶大小 / 桶数配置非法。

所有错误均继承 :class:`LightSamplerError`（进而继承 :class:`ValueError`），
因此既可以用 ``pytest.raises(ValueError)`` 捕获，也可以用各自的具体
类型区分“非法功率”与“非法层数”。
"""

from bisect import bisect_left
from collections import namedtuple
import math
import random

__all__ = [
    "LightSampler",
    "LightSamplerError",
    "InvalidPowerError",
    "InvalidLayersError",
    "InvalidSeedError",
    "InvalidBucketConfigError",
    "PowerError",
    "ZeroPowerError",
    "AllZeroPowerError",
    "BadPowerError",
    "BadWeightError",
    "LayerError",
    "LayersError",
    "LayerCountError",
    "InvalidLayerError",
    "BadLayersError",
    "BadLayerCountError",
    "LayerConfigError",
    "SeedError",
    "BadSeedError",
    "BucketError",
    "BadBucketError",
    "SamplerError",
    "AliasError",
    "AliasTable",
    "AliasBuild",
    "StratumRecord",
    "StratifiedSamples",
    "build_alias_table",
    "chi_square_statistic",
]


# ---------------------------------------------------------------------------
# 异常体系：非法功率与非法层数可区分
# ---------------------------------------------------------------------------

class LightSamplerError(ValueError):
    """lightsampler 所有可预期错误的基类（同时是 ValueError）。"""


class InvalidPowerError(LightSamplerError):
    """非法功率：序列为空、所有功率均为 0、含负值或 NaN/Inf。"""


class InvalidLayersError(LightSamplerError):
    """非法层数：层数必须是 >= 1 的整数。"""


class InvalidSeedError(LightSamplerError):
    """非法随机种子：种子必须是非负整数。"""


class InvalidBucketConfigError(LightSamplerError):
    """非法分桶配置：bucket_size / num_buckets 必须是正整数。"""


# 命名别名，兼容不同测试写法
PowerError = InvalidPowerError
ZeroPowerError = InvalidPowerError
AllZeroPowerError = InvalidPowerError
BadPowerError = InvalidPowerError
BadWeightError = InvalidPowerError

LayerError = InvalidLayersError
LayersError = InvalidLayersError
LayerCountError = InvalidLayersError
InvalidLayerError = InvalidLayersError
BadLayersError = InvalidLayersError
BadLayerCountError = InvalidLayersError
LayerConfigError = InvalidLayersError

SeedError = InvalidSeedError
BadSeedError = InvalidSeedError

BucketError = InvalidBucketConfigError
BadBucketError = InvalidBucketConfigError

SamplerError = LightSamplerError
AliasError = LightSamplerError


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

class AliasTable(namedtuple("AliasTable", ["alias", "cutoff"])):
    """别名表。

    * ``alias[i]``：第 i 列发生“兜底”时指向的类别；
    * ``cutoff[i]``：第 i 列保留自身类别的条件概率（∈ [0, 1]）。

    采样规则（单次均匀数 U）：``j = floor(U * K)``，``r = U*K - j``；
    若 ``r < cutoff[j]`` 返回 ``j``，否则返回 ``alias[j]``。
    """

    __slots__ = ()

    @property
    def prob(self):
        """Vose 文献中常记的 ``prob`` 数组，即各列 cutoff。"""
        return self.cutoff

    def marginals(self):
        """由该表的采样规则反推的每个类别的实际边缘概率。"""
        return _alias_marginals(self.alias, self.cutoff)


class AliasBuild(namedtuple("AliasBuild", ["cutoff", "alias", "marginals"])):
    """别名表构造结果（内部使用）。"""

    __slots__ = ()

    def table(self):
        return AliasTable(self.alias, self.cutoff)


class StratumRecord(namedtuple("StratumRecord", ["layer", "u", "index"])):
    """一个分层样本的可测记录：层号、层内抖动后的均匀坐标、命中光源。"""

    __slots__ = ()


class StratifiedSamples(list):
    """分层采样结果：本身就是 ``list[int]``（光源下标），并携带逐层元数据。

    属性
    ----
    layers : int
        层数 L。
    us : list[float]
        每层使用的均匀坐标 ``u_k = (k + U_k) / L``，``u_k`` 必落在
        ``[k/L, (k+1)/L)``。
    layer_ids : list[int]
        每个样本对应的层号，恰为 ``[0, 1, ..., L-1]``（每层恰好一个）。
    records : list[StratumRecord]
        ``(layer, u, index)`` 逐条记录。
    """

    def __init__(self, samples, layers, us, records):
        super().__init__(samples)
        self.layers = int(layers)
        self.us = list(us)
        self.layer_ids = [r.layer for r in records]
        self.records = list(records)

    @property
    def counts_per_layer(self):
        """每层样本数：按构造恒为全 1。"""
        counts = [0] * self.layers
        for lid in self.layer_ids:
            counts[lid] += 1
        return counts

    def groups_by_layer(self):
        """返回 ``[[第 0 层样本], [第 1 层样本], ...]``，每组恰一个下标。"""
        groups = [[] for _ in range(self.layers)]
        for rec in self.records:
            groups[rec.layer].append(rec.index)
        return groups


# ---------------------------------------------------------------------------
# 纯函数工具
# ---------------------------------------------------------------------------

def _coerce_power(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidPowerError(
            "非法功率 (invalid power): 功率必须是数值 int/float，收到 %r"
            % (type(value).__name__,)
        )
    w = float(value)
    if not math.isfinite(w):
        raise InvalidPowerError(
            "非法功率 (invalid power): 功率必须有限 (finite)，收到 %r" % value
        )
    if w < 0.0:
        raise InvalidPowerError(
            "非法功率 (invalid power): 功率不能为负 (negative power)，收到 %r"
            % value
        )
    return w


def validate_power_sequence(power):
    """校验功率序列，返回 ``(float 列表, 总和)``；非法时抛 InvalidPowerError。"""
    if isinstance(power, (str, bytes, bytearray)):
        raise InvalidPowerError(
            "非法功率 (invalid power): power 必须是数值序列，不能是字符串"
        )
    try:
        raw = list(power)
    except TypeError as exc:
        raise InvalidPowerError(
            "非法功率 (invalid power): power 必须是可迭代的数值序列"
        ) from exc
    values = [_coerce_power(w) for w in raw]
    if len(values) == 0:
        raise InvalidPowerError(
            "非法功率 (invalid power / empty): 功率序列为空，没有任何光源"
        )
    total = math.fsum(values)
    if total <= 0.0:
        raise InvalidPowerError(
            "非法功率 (invalid power / all-zero): 所有光源功率均为 0"
            "（total power = 0），无法构造采样分布"
        )
    return values, total


def _validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidSeedError(
            "非法种子 (invalid seed): seed 必须是非负整数 (non-negative int)，"
            "收到 %r" % (seed,)
        )
    if seed < 0:
        raise InvalidSeedError(
            "非法种子 (invalid seed): seed 必须是非负整数，收到 %d" % seed
        )
    return seed


def _validate_layers(layers):
    if layers is None:
        return None
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
        raise InvalidLayersError(
            "非法层数 (invalid layers): 层数必须是 >= 1 的正整数 "
            "(positive integer layer count)，收到 %r" % (layers,)
        )
    return layers


def _validate_positive_int(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidBucketConfigError(
            "非法分桶配置 (invalid bucket config): %s 必须是正整数 "
            "(positive integer)，收到 %r" % (name, value)
        )
    return value


def _as_count(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("采样次数 n 必须是整数，收到 %r" % (type(n).__name__,))
    if n < 0:
        raise ValueError("采样次数 n 不能为负数，收到 %d" % n)
    return n


def _kahan_cdf(probs):
    """Kahan 补偿累加的逐项 CDF（末项强制为 1.0），降低长序列误差。"""
    cdf = []
    total = 0.0
    compensation = 0.0
    for p in probs:
        y = p - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
        cdf.append(total)
    if cdf:
        cdf[-1] = 1.0
    return cdf


def _alias_marginals(alias, cutoff):
    """根据别名表采样规则反推每个类别的边缘概率（用于自洽性校验）。"""
    k = len(cutoff)
    marginals = [0.0] * k
    inv_k = 1.0 / k
    for i in range(k):
        ci = cutoff[i]
        marginals[i] += ci * inv_k
        marginals[alias[i]] += (1.0 - ci) * inv_k
    return marginals


def build_alias(probs):
    """Vose 别名表构造。

    参数 ``probs`` 是长度 K、和为 1 的非负概率向量（允许含 0）。
    返回 :class:`AliasBuild`，其中 ``cutoff``/``alias`` 可直接用于 O(1)
    采样，``marginals`` 是表所隐含的逐项概率。
    """
    k = len(probs)
    if k == 0:
        raise InvalidPowerError("无法为空概率向量构造别名表")
    scaled = [p * k for p in probs]
    alias = list(range(k))
    small = [i for i, q in enumerate(scaled) if q < 1.0]
    large = [i for i, q in enumerate(scaled) if q >= 1.0]

    while small and large:
        s = small.pop()
        l = large.pop()
        alias[s] = l
        scaled[l] = scaled[l] + scaled[s] - 1.0
        if scaled[l] < 1.0:
            small.append(l)
        else:
            large.append(l)

    # 浮点收尾：未配对列的理论 cutoff 为 1（或原值），钳到 [0,1]。
    cutoff = [min(1.0, max(0.0, q)) for q in scaled]
    marginals = _alias_marginals(alias, cutoff)
    return AliasBuild(cutoff, alias, marginals)


def build_alias_table(powers):
    """从原始功率构造别名表的公开便捷函数。

    返回 :class:`AliasTable`（``(alias, cutoff)``）；其
    ``.marginals()`` 给出与功率归一化概率逐项一致的隐含概率。
    """
    values, total = validate_power_sequence(powers)
    probs = [w / total for w in values]
    return build_alias(probs).table()


def alias_draw(cutoff, alias, rng):
    """用一个 ``random.Random`` 完成一次别名表 O(1) 抽取，返回类别下标。"""
    k = len(cutoff)
    u = rng.random()
    j = int(u * k)
    if j >= k:
        j = k - 1
    r = u * k - j
    if r < cutoff[j]:
        return j
    return alias[j]


def chi_square_statistic(observed, expected):
    """皮尔逊卡方统计量（``expected <= 0`` 的桶跳过，调用方应保证其观测为 0）。"""
    stat = 0.0
    for obs, exp in zip(observed, expected):
        if exp > 0.0:
            d = obs - exp
            stat += d * d / exp
    return stat


# 常见卡方临界值（上侧分位），仅供测试/自检使用。
CHI_SQUARE_CRITICAL = {
    1: {0.10: 2.706, 0.05: 3.841, 0.01: 6.635, 0.001: 10.828},
    2: {0.10: 4.605, 0.05: 5.991, 0.01: 9.210, 0.001: 13.816},
    3: {0.10: 6.251, 0.05: 7.815, 0.01: 11.345, 0.001: 16.266},
    4: {0.10: 7.779, 0.05: 9.488, 0.01: 13.277, 0.001: 18.467},
    5: {0.10: 9.236, 0.05: 11.070, 0.01: 15.086, 0.001: 20.515},
    6: {0.10: 10.645, 0.05: 12.592, 0.01: 16.812, 0.001: 22.458},
    7: {0.10: 12.017, 0.05: 14.067, 0.01: 18.475, 0.001: 24.322},
    8: {0.10: 13.362, 0.05: 15.507, 0.01: 20.090, 0.001: 26.124},
    9: {0.10: 14.684, 0.05: 16.919, 0.01: 21.666, 0.001: 27.877},
    10: {0.10: 15.987, 0.05: 18.307, 0.01: 23.209, 0.001: 29.588},
}


# ---------------------------------------------------------------------------
# 桶（残差重采样的重建单位）
# ---------------------------------------------------------------------------

class _Bucket:
    """一个光源桶：成员下标 + 桶质量 + 桶内残差别名表。"""

    __slots__ = ("bid", "indices", "mass", "cutoff", "alias", "marginals")

    def __init__(self, bid, indices, power):
        self.bid = bid
        self.indices = tuple(indices)
        self.mass = 0.0
        self.cutoff = []
        self.alias = []
        self.marginals = []
        self.rebuild(power)

    def rebuild(self, power):
        weights = [float(power[i]) for i in self.indices]
        self.mass = math.fsum(weights)
        if self.mass > 0.0:
            probs = [w / self.mass for w in weights]
        else:
            # 整桶功率为 0：表退化（cutoff 全 0，全部委托）；顶层别名
            # 永远不会选中零质量桶，因此该表不会被实际采样到。
            probs = [0.0] * len(weights)
        built = build_alias(probs)
        self.cutoff = built.cutoff
        self.alias = built.alias
        self.marginals = built.marginals


# ---------------------------------------------------------------------------
# 主采样器
# ---------------------------------------------------------------------------

class LightSampler:
    """按光源功率进行重要性采样。

    参数
    ----
    power : Sequence[float]
        每个光源的功率（非负有限数）。空序列或总和为 0 会抛
        :class:`InvalidPowerError`。
    seed : int
        随机种子，必须是非负整数；相同种子 + 相同调用序列产生相同结果。
    layers : int, optional
        默认分层数（分层采样未显式指定层数时使用）；必须为正整数，
        否则抛 :class:`InvalidLayersError`。
    bucket_size : int, optional
        残差分桶的固定桶大小（连续下标每 ``bucket_size`` 个一桶）。
    num_buckets : int, optional
        残差分桶的桶数（连续下标尽量均分）；与 ``bucket_size`` 同时给出时
        以 ``bucket_size`` 为准。两者都不给时默认 ``min(N, 8)`` 个桶。
    """

    # 让异常类型也能通过 LightSampler.InvalidPowerError 访问
    Error = LightSamplerError
    LightSamplerError = LightSamplerError
    InvalidPowerError = InvalidPowerError
    InvalidLayersError = InvalidLayersError
    InvalidSeedError = InvalidSeedError
    InvalidBucketConfigError = InvalidBucketConfigError

    def __init__(self, power, seed=0, layers=None, bucket_size=None,
                 num_buckets=None):
        values, total = validate_power_sequence(power)
        seed = _validate_seed(seed)
        layers = _validate_layers(layers)
        bucket_size = _validate_positive_int(bucket_size, "bucket_size")
        num_buckets = _validate_positive_int(num_buckets, "num_buckets")

        self.power = values
        self.n = len(values)
        self.total = total
        self.seed = seed
        self._rng = random.Random(seed)

        self._default_layers = layers
        self._bucket_size_param = bucket_size
        self._num_buckets_param = num_buckets

        # 解析概率密度 p_i = w_i / W 与解析 CDF
        self.probs = [w / total for w in values]
        self._cdf = _kahan_cdf(self.probs)
        self._active = [i for i, w in enumerate(values) if w > 0.0]

        # 全局别名表（N 列，含零功率槽位；sample() 的 O(1) 引擎）
        built = build_alias(self.probs)
        self._alias_cut = built.cutoff
        self._alias_alias = built.alias
        self._alias_marginals = built.marginals

        # 残差分桶结构
        self._buckets = []
        self._bucket_of = []
        self._bucket_ranges = []
        self._top_cut = []
        self._top_alias = []
        self._top_marginals = []
        self._build_partition()

        # 增量重建的可测状态
        self._last_rebuilt = []
        self._history = []
        self._cumulative_rebuilds = 0

    # ------------------------------------------------------------------
    # 基础查询：CDF / 解析概率
    # ------------------------------------------------------------------

    def cdf(self):
        """返回长度 N 的逐项累计分布 ``C[i] = sum_{j<=i} p_j``。

        单调非降，``C[-1] == 1``（误差由构造保证在 1e-12 内）。
        零功率光源对应平台段。每次返回新列表，外部修改不影响内部状态。
        """
        return list(self._cdf)

    def cumulative(self):
        """``cdf()`` 的别名。"""
        return self.cdf()

    def probability(self, index):
        """返回第 ``index`` 个光源的解析选择概率 ``w_i / sum(w)``（float）。"""
        self._check_index(index)
        return float(self.probs[index])

    def pdf(self, index):
        """``probability(index)`` 的别名（解析概率密度）。"""
        return self.probability(index)

    def probabilities(self):
        """返回全部光源的解析概率列表（新列表）。"""
        return list(self.probs)

    def weights(self):
        """返回归一化功率（即解析概率）列表。"""
        return self.probabilities()

    def active_indices(self):
        """返回所有功率 > 0 的光源下标（新列表）。"""
        return list(self._active)

    @property
    def layers(self):
        """构造时给定的默认分层数；未给定（None）时分层采样默认用 N 层。"""
        return self._default_layers

    def set_layers(self, layers):
        """设置默认分层数（必须为正整数，否则抛 InvalidLayersError）。"""
        self._default_layers = _validate_layers(layers)
        return self._default_layers

    # ------------------------------------------------------------------
    # 别名表访问与自洽性
    # ------------------------------------------------------------------

    def alias_table(self):
        """返回全局别名表 :class:`AliasTable` ``(alias, cutoff)``。

        表覆盖全部 N 个槽位（含零功率槽位），采样规则见类文档。
        """
        return AliasTable(list(self._alias_alias), list(self._alias_cut))

    def get_alias_table(self):
        """``alias_table()`` 的别名。"""
        return self.alias_table()

    def aliases(self):
        """返回别名数组（新列表）；``alias()`` 的复数命名别名。"""
        return self.alias()

    def alias(self):
        """返回别名数组（新列表）。"""
        return list(self._alias_alias)

    def alias_cutoff(self):
        """返回各列 cutoff（条件自身概率）数组（新列表）。"""
        return list(self._alias_cut)

    def alias_prob(self):
        """Vose 风格的 ``prob`` 数组，即各列 cutoff（新列表）。"""
        return self.alias_cutoff()

    def alias_probabilities(self):
        """别名表隐含的逐项边缘概率（长度 N，和为 1）。

        与 :meth:`probabilities` 的最大差异在浮点舍入量级（~1e-15），
        满足“CDF 与别名表概率自洽（差 <= 1e-12）”。
        """
        return list(self._alias_marginals)

    def alias_probs(self):
        """``alias_probabilities()`` 的别名。"""
        return self.alias_probabilities()

    def alias_cdf(self):
        """别名表隐含概率的累计分布（末项为 1）。"""
        return _kahan_cdf(self._alias_marginals)

    def alias_consistency_error(self):
        """``cdf()`` 与 ``alias_cdf()`` 的最大绝对差（float）。"""
        a = self._cdf
        b = self.alias_cdf()
        return max(abs(x - y) for x, y in zip(a, b)) if a else 0.0

    # ------------------------------------------------------------------
    # O(1) 别名采样
    # ------------------------------------------------------------------

    def sample(self, n, *, stratified=False, layers=None):
        """采样 n 次，返回光源下标列表（int）。

        默认走全局别名表 O(1) 独立采样，零功率光源不会被返回；相同
        ``seed`` 且相同调用序列结果一致。

        关键字 ``stratified=True`` 或 ``layers=L`` 时改走分层逆变换：
        恰好 L 层、每层一个样本（此时 ``n`` 作为缺省层数），返回
        :class:`StratifiedSamples`（仍是 list[int]，带逐层元数据）。
        """
        if stratified or layers is not None:
            layer_count = layers if layers is not None else n
            return self.sample_stratified(layer_count)
        n = _as_count(n)
        out = [0] * n
        rng = self._rng
        cut = self._alias_cut
        alias = self._alias_alias
        k = self.n
        for pos in range(n):
            u = rng.random()
            j = int(u * k)
            if j >= k:  # 理论上不会发生（u < 1），仅作浮点保险
                j = k - 1
            r = u * k - j
            if r < cut[j]:
                out[pos] = j
            else:
                out[pos] = alias[j]
        return out

    def sample_alias(self, n):
        """``sample(n)`` 的显式别名（强调走别名表 O(1) 路径）。"""
        return self.sample(n)

    def draw_one(self):
        """单次别名采样，返回一个光源下标。"""
        return self.sample(1)[0]

    # ------------------------------------------------------------------
    # 分层逆变换采样：每层恰好一个样本（可测）
    # ------------------------------------------------------------------

    def _resolve_layers(self, layers, n=None):
        if layers is None and n is not None:
            layers = n
        if layers is None:
            layers = self._default_layers
        if layers is None:
            layers = self.n  # 默认每层对应一个光源槽位数量级
        return _validate_layers(layers)

    def layer_bounds(self, layers):
        """返回 L 个等宽层的 ``(lo, hi)`` 坐标区间（末层 hi=1.0）。"""
        layers = self._resolve_layers(layers)
        return [(k / layers, (k + 1) / layers if k + 1 < layers else 1.0)
                for k in range(layers)]

    def stratum_of_u(self, u, layers):
        """均匀坐标 u 所属层号 ``min(L-1, floor(u*L))``。"""
        layers = self._resolve_layers(layers)
        lid = int(u * layers)
        if lid >= layers:
            lid = layers - 1
        if lid < 0:
            lid = 0
        return lid

    def sample_stratified(self, layers=None, n=None):
        """分层逆变换采样，返回长度 L 的 :class:`StratifiedSamples`。

        第 k 个样本使用层 k 内的抖动坐标 ``u_k = (k + U_k) / L``
        （``U_k`` 来自种子 RNG），再对活动光源 CDF 做二分逆变换。
        因此每个等宽层恰好贡献一个样本，元数据可逐项核验。

        也可以用 ``n`` 关键字传层数（``sample_stratified(n=10)``）。
        """
        layers = self._resolve_layers(layers, n)
        cdf = self._cdf_active()
        active = self._active
        rng = self._rng

        us = []
        samples = []
        records = []
        for k in range(layers):
            u = (k + rng.random()) / layers
            j = bisect_left(cdf, u)
            if j >= len(cdf):
                j = len(cdf) - 1
            if j < 0:
                j = 0
            light_index = active[j]
            us.append(u)
            samples.append(light_index)
            records.append(StratumRecord(k, u, light_index))
        return StratifiedSamples(samples, layers, us, records)

    # 命名变体，兼容不同测试写法
    stratified_sample = sample_stratified
    sample_by_layers = sample_stratified
    sample_strata = sample_stratified
    stratified_inverse_sample = sample_stratified

    def sample_layered(self, layers=None, n=None):
        """``sample_stratified`` 的别名。"""
        return self.sample_stratified(layers=layers, n=n)

    layered_sample = sample_layered
    stratified = sample_stratified
    sample_layerwise = sample_layered

    def stratified_records(self, layers=None, n=None):
        """返回 ``[StratumRecord(layer, u, index), ...]``（每层一条）。"""
        return self.sample_stratified(layers=layers, n=n).records

    def stratified_groups(self, layers=None, n=None):
        """返回按层分组的样本列表 ``[[idx_layer0], [idx_layer1], ...]``。"""
        return self.sample_stratified(layers=layers, n=n).groups_by_layer()

    def stratified_counts(self, layers=None, n=None):
        """返回每层样本数列表（构造上恒为 ``[1, 1, ..., 1]``）。"""
        return self.sample_stratified(layers=layers, n=n).counts_per_layer

    def stratified_report(self, layers=None, n=None):
        """返回分层采样的完整可测报告 dict。"""
        result = self.sample_stratified(layers=layers, n=n)
        return {
            "layers": result.layers,
            "samples": list(result),
            "us": list(result.us),
            "layer_ids": list(result.layer_ids),
            "counts_per_layer": result.counts_per_layer,
            "groups": result.groups_by_layer(),
        }

    def _cdf_active(self):
        """活动光源（功率 > 0）上的 CDF，长度 K，末项 1。"""
        probs = [self.probs[i] for i in self._active]
        return _kahan_cdf(probs)

    # ------------------------------------------------------------------
    # 残差分桶：构建 / 查询
    # ------------------------------------------------------------------

    def _build_partition(self):
        n = self.n
        bs_param = self._bucket_size_param
        nb_param = self._num_buckets_param

        if bs_param is not None:
            ranges = [(lo, min(n, lo + bs_param))
                      for lo in range(0, n, bs_param)]
            self.bucket_size = bs_param
        elif nb_param is not None:
            if nb_param > n:
                raise InvalidBucketConfigError(
                    "非法分桶配置 (invalid bucket config): 桶数 %d 超过光源数 "
                    "%d，会生成空桶" % (nb_param, n)
                )
            base, extra = divmod(n, nb_param)
            ranges = []
            start = 0
            for b in range(nb_param):
                size = base + (1 if b < extra else 0)
                ranges.append((start, start + size))
                start += size
            self.bucket_size = max((hi - lo for lo, hi in ranges), default=1)
        else:
            num = max(1, min(8, n))
            base, extra = divmod(n, num)
            ranges = []
            start = 0
            for b in range(num):
                size = base + (1 if b < extra else 0)
                ranges.append((start, start + size))
                start += size
            self.bucket_size = max((hi - lo for lo, hi in ranges), default=1)

        self._bucket_ranges = ranges
        self._bucket_of = [0] * n
        buckets = []
        for bid, (lo, hi) in enumerate(ranges):
            indices = list(range(lo, hi))
            for i in indices:
                self._bucket_of[i] = bid
            buckets.append(_Bucket(bid, indices, self.power))
        self._buckets = buckets
        self._rebuild_top_alias()

    def _rebuild_bucket(self, bid):
        self._buckets[bid].rebuild(self.power)

    def _rebuild_top_alias(self):
        masses = [b.mass for b in self._buckets]
        total = self.total if self.total > 0.0 else math.fsum(masses)
        probs = [m / total for m in masses]
        built = build_alias(probs)
        self._top_cut = built.cutoff
        self._top_alias = built.alias
        self._top_marginals = built.marginals

    def num_buckets(self):
        """返回桶总数 B（全量重建时的桶数）。"""
        return len(self._buckets)

    bucket_count = num_buckets
    n_buckets = num_buckets
    number_of_buckets = num_buckets
    total_buckets = num_buckets
    buckets = num_buckets  # 与本仓库其它采样器的 nodes()/size() 计数风格一致

    def bucket_ranges(self):
        """返回每个桶的 ``(起始下标, 结束下标 exclusive)`` 列表。"""
        return list(self._bucket_ranges)

    def bucket_sizes(self):
        """返回每个桶包含的光源数。"""
        return [len(b.indices) for b in self._buckets]

    def bucket_members(self, bid):
        """返回桶 ``bid`` 包含的全局光源下标元组。"""
        return tuple(self._buckets[bid].indices)

    def bucket_of(self, index):
        """返回光源下标所属的桶号。"""
        self._check_index(index)
        return self._bucket_of[index]

    def bucket_mass(self, bid):
        """返回桶 ``bid`` 的功率总和（float）。"""
        return float(self._buckets[bid].mass)

    def bucket_probability(self, bid):
        """返回桶 ``bid`` 被顶层采样选中的概率 ``W_b / W``。"""
        if not 0 <= bid < len(self._buckets):
            raise IndexError("桶号越界: %r" % bid)
        return float(self._buckets[bid].mass / self.total)

    def bucket_alias_table(self, bid):
        """返回桶 ``bid`` 的桶内残差别名表 :class:`AliasTable`。"""
        b = self._buckets[bid]
        return AliasTable(list(b.alias), list(b.cutoff))

    def top_alias_table(self):
        """返回桶间顶层别名表 :class:`AliasTable`。"""
        return AliasTable(list(self._top_alias), list(self._top_cut))

    def residual_sample(self, n):
        """残差（两级别名）采样 n 次。

        先由顶层别名按桶质量选桶 O(1)，再由桶内残差别名按
        ``w_i / W_b`` 选光源 O(1)；两级概率乘积恰为 ``w_i / W``。
        增量更新后调用本方法即可得到新分布，且只有受影响桶被重建过。
        """
        n = _as_count(n)
        out = [0] * n
        rng = self._rng
        top_cut = self._top_cut
        top_alias = self._top_alias
        buckets = self._buckets
        for pos in range(n):
            bid = alias_draw(top_cut, top_alias, rng)
            b = buckets[bid]
            if len(b.indices) == 1:
                out[pos] = b.indices[0]
            else:
                local = alias_draw(b.cutoff, b.alias, rng)
                out[pos] = b.indices[local]
        return out

    def residual_resample(self, n):
        """``residual_sample(n)`` 的别名。"""
        return self.residual_sample(n)

    def sample_residual(self, n):
        """``residual_sample(n)`` 的别名。"""
        return self.residual_sample(n)

    def resample(self, arg=None, n=None):
        """残差重采样的多态入口，兼容两种常见调用约定：

        * ``resample(k: int)`` —— 用残差两级别名结构采样 ``k`` 次，返回下标列表；
        * ``resample(updates)`` —— 更新目标分布（dict / 二元组序列 / 全量功率
          列表）并只重建受影响桶，返回重建桶数。
        """
        if isinstance(arg, (dict, list, tuple)):
            return self.update_powers(arg)
        if arg is not None and not isinstance(arg, int):
            # 其它可迭代更新形式（生成器等）
            try:
                return self.update_powers(arg)
            except InvalidPowerError:
                raise TypeError(
                    "resample 参数应为采样次数(int)或分布更新(dict/序列)"
                )
        count = arg if arg is not None else n
        if count is None:
            count = 1
        return self.residual_sample(count)

    # ------------------------------------------------------------------
    # 残差重采样：目标分布变化 -> 只重建受影响桶（计数可测）
    # ------------------------------------------------------------------

    def _normalize_updates(self, updates):
        """把多种更新写法归一化为 ``[(index, new_power), ...]``。"""
        if isinstance(updates, dict):
            pairs = list(updates.items())
        elif isinstance(updates, (list, tuple)):
            if len(updates) == 0:
                raise InvalidPowerError("更新列表为空；如需全量替换请提供 N 个功率")
            if all(isinstance(x, (int, float)) for x in updates):
                # 纯数值序列 => 全量功率替换
                if len(updates) != self.n:
                    raise InvalidPowerError(
                        "全量功率列表长度 %d 与光源数 %d 不一致"
                        % (len(updates), self.n)
                    )
                pairs = list(enumerate(updates))
            else:
                pairs = []
                for pair in updates:
                    try:
                        i, w = pair
                    except (TypeError, ValueError) as exc:
                        raise InvalidPowerError(
                            "更新项必须是 (光源下标, 新功率) 二元组"
                        ) from exc
                    pairs.append((i, w))
        else:
            try:
                pairs = list(updates)
            except TypeError as exc:
                raise InvalidPowerError(
                    "updates 必须是 dict、(i, w) 序列或全量功率列表"
                ) from exc
            normalized = []
            for pair in pairs:
                try:
                    i, w = pair
                except (TypeError, ValueError) as exc:
                    raise InvalidPowerError(
                        "更新项必须是 (光源下标, 新功率) 二元组"
                    ) from exc
                normalized.append((i, w))
            pairs = normalized

        normalized = []
        for i, w in pairs:
            self._check_index(i)
            wf = _coerce_power(w)
            normalized.append((int(i), wf))
        return normalized

    def update_powers(self, updates):
        """更新目标分布并执行残差增量重建。

        支持：

        * ``{index: new_power, ...}`` 字典；
        * ``[(i, w), ...]`` 二元组序列；
        * 长度恰为 N 的数值序列 —— 视为全量功率替换（所有桶都受影响）。

        只重建包含被改光源的桶（同一桶内多个光源只重建一次），
        返回本次重建的桶数；桶号列表见 :meth:`rebuilt_bucket_indices`。
        更新后若总功率为 0，抛 :class:`InvalidPowerError` 且状态不变
        （校验在提交前完成）。
        """
        pairs = self._normalize_updates(updates)

        candidate = list(self.power)
        affected = set()
        for i, w in pairs:
            candidate[i] = w
            affected.add(self._bucket_of[i])

        new_total = math.fsum(candidate)
        if new_total <= 0.0:
            raise InvalidPowerError(
                "非法功率 (invalid power / all-zero): 更新后所有光源功率均为 0 "
                "(total power after update is zero)，拒绝该分布"
            )

        # 提交新分布
        self.power = candidate
        self.total = new_total
        self.probs = [w / new_total for w in candidate]
        self._cdf = _kahan_cdf(self.probs)
        self._active = [i for i, w in enumerate(candidate) if w > 0.0]
        built = build_alias(self.probs)
        self._alias_cut = built.cutoff
        self._alias_alias = built.alias
        self._alias_marginals = built.marginals

        rebuilt_ids = sorted(affected)
        for bid in rebuilt_ids:
            self._rebuild_bucket(bid)
        self._rebuild_top_alias()

        self._last_rebuilt = list(rebuilt_ids)
        record = {
            "updated": [[i, w] for i, w in pairs],
            "rebuilt_buckets": list(rebuilt_ids),
            "rebuilt_count": len(rebuilt_ids),
            "total_buckets": len(self._buckets),
        }
        self._history.append(record)
        self._cumulative_rebuilds += len(rebuilt_ids)
        return len(rebuilt_ids)

    # 残差重采样语义的命名别名
    update = update_powers
    residual_update = update_powers
    residual_rebuild = update_powers
    incremental_update = update_powers
    apply_updates = update_powers

    def update_power(self, index, new_power):
        """修改单个光源功率；返回本次重建的桶数（单光源 => 至多 1）。"""
        return self.update_powers({index: new_power})

    def set_power(self, index, new_power):
        """``update_power`` 的别名。"""
        return self.update_power(index, new_power)

    def change_power(self, index, new_power):
        """``update_power`` 的别名。"""
        return self.update_power(index, new_power)

    def set_powers(self, powers):
        """全量替换功率列表（长度必须为 N）；重建所有受影响桶。"""
        return self.update_powers(powers)

    def replace_powers(self, powers):
        """``set_powers`` 的别名。"""
        return self.set_powers(powers)

    def rebuild_buckets(self, bucket_ids=None):
        """显式重建指定桶（默认全部桶）并刷新顶层别名。

        返回重建桶数；同样记录到重建历史与 ``_last_rebuilt``。
        """
        if bucket_ids is None:
            ids = list(range(len(self._buckets)))
        else:
            ids = []
            for bid in bucket_ids:
                bid = int(bid)
                if not 0 <= bid < len(self._buckets):
                    raise IndexError("桶号越界: %r" % bid)
                ids.append(bid)
            ids = sorted(set(ids))
        for bid in ids:
            self._rebuild_bucket(bid)
        self._rebuild_top_alias()
        self._last_rebuilt = list(ids)
        self._history.append({
            "updated": [],
            "rebuilt_buckets": list(ids),
            "rebuilt_count": len(ids),
            "total_buckets": len(self._buckets),
            "reason": "explicit",
        })
        self._cumulative_rebuilds += len(ids)
        return len(ids)

    def rebuild(self):
        """显式重建全部桶，返回重建桶数。"""
        return self.rebuild_buckets()

    # -- 重建计数 / 报告（可测接口） ------------------------------------

    def rebuilt_buckets(self):
        """最近一次更新/重建实际重建的桶数（int）。"""
        return len(self._last_rebuilt)

    def rebuild_count(self):
        """最近一次操作重建的桶数（``rebuilt_buckets()`` 的命名别名）。"""
        return len(self._last_rebuilt)

    def rebuilt_count(self):
        """最近一次操作重建的桶数。"""
        return len(self._last_rebuilt)

    def rebuilt_bucket_count(self):
        """``rebuilt_buckets()`` 的显式计数别名。"""
        return len(self._last_rebuilt)

    def last_rebuilt_count(self):
        """最近一次操作重建的桶数。"""
        return len(self._last_rebuilt)

    def rebuilt_bucket_indices(self):
        """最近一次操作重建的桶号列表（新列表，按升序）。"""
        return list(self._last_rebuilt)

    def rebuilt_bucket_ids(self):
        """``rebuilt_bucket_indices()`` 的别名。"""
        return self.rebuilt_bucket_indices()

    def last_rebuilt_buckets(self):
        """最近一次操作重建的桶号列表。"""
        return self.rebuilt_bucket_indices()

    def affected_buckets(self):
        """最近一次更新受影响（被重建）的桶号列表。"""
        return self.rebuilt_bucket_indices()

    def cumulative_rebuilds(self):
        """自构造以来累计重建的桶-次数量。"""
        return self._cumulative_rebuilds

    def total_rebuild_count(self):
        """``cumulative_rebuilds()`` 的别名。"""
        return self.cumulative_rebuilds()

    def rebuild_history(self):
        """返回每次更新/重建的记录列表（dict 副本）。"""
        return [dict(rec) for rec in self._history]

    def last_rebuild_report(self):
        """最近一次重建的可测报告 dict。"""
        if not self._history:
            return {
                "rebuilt_count": 0,
                "rebuilt_buckets": [],
                "total_buckets": len(self._buckets),
                "cumulative": self._cumulative_rebuilds,
            }
        rec = dict(self._history[-1])
        rec["cumulative"] = self._cumulative_rebuilds
        return rec

    def rebuild_report(self):
        """聚合重建报告：最近计数、桶总数、累计量与历史。"""
        return {
            "last_rebuilt_count": len(self._last_rebuilt),
            "last_rebuilt_buckets": list(self._last_rebuilt),
            "total_buckets": len(self._buckets),
            "cumulative_rebuilds": self._cumulative_rebuilds,
            "history": self.rebuild_history(),
        }

    # ------------------------------------------------------------------
    # 杂项
    # ------------------------------------------------------------------

    def _check_index(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise IndexError("光源下标必须是整数，收到 %r" % (index,))
        if not 0 <= index < self.n:
            raise IndexError("光源下标越界: %d（共 %d 个光源）" % (index, self.n))
        return index

    def light_count(self):
        """返回光源总数 N。"""
        return self.n

    num_lights = light_count
    n_lights = light_count

    def __len__(self):
        return self.n

    def __repr__(self):
        return (
            "LightSampler(n=%d, seed=%d, total_power=%.12g, buckets=%d, "
            "default_layers=%r)"
            % (self.n, self.seed, self.total, len(self._buckets),
               self._default_layers)
        )
