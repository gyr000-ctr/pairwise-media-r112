"""lightsampler 核心 API（初始未实现，仅标准库）。"""


class LightSampler:
    def __init__(self, power, seed):
        """构造"""
        raise NotImplementedError

    def cdf(self):
        """累计分布"""
        raise NotImplementedError

    def sample(self, n):
        """采样"""
        raise NotImplementedError
