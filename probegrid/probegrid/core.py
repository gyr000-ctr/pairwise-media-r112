"""probegrid 核心 API（初始未实现，仅标准库）。"""


class ProbeGrid:
    def __init__(self, dims):
        """构造"""
        raise NotImplementedError

    def set(self, i, j, k, v):
        """设探针"""
        raise NotImplementedError

    def sample(self, p):
        """插值取值"""
        raise NotImplementedError
