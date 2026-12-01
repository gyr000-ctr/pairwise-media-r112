"""octreeray 核心 API（初始未实现，仅标准库）。"""


class OctreeRay:
    def __init__(self, size, depth):
        """构造"""
        raise NotImplementedError

    def insert(self, p):
        """插入点"""
        raise NotImplementedError

    def intersect(self, o, d):
        """求交"""
        raise NotImplementedError
