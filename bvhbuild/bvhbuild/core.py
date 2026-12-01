"""bvhbuild 核心 API（初始未实现，仅标准库）。"""


class BvhBuild:
    def __init__(self, leaf_max, bins):
        """构造"""
        raise NotImplementedError

    def build(self, tris):
        """构建"""
        raise NotImplementedError

    def nodes(self):
        """节点数"""
        raise NotImplementedError
