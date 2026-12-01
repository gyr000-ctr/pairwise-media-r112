"""photonmap 核心 API（初始未实现，仅标准库）。"""


class PhotonMap:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def insert(self, p, power):
        """插入"""
        raise NotImplementedError

    def query(self, p, radius, k):
        """查询"""
        raise NotImplementedError
