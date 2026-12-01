# photonmap

## 题面（可直接粘贴）

光子图（k-d 树 + 半径最近邻查询）。约束：必须构建 k-d 树并用半径搜索做最近邻查询，查询结果与暴力全扫描逐项一致（≤1e-12）；k-d 树深度必须为 floor(log2(n))+1 的平衡范围（可测）；半径内光子数大于 k 时按距离截断（可测）；空图查询返回空列表；10 万光子 × 1 万次查询不超过 800 ms；非法半径与非法 k 可区分报错。 工作目录为仓库内的 photonmap/。 验收：cd photonmap && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd photonmap && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
