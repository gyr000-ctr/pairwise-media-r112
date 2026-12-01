# bvhbuild

## 题面（可直接粘贴）

BVH 构建（SAH 分箱 + 递归划分）。约束：必须用 SAH 分箱策略自顶向下构建二叉树，所有三角形必须恰好被一个叶子包含（漏/重为 0，可测）；SAH 代价与逐分裂暴力枚举的最优代价差 ≤5%；节点包围盒必须包含其全部三角形（逐节点可测）；叶子三角形数不超过上限；1 万三角形不超过 700 ms；非法叶子上限与非法分箱数可区分报错。 工作目录为仓库内的 bvhbuild/。 验收：cd bvhbuild && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd bvhbuild && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
