# octreeray

## 题面（可直接粘贴）

八叉树光线求交（DDA 遍历 + 空节点跳过）。约束：必须用八叉树 + 3D DDA 逐节点遍历，命中点与解析求交 ≤1e-9；命中结果必须是最小 t（与暴力全扫描一致，≤1e-12）；空节点必须被跳过（访问节点数少于全遍历，可测）；射线未命中时返回 None 且不越界访问；1 万次求交不超过 700 ms；非法射线方向（零向量）可区分报错。 工作目录为仓库内的 octreeray/。 验收：cd octreeray && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd octreeray && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
