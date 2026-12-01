# lightsampler

## 题面（可直接粘贴）

光源采样（别名表 + 分层逆变换 + 残差重采样）。约束：必须用别名表做 O(1) 采样并用分层抽样保证每层恰好一个样本（可测）；采样分布与解析概率密度逐项一致（卡方检验通过）；CDF 与别名表概率必须自洽（差 ≤1e-12）；功率为 0 的光源永不选中；必须支持残差重采样——目标分布变化后只重建受影响桶（重建桶数可测且少于全量）；10 万次采样不超过 500 ms；非法功率（全为 0）与非法层数可区分报错。 工作目录为仓库内的 lightsampler/。 验收：cd lightsampler && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd lightsampler && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
