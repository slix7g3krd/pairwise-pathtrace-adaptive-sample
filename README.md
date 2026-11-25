# pairwise-pathtrace-adaptive-sample

## 领域

游戏、图形与多媒体

## 主题

路径追踪自适应采样

## 说明

方差驱动采样、累积原子写与重投影校验。

初始状态下 `graphics/pathtrace_adaptive.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
