# 约束信赖域残差标定

给定残差块、观测尺度和参数界，求稳健最小二乘并报告局部几何；支持多实验共享参数、留出评分和后续测量设计。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q radiusfit examples
python3 -m examples.workflows all
```

`Model` 定义残差块、误差尺度和值域，`solve(model, initial)` 返回最后已接受参数和诊断。`rank_report`、`scan`、`score` 和 `summary` 分别提供局部秩、固定坐标剖面、统一评分与影响诊断。 `JointCalibration.fit` 把各实验参数映射到同一共享向量，支持整实验留出。`local_information` 与 `select_measurements` 用当前稳健权重选择后续观测。

运行单个场景时将 `all` 替换为下面的名称。

| 场景 | 可核对结果 |
| --- | --- |
| `nonlinear` | 接受步下降与轨迹归总一致，残差谷收敛 |
| `box-boundary` | 外部最优点投影到上界并报告投影驻定 |
| `fixed-coordinate` | 固定坐标下其余参数再拟合且剖面代价可闭式复核 |
| `robust-outlier` | Huber 和 SoftL1 恢复稳健估计并分组返回权重 |
| `agreement` | 缩放后解析导数与边界可行差分一致 |
| `mixed-rows` | 两种导数来源在线性化中使用一致列单位 |
| `rank-deficit` | 把依赖列和固定坐标分开 |
| `held-out` | 独立留出组按统一残差代价比较 |
| `callback-limit` | 预算前后分别保留未观测和已知的最后成本 |
| `invalid-trial` | 不可计算后回缩并接受可计算的试步 |
| `infeasible-start` | 在回调前判定起点合法性 |
| `shared-calibration` | 共享参数跨实验恢复，且输出各实验的局部物理坐标 |
| `holdout-experiments` | 整实验留出并独立评分，保留共享参数重拟合和评估调用数 |
| `information-design` | 在预算内挑选能增加局部信息的测量组，记录剩余预算及增益 |
| `contrast-design` | 按指定物理对比量减少预测方差，记录初值、每次的方差降幅与总降幅 |

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
