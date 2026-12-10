# 约束信赖域残差标定

给定残差块、观测误差尺度和参数界，用稳健损失线性化及截断步标定，交付参数、步接受轨迹、活跃约束和局部可辨识性。

## 输入与输出

`Model` 定义残差块、误差尺度和值域，`solve(model, initial)` 返回最后已接受参数和诊断。`rank_report`、`scan`、`score` 和 `summary` 分别提供局部秩、固定坐标剖面、统一评分与影响诊断。

## 计算约定

残差块固定输出维数，目标在标准化残差上聚合。雅可比可按块解析供应或数值计算，后者只在参数界内取值。求解器使用稳健重加权 Gauss–Newton 近似，在参数缩放坐标内求截断共轭梯度步。裁剪后以实际位移复算预测下降。凸二次近似中的驻定与原非线性问题的全局最优属于不同结论。

## 数值及资源边界

回调预算同时计残差和雅可比，半完成的观察不会产生新解。最后一点尚未完成线性化时 `active` 和 `projected_gradient_norm` 为空。`rank_report` 给出局部数值秩，精度依赖模型的尺度和阈值。

## 模块职责

| 模块 | 职责 | 定义 |
| --- | --- | --- |
| `radiusfit/acceptance.py` | Trust-region decision made from separately measured costs. | Decision, assess |
| `radiusfit/agreement.py` | Compare supplied Jacobians to independent feasible numerical probes. | Agreement, compare |
| `radiusfit/blocks.py` | Residual group declarations and scalar error scales. | Block |
| `radiusfit/bounds.py` | Closed parameter intervals, including fixed coordinates. | Bounds |
| `radiusfit/budget.py` | Invocation accounting shared by residual and derivative callbacks. | BudgetExhausted, Budget |
| `radiusfit/cauchy.py` | Steepest-descent fallback for a clipped quadratic trial. | step |
| `radiusfit/comparison.py` | Compare feasible solutions using a shared held-out residual model. | Score, score |
| `radiusfit/controller.py` | Radius updates driven by model agreement and observed boundary use. | updated_radius |
| `radiusfit/curvature.py` | Weighted Gauss-Newton normal operator in solver coordinates. | Curvature |
| `radiusfit/derivatives.py` | Analytic Jacobian handling and normalization. | analytic, scaled_rows |
| `radiusfit/differences.py` | Bound-aware numerical probes using central or one-sided differences. | probe, column, rows |
| `radiusfit/identifiability.py` | Numerical rank and coordinate selection for locally identifiable columns. | RankReport, rank_report |
| `radiusfit/influence.py` | Per-group robust weight and score diagnostics at a feasible point. | Influence, summary |
| `radiusfit/linearize.py` | Assembly of the local weighted least-squares model. | Linearization, linearize |
| `radiusfit/losses.py` | Robust losses returning cost and influence divided by residual. | Quadratic, check_cutoff, Huber, SoftL1 |
| `radiusfit/model.py` | Calibration model and point validation. | Model |
| `radiusfit/objective.py` | Cost and iteratively reweighted residual coefficients. | weights |
| `radiusfit/observations.py` | Collection of normalized residual observations. | InvalidResidual, Observation, observe |
| `radiusfit/pivot.py` | Pivoted modified Gram-Schmidt rank estimate for weighted Jacobian columns. | reveal |
| `radiusfit/profile.py` | Refit nuisance parameters against explicitly fixed coordinate values. | scan |
| `radiusfit/projected.py` | Identify fixed and outward-pointing gradient coordinates. | active, restrict |
| `radiusfit/scales.py` | Change of coordinates between physical and solver units. | validated, to_physical, to_scaled |
| `radiusfit/settings.py` | Validated work limits and tolerances. | Settings |
| `radiusfit/solution.py` | Fit result with the last accepted point and observed termination details. | Solution |
| `radiusfit/solve.py` | Bounded robust trust-region iteration. | solve |
| `radiusfit/steihaug.py` | Truncated conjugate gradients for a projected normal operator. | step |
| `radiusfit/stopping.py` | Termination criteria and explicit report status values. | Status, after_trial |
| `radiusfit/trace.py` | Immutable evidence for each completed trial. | StepRecord |
| `radiusfit/trace_summary.py` | Summarize observed trial agreement and accepted objective reductions. | TraceSummary, summarize |
| `radiusfit/trial.py` | Map a proposal to the feasible box and score its actual displacement. | Trial, trial |
| `radiusfit/truststep.py` | Intersection of a trial direction with a Euclidean trust sphere. | sphere_intersection |
| `radiusfit/vectors.py` | Small vector operations with stable accumulation. | dot, norm, move |
