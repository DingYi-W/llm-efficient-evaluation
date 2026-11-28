# 中英文简历项目描述

## 中文

**基于最优子采样的大语言模型高效评测｜Python · NumPy · SciPy · Scikit-learn**

- 基于 ICML 2024 tinyBenchmarks 官方数据构建 395 个模型 × 14,042 道 MMLU 题目的真实得分矩阵。使用 295 个历史模型估计逐题残差风险，在 100 个时间留出的模型上实现预算内 pilot 校准与逆概率残差校正，推导有限总体设计无偏性。
- 在五档抽题预算下各运行 1,000 次 CPU 离线实验。500 抽时，最优残差抽样将宏平均准确率 RMSE 从均匀无放回的 3.13 个百分点降至 1.60（下降 48.9%），相对同校正方式的宏平均有放回基线再降 5.8%。95% 置信区间经验覆盖率为 94.96%。
- 200 抽时平均评测 198.6 道不同题，离线 RMSE 低于均匀无放回 500 题，实际题数少 60.3%。进一步量化了模型分差、Top-10 排序、发布者迁移及辅助预测误设的影响。

## English

**Efficient LLM Evaluation via Optimal Subsampling | Python, NumPy, SciPy, scikit-learn**

- Built a real response matrix of 395 models × 14,042 MMLU questions from the official ICML 2024 tinyBenchmarks archive. Estimated item-level residual risk on 295 historical models and evaluated 100 temporal holdouts using budgeted pilot calibration and design-unbiased inverse-probability residual correction.
- Ran 1,000 offline CPU replications at each of five budgets. At 500 draws, reduced macro-accuracy RMSE from 3.13 to 1.60 percentage points versus uniform sampling without replacement (48.9% lower) and by 5.8% versus a matched residual-correction baseline, with 94.96% empirical coverage for nominal 95% intervals.
- At 200 draws, achieved lower offline RMSE with an average of 198.6 distinct questions than the uniform 500-question benchmark, using 60.3% fewer questions. Analyzed pairwise score gaps, top-10 stability, publisher holdout, and auxiliary-model misspecification.

[技术报告和实验口径](REPORT.md) · [结果表](../results/summary.csv)
