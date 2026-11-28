# 基于最优子采样的大语言模型高效评测
## Efficient LLM Evaluation via Optimal Subsampling

在 CPU 上重放真实 MMLU 逐题评测。利用历史模型评测结果拟合题目辅助预测，在有限预算下估计新模型的学科等权准确率。主实验涵盖 295 个历史模型、100 个时间留出的目标模型、57 门学科和 14,042 道题。

[技术报告 PDF](output/pdf/llm_subsampling_report.pdf) · [LaTeX 源文件](docs/llm_subsampling_report.tex) · [报告 Markdown 版](docs/REPORT.md) · [理论推导](docs/THEORY.md) · [中英文简历表述](docs/RESUME.md) · [结果总表](results/summary.csv)

500 抽时，最优残差抽样的 RMSE 为 1.60 个百分点，均匀无放回为 3.13，使用相同残差校正的宏平均有放回为 1.70。最优残差抽样的 95% 区间经验覆盖率为 94.96%。在 100 和 200 抽的小预算，历史重建的固定锚点取得更低的 RMSE。

![抽样预算、准确率 RMSE 与区间表现](results/figures/01_accuracy_and_intervals.png)

## 复现

推荐 Python 3.12。以下 PowerShell 命令从仓库根目录运行。准备步骤下载约 86 MiB 的官方归档，验证 SHA-256 后提取 MMLU。实验读取归档响应并使用 NumPy、Pandas、SciPy、Scikit-learn 和 Matplotlib，全程为 CPU 计算。正式结果和图表已随项目提供。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m subsampling.prepare
python -m subsampling.experiment
python -m subsampling.plots --results results/recomputed --output results/recomputed/figures
python -m unittest discover -s tests
```

默认随机种子为 `20241118`，预算为 100、200、500、1,000、2,000，每个随机设计和预算重复 1,000 次。重算结果和图表写入 `results/recomputed/`。直接运行 `python -m subsampling.plots` 可用 `results/` 中归档的结果重生成报告图表。

在 Windows 上用下列命令可快速验证流程。

```powershell
python -m subsampling.experiment --output results/smoke --repeats 10 --budgets 100
python -m subsampling.plots --results results/smoke --output results/smoke/figures
```

如果已下载归档，可用 `python -m subsampling.prepare --archive path/to/lb.pickle`。官方 Git 仓库浅克隆后的相对路径为 `tutorials/data/lb.pickle`。下载和本地输入使用同一固定校验值。已生成的 `data/raw/lb.pickle` 和 `data/processed/mmlu.npz` 可以保留在本地，版本管理默认忽略这两类输入。

## 数据与预算

- 数据来自 tinyBenchmarks 官方的 Open LLM Leaderboard 历史归档。它保存了 `harness_hendrycksTest_<subject>_5` 的二元 `acc`，同一科目内按上游位置对齐。矩阵含 395 个唯一模型 ID 和 5,546,590 个二元单元。归档仅保留压缩后的正确性字段，逐模型提示、各模型运行时软件版本和题目原文无法从此文件逐项复核。 [固定归档](https://raw.githubusercontent.com/felipemaiapolo/tinyBenchmarks/e9a8b1031b0340571beb6c9ca3a27891be09a8fd/tutorials/data/lb.pickle) · [官方 Leaderboard 协议说明](https://huggingface.co/blog/open-llm-leaderboard-mmlu)
- 采用官方训练教程的行顺序，前 100 行为较新的目标模型，其余 295 行用于历史拟合。目标完整响应仅用于真值与误差计算。抽样估计仅索引当轮题目，pilot 拟合仅访问 pilot 标签。模型行独立留出，可能仍存在共用基座、微调或合并关系。 [官方切分教程](https://github.com/felipemaiapolo/tinyBenchmarks/blob/e9a8b1031b0340571beb6c9ca3a27891be09a8fd/tutorials/training_irt.ipynb)
- 标称预算按每个模型的抽数计，pilot 计入其中。WR 允许重复，重复索引保留在统计估计中，结果表另记录不同模型–题目对的数量。离线抽题节省按这个口径衡量。真实性能、延迟和推理成本需要再做在线测量。
- 论文基准用 Scikit-learn MiniBatchKMeans 从 295 个历史模型的正确性向量重建固定锚点，并按簇内题目的宏平均权重聚合。论文发布的官方 100 题面板用了原论文测试模型表现来选种子，本矩阵与其源归档有重叠风险。主表采用历史重建基准，每档一个固定面板，结果只包含跨模型误差和排序。 [论文附录 A、B](https://arxiv.org/html/2402.14992#A2)

## 文件

| 路径 | 用途 |
|---|---|
| `subsampling/prepare.py` | 固定版本数据获取、校验与矩阵构建 |
| `subsampling/designs.py` 和 `experiment.py` | 辅助预测、抽样设计、预算内校准与实验入口 |
| `subsampling/metrics.py` 和 `plots.py` | 汇总指标、配对分析与可复现制图 |
| [data/processed/audit.json](data/processed/audit.json) | 来源与完整性审计 |
| [data/processed/models.csv](data/processed/models.csv) 和 [items.csv](data/processed/items.csv) | 矩阵行列映射、切分和估计权重 |
| [results/summary.csv](results/summary.csv) 和 [per_model.csv](results/per_model.csv) | 宏汇总和逐模型指标，分数用 0–1 比例 |
| [results/pair_summary.csv](results/pair_summary.csv) 和 [per_pair.csv.gz](results/per_pair.csv.gz) | 分差和方向判断汇总，以及逐对数据 |
| [results/rankings.csv](results/rankings.csv) | Spearman 均值和 5% 分位数、Top-10 重合率 |
| [results/transfer.csv](results/transfer.csv) 和 [misspecification.csv](results/misspecification.csv) | 发布者留出和预测误设实验 |
| [results/run.json](results/run.json) 和 [figures/](results/figures/) | 运行参数与可编辑 SVG、PNG 图表 |

## 引用

数据、学科等权口径及锚点方法依据 Maia Polo、Weber、Choshen、Sun、Xu 和 Yurochkin 的 ICML 2024 论文。 [论文](https://proceedings.mlr.press/v235/maia-polo24a.html) · [官方仓库](https://github.com/felipemaiapolo/tinyBenchmarks)
