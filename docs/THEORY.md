# 理论推导

## 估计对象

把归档中的新模型作答向量 \((y_1,\ldots,y_N)\) 当作固定有限总体，\(N=14{,}042\)。设学科数 \(H=57\)，第 \(h\) 科有 \(N_h\) 题。目标是学科等权的准确率

$$
\mu=\frac{1}{H}\sum_{h=1}^H \frac{1}{N_h}\sum_{i\in h}y_i
   =\sum_{i=1}^N w_i y_i,\qquad w_i=\frac{1}{HN_{h(i)}}.
$$

抽样分布只来自被选题目的随机性。多个待评模型允许相关，也可以共享题目。这些模型各自的准确率都有相同的有限总体定义。独立目标集指模型行与历史组不相交。

## 均匀与分层基准

令 \(z_i=Nw_i y_i\)。均匀有放回（WR）和均匀无放回（WOR）都用样本内 \(z_i\) 的平均估计 \(\mu\)。设 \(s_z^2\) 是样本方差（分母 \(n-1\)），两种方差估计分别为 \(s_z^2/n\) 和 \((1-n/N)s_z^2/n\)。增加与估计口径匹配的宏平均 WR 基准，按 \(p_i=w_i\) 取题，此时原始二元得分的样本均值即可估计 \(\mu\)。

分层内实行独立 SRSWOR。令 \(W_h=\sum_{i\in h}w_i=1/H\)，则

$$
\widehat\mu_\mathrm{st}=\sum_h W_h\bar y_h,\qquad
V_d(\widehat\mu_\mathrm{st})=\sum_h W_h^2 (1-n_h/N_h)S_h^2/n_h.
$$

式中 \(S_h^2\) 是有限总体方差，分母 \(N_h-1\)。等额分层让各科样本数尽量接近。给定 \(\sum_h n_h=n\)，连续 Neyman 解为 \(n_h\propto W_h S_h\)，可由拉格朗日乘子或柯西–施瓦茨不等式得到。代码用历史模型层内方差的均值开方估计 \(S_h\)。整数分配保证每层至少抽一题且不超过该层容量，逐份分配给 \(W_h^2 S_h^2/[n_h(n_h+1)]\) 最大的尚未饱和层。单题层的区间计算采用二元总体方差上界 \(N_h/[4(N_h-1)]\)。其余层用样本方差。上界针对方差项，整个 Wald 区间的覆盖率仍需实测。

## 从历史模型和 pilot 构造辅助预测

用历史模型在每题的正确次数 \(c_i\) 和历史模型数 \(L\) 得到 \(p_i^0=(c_i+1)/(L+2)\)。无需 pilot 的模型辅助估计直接使用 \(m_i=p_i^0\)。有 pilot 的方法先抽 \(k=\min(\lfloor n/5\rfloor,50)\) 道不重复的题。令这一集合为 \(P\)，只用这些目标响应拟合带 L2 惩罚的截距

$$
\widehat b=\arg\max_b\left\{\sum_{i\in P}\big[y_i\log m_i(b)+(1-y_i)\log(1-m_i(b))\big]-2b^2\right\},\quad
m_i(b)=\operatorname{logit}^{-1}(\operatorname{logit}p_i^0+b).
$$

将 \(\widehat b\) 量化到间隔 0.02 的固定网格。代码预计算每个网格点的精确总体预测加权和，pilot 残差和待抽题预测使用同一个网格点。量化只定义辅助预测，后续校正直接作用于对应残差。

## 模型辅助估计与两阶段无偏性

对于任何固定辅助向量 \(m\)，用 \(\mu_m=\sum_iw_i m_i\) 加上无偏的残差总量估计即可。无 pilot 的模型辅助 WOR 估计为

$$
\widehat\mu_\mathrm{MA}=\mu_m+\frac{1}{n}\sum_{i\in S}Nw_i(y_i-m_i).
$$

有 pilot 时，条件于 \(P\) 及 \(y_P\)，令 \(A=\{1,\ldots,N\}\setminus P\)、\(t=n-k\)、\(r_i=y_i-m_i\)。先把已经观测到的 pilot 残差精确加入，再在 \(A\) 上用实际概率 \(q_i>0\) 独立有放回抽样 \(I_1,\ldots,I_t\)。Hansen–Hurwitz 校正为

$$
\widehat\mu=\mu_m+\sum_{i\in P}w_i r_i+\frac1t\sum_{j=1}^t \frac{w_{I_j} r_{I_j}}{q_{I_j}}.
$$

因为每个逆概率项的条件期望都是 \(\sum_{i\in A}w_i r_i\)，所以 \(\mathbb E_d[\widehat\mu\mid P,y_P]=\mu\)。再取期望可得无条件设计无偏。无需假定辅助模型正确。pilot 模型辅助 WOR 的最后一项改为剩余总体中 \(|A|w_i r_i\) 的 SRSWOR 样本均值，证明相同，并在方差估计中使用剩余总体的有限总体校正。严格的条件方差只来自第二阶段，因条件估计均值恒为 \(\mu\)。对于 WR，它由 \(w_{I_j}r_{I_j}/q_{I_j}\) 的样本方差除以 \(t\) 估计。重复索引保留在估计与方差计算中，离线成本可以按缓存后的不同索引数量统计。

## 条件残差二阶矩与非均匀设计

给定 \(P,y_P\)，且视 \(y\) 为固定，WR 条件方差为

$$
\frac1t\left[\sum_{i\in A}\frac{w_i^2 r_i^2}{q_i}-
       \left(\sum_{i\in A}w_i r_i\right)^2\right].
$$

在 \(\sum_iq_i=1\) 下，柯西–施瓦茨不等式给出
\(\sum_i w_i^2r_i^2/q_i\ge(\sum_iw_i|r_i|)^2\)。能读取全部目标残差时的 oracle 解为 \(q_i\propto w_i|r_i|\)，零残差点允许概率为零。实际设计用历史迁移信息 \(X_i\) 预测 \(a_i=\mathbb E[r_i^2\mid X_i]\)。对上述条件方差取模型期望，第二项与 \(q\) 无关。对第一项再用同一不等式得到

$$
q_i^\star=\frac{w_i\sqrt{a_i}}{\sum_{\ell\in A}w_\ell\sqrt{a_\ell}}.
$$

估计 \(a_i\) 时，每个历史模型轮流从 \(p_i^0\) 的训练池中排除，使用这行历史标签估计其截距并产生该模型的代理残差。按题平均平方残差，取 80% 逐题均值与 20% 同学科、同难度桶均值，难度用 \(p_i^0\) 的五个等宽桶。用 \(w_i\sqrt{\widehat a_i}\) 归一化后与 10% 的归一化 \(w_i\) 混合，再在 \(A\) 上重归一化。计算实际抽样权重时用这一最终概率。历史残差代理的校准用完整历史行以降低估计噪声，目标则用预算内的短 pilot，两个阶段的误差分布可能不同。这里的最优性针对理想化的 WR 方差目标，实证方法使用带探索概率的历史代理。使用与估计对象同口径的 \(q_i\propto w_i\) 配对基准，可衡量残差概率本身的贡献。

## 模型分差

同一随机设计内重用题目索引，比较两模型时每道题分别支付两次模型–题目评测。相减估计仍有设计无偏性，差值方差为 \(V(\widehat\mu_a)+V(\widehat\mu_b)-2\operatorname{Cov}(\widehat\mu_a,\widehat\mu_b)\)。因此代码同时报告实际配对 MSE 和由经验边际误差分布计算的独立抽样参考 MSE。

## 区间和适用范围

随机设计用 \(\widehat\mu\pm1.96\,\widehat{\mathrm{SE}}\)，保留区间端点的原值。设计无偏是对点估计的有限总体结论。95% Wald 覆盖率是正态近似下的目标，以重复抽样的实测结果核验。固定的历史聚类锚点没有随机化的抽样分布，报告跨模型的 RMSE、MAE 和排序表现。不同模型共用题目和随机数，不能把所有模型×重复次数当成独立样本做置信推断。

## 方法来源

- 学科等权 estimand 与正确率聚类锚点来自 tinyBenchmarks。 [Maia Polo et al., ICML 2024](https://proceedings.mlr.press/v235/maia-polo24a.html)
- Neyman allocation、Hansen–Hurwitz 校正和差分校正均为已有统计工具。 [Neyman 1934](https://doi.org/10.1111/j.2397-2335.1934.tb04184.x) · [Hansen & Hurwitz 1943](https://doi.org/10.1214/aoms/1177731356) · [Angelopoulos et al. 2023](https://doi.org/10.1126/science.adi6000)
- 本项目的应用扩展是历史留一模型残差风险、预算内截距校准与剩余总体概率校正的组合，以及同预算下的估计、模型比较和迁移诊断。
