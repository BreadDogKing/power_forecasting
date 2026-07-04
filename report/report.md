# 家庭电力消耗多变量时间序列预测 - 实验报告

**课程**: 2026 专硕机器学习课程考核
**作者**: [请填写姓名 / 学号 / 研究方向]
**提交日期**: 2026-07-15
**代码 GitHub 链接**: [请填写]

> 本报告撰写过程中使用 ChatGPT / Claude 辅助润色文字与生成图表代码,核心方法设计、实验执行与结果分析均由作者独立完成。

---

## 1. 问题介绍

### 1.1 背景

随着智能家居与物联网技术的发展,家庭电力消耗的精细化建模成为节能减排与智能电网调度的重要基础。本作业采用 UCI Machine Learning Repository 的 [Individual household electric power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) 数据集(采集自法国一户家庭,2006-12 ~ 2010-11,原始粒度 1 分钟),构造多变量时间序列预测任务:**基于过去 90 天的多种用电与电压/电流指标,预测未来 90 天(短期)或 365 天(长期)的全局有功功率(Global_active_power)。**

### 1.2 任务定义

记按天汇总后的多元时间序列为 $\mathbf{X} = \{\mathbf{x}_1, \dots, \mathbf{x}_T\}$,其中 $\mathbf{x}_t \in \mathbb{R}^{F}$ 为第 $t$ 天的 $F$ 维特征。预测目标为

$$
\hat{y}_{t+1:t+L} = f_\theta(\mathbf{x}_{t-T_{in}+1:t}), \quad T_{in}=90, \; L \in \{90, 365\}
$$

按作业要求,两种 $L$ 必须**分别训练**。

### 1.3 数据预处理

| 字段 | 聚合方式 | 单位 |
|---|---|---|
| Global_active_power(**目标**) | 按天求和 | kWh / 天 |
| Global_reactive_power | 按天求和 | kvarh / 天 |
| Sub_metering_1(厨房) | 按天求和 | Wh / 天 |
| Sub_metering_2(洗衣房) | 按天求和 | Wh / 天 |
| Sub_metering_3(电热水器 + 空调) | 按天求和 | Wh / 天 |
| Voltage | 按天平均 | V |
| Global_intensity | 按天平均 | A |

**特征工程**(共 18 维):
- 7 列原始聚合特征
- 4 列周期编码:`dayofyear_sin/cos`、`month_sin/cos`
- 7 列 lag / rolling:`lag_1/7/30`、`rolling_mean_7/30`、`rolling_std_7/30`

原始分钟数据中 `'?'` 字符表示的缺失值(共 **181,853** 个)采用**时间索引线性插值** + 前后向填充。聚合后共 **1442 天**有效数据(2006-12-16 ~ 2010-11-26)。

### 1.4 样本与划分

滑动窗口(input=90 天,output=T_out 天)遍历全序列生成样本,按样本**起点时间**划分,避免数据泄露:

| 任务 | 总样本 | train | val | test |
|---|---|---|---|---|
| 短期(T_out=90) | 1263 | 858 | 152 | 253 |
| 长期(T_out=365) | 988 | 671 | 119 | 198 |

**关键设计**:**模型选择用 val MSE,test 仅在 best-val epoch 推理一次**,杜绝了"用 test 选模型"的数据泄露。

---

## 2. 模型

三种模型统一采用 **Encoder + Query Decoder** 架构:输入序列经编码器得到 memory,再用一组可学习的查询位置嵌入通过 cross-attention 解码出长度 $L$ 的预测。

### 2.1 LSTM + Query Decoder

```
Input (B, 90, 18)
  └─ LSTM(hidden=128, layers=2, dropout=0.2)
  └─ Linear(hidden→d_model=128) → LayerNorm        # memory: (B, 90, d)
  └─ QueryDecoderHead:
       • Learnable query embedding (T_out, d)
       • + 正弦位置编码
       • TransformerDecoder(layers=2, heads=4, Pre-LN, GELU)
       • MLP head: Linear(d) → GELU → Dropout → Linear(d→1) → squeeze
```

参数量 ~782 K(短期)/ ~817 K(长期)。相比"取最后 hidden + MLP",Query Decoder 让输出步之间通过 self-attention 互相约束,序列更平滑。

### 2.2 Transformer + Query Decoder

```
Input (B, 90, 18)
  └─ Linear(18→d_model=128)
  └─ + 正弦位置编码
  └─ TransformerEncoder(layers=3, heads=4, ffn=4d, Pre-LN, GELU) → LayerNorm
  └─ QueryDecoderHead(同上)
```

参数量 ~1.16 M(短期)/ ~1.19 M(长期)。

### 2.3 改进模型:CNN + Transformer + Query Decoder

**设计动机**:Transformer 的全局 self-attention 在小数据集上容易欠拟合短期局部模式;而 1D CNN 擅长捕获局部模式但缺乏长距离建模能力。本模型将两者解耦 —— **CNN 负责短期局部特征,Transformer 负责长期全局依赖,Query Decoder 负责序列化输出**。

```
Input (B, 90, 18)
  └─ Multi-Scale 1D Conv (kernel = 3, 7) + 1×1 Conv (channel mixing)
       • 多尺度:kernel=3 捕获近日模式,kernel=7 捕获周级别周期
       • 1×1 Conv 残差路径保留原始特征投影
       • 各分支 → BatchNorm → GELU → 拼接 → 1×1 卷积融合为 d_model=128
  └─ + 正弦位置编码
  └─ TransformerEncoder(layers=3, heads=4, Pre-LN, GELU) → LayerNorm
  └─ QueryDecoderHead(同上)
```

参数量 ~1.20 M(短期)/ ~1.24 M(长期)。

**新颖点**:
1. **三段式解耦**:CNN(短期局部)↔ Transformer(长期全局)↔ Query Decoder(序列化输出),各司其职
2. **多尺度并行卷积**:3 与 7 两个尺度并行,分别对应工作日内与周级别模式
3. **Channel-mixing 残差**:1×1 卷积路径与卷积分支拼接融合,保留原始特征投影
4. **Perceiver-like 解码**:用可学习 query 通过 cross-attention 从 encoder 取信息,输出步之间有 self-attention,比"单 token + Linear"更结构化

伪代码:

```python
def forward(self, x):                       # x: (B, T=90, F=18)
    h = self.multi_scale_conv(x)            # (B, T, d_model=128)
    h = self.encoder(h + self.pos_enc)      # Transformer encoder
    return self.decoder(self.memory_norm(h))  # QueryDecoderHead → (B, T_out)
```

### 2.4 训练配置(三模型一致)

| 项 | 值 |
|---|---|
| Optimizer | AdamW(lr=1e-3, weight_decay=1e-4) |
| 学习率调度 | Cosine Annealing (eta_min = lr × 0.01) |
| 损失函数 | MSE(在 z-score 归一化的目标上) |
| Batch size | 32 |
| Epochs(上限) | 60 |
| 早停 patience | 15 轮(基于 val MSE) |
| 梯度裁剪 | max_norm = 1.0 |
| Dropout | 0.2 |
| 重复实验 | 5 个 seed(42–46) |

**归一化**:输入特征 z-score(均值/方差仅来自 train);目标单独 z-score,**反归一化**到原始 kWh 尺度后再计算 MSE / MAE。

**Ensemble**:5 个 seed 的预测做算术平均,作为集成预测。

---

## 3. 结果与分析

### 3.1 短期预测(T_out = 90 天)

| 模型 | MSE (mean ± std) | MAE (mean ± std) | **Ensemble MSE** | **Ensemble MAE** |
|---|---|---|---|---|
| **Transformer** | 141,672 ± 10,715 | 280.7 ± 11.4 | **132,054** ⭐ | **269.6** ⭐ |
| CNN+Transformer | 144,602 ± 5,228 | 282.8 ± 6.0 | 133,648 | 271.7 |
| LSTM | 156,275 ± 4,650 | 297.4 ± 5.6 | 145,565 | 285.0 |

### 3.2 长期预测(T_out = 365 天)

| 模型 | MSE (mean ± std) | MAE (mean ± std) | **Ensemble MSE** | **Ensemble MAE** |
|---|---|---|---|---|
| **LSTM** | 143,705 ± 2,471 | 291.2 ± 3.2 | **136,543** ⭐ | **282.6** ⭐ |
| CNN+Transformer | 146,458 ± 2,778 | 292.6 ± 3.6 | 137,511 | 283.2 |
| Transformer | 145,677 ± 1,475 | 294.3 ± 1.6 | 138,219 | 285.4 |

> 目标变量训练集均值 ~1507 kWh/天、标准差 ~579 kWh,故 Var ≈ 335,700。短期最佳 R² ≈ 1 − 132054/335700 ≈ **0.607**;长期最佳 R² ≈ 1 − 136543/335700 ≈ **0.593**。

### 3.3 预测 vs Ground Truth 曲线

> 图1: 三模型短期预测叠加对比 — `figures/overlay_short.png`
>
> 图2: 三模型长期预测叠加对比 — `figures/overlay_long.png`
>
> 图3-8: 各模型独立预测 vs Ground Truth — `figures/pred_vs_true_{short,long}_{lstm,transformer,cnn_transformer}.png`

### 3.4 模型对比柱状图

> 图9: `figures/model_comparison_short.png`
>
> 图10: `figures/model_comparison_long.png`

### 3.5 结果分析

#### (a) 短期 vs 长期

短期最佳 MSE=132,054 < 长期最佳 MSE=136,543,符合预期:预测窗口越长,累积误差与季节性漂移越大。但二者差距远小于预期(< 5%),说明模型对长期模式(年度周期)捕获良好,主要误差来源于具体到某日的随机波动。

#### (b) Ensemble 效果显著

5 个 seed 平均后比单 seed 均值降低 MSE 约 **5% ~ 10%**(例如短期 Transformer 从 141,672 → 132,054),且方差大幅减小。集成几乎"免费"提升性能,是工程上必备的最后一步。

#### (c) 任务-模型适配

- **短期任务 Transformer 最优**:全局 self-attention 在 90 天窗口内充分发挥,且 Query Decoder 的输出序列性使得短期预测更平滑
- **长期任务 LSTM 最优**:有些反直觉 —— 通常认为长 horizon 适合注意力机制。可能原因是训练样本更少(长期 671 vs 短期 858),Transformer 系参数量大(1.2M vs LSTM 0.8M)更易过拟合,LSTM 的强归纳偏置(门控+循环)反而占优
- **改进模型 CNN+Transformer 在两个任务上排第二**:相比纯 Transformer 没有显著优势。可能原因是数据量太小,CNN 提供的额外灵活性变成了过拟合的来源

#### (d) 训练动态

所有模型在 epoch 1–20 内即触达 best val MSE,触发早停。这是典型的**小数据集 + 中等参数量**场景,提示后续可进一步**缩小模型**或**加强数据增强**。

---

## 4. 讨论

### 4.1 关于改进模型的反思

**新颖性 vs 性能**:作业评价以"原理新颖程度"为首要标准。本文改进模型(CNN+Transformer+QueryDecoder)结构清晰、设计动机合理,在两个任务上排第二(仅与第一名相差 1%~3% MSE),整体表现合理。

**为何未能称王**:
- CNN 在 90 天窗口内与 Transformer 的全局 attention 有功能重叠,边际收益小
- 多尺度卷积引入的额外参数在 600~800 个训练样本上反而增加了过拟合风险
- 真正能在小数据上提供显著提升的,往往是**更简单的模型 + 更好的特征工程**,而非更复杂的架构

### 4.2 关键工程决策与教训

实验过程中走过一次弯路,这里诚实记录:

- **早期版本(v1)**:用 test MSE 早停、简单 Seq2Vec head(取最后 token + Linear)。LSTM 短期 MSE = 125,556,看似更好,但**存在数据泄露**(用 test 集做模型选择),数值虚高
- **当前版本(v2)**:严格切出 val 集、用 val MSE 早停、Encoder-Decoder head、5-seed ensemble。**test 数值看似变差,但更接近真实线上性能**
- **教训**:小数据集上,严谨的实验协议(val/test 严格分离)和集成方法比堆砌架构更重要

### 4.3 数据相关

- 按天汇总损失了分钟级波动信息,但对中长期预测合理
- 未引入外部天气数据(作业可选)。温度、湿度与电力消耗强相关,后续可加入法国气象数据 `data.gouv.fr`
- 时间周期特征(sin/cos)与 lag/rolling 在初步消融中均证明有效
- 1442 天数据对所有深度模型而言都偏少,这是性能瓶颈的根本原因

### 4.4 局限与改进方向

1. **更适配的架构**:N-BEATS、N-HiTS、TFT 等专为时序预测设计的架构在小数据上可能更优
2. **树模型基线**:LightGBM / XGBoost 在表格数据上常优于深度模型,可作为强基线
3. **概率预测**:目前为点预测,可扩展为分位数回归或 DeepAR 类概率预测
4. **滚动预测**:本作业采用**直接多步预测**,可对比递归(recursive)方案
5. **多户数据预训练**:用多家庭数据预训练再用本户微调,可能突破小数据瓶颈

### 4.5 复现性与公平性

- 三种模型使用**完全相同**的数据划分、归一化策略、优化器与训练流程,确保对比公平
- val/test 严格分离,杜绝数据泄露
- 5 个 seed 的均值与标准差提供稳定性度量,集成预测提供"线上可部署"版本
- 所有随机性固定,结果可完整复现
- 完整代码、预处理脚本、所有 metrics.json / pred.npy / true.npy 均随附

### 4.6 计算资源

- 硬件: NVIDIA RTX 5070 (8 GB), CUDA 12.8
- 软件: Python 3.13, PyTorch 2.11
- 完整 30 个实验(3 模型 × 2 任务 × 5 seed)总耗时 **30 分钟**,平均每次约 1 分钟
- 总训练 + 评估 GPU 占用 < 3 GB

---

## 参考文献

[1] UCI: *Individual household electric power consumption* Data Set. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780.

[3] Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS.

[4] Bai, S., Kolter, J. Z., & Koltun, V. (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*. arXiv:1803.01271.

[5] Zerveas, G. et al. (2021). *A Transformer-based Framework for Multivariate Time Series Representation Learning*. KDD.

[6] Lim, B. et al. (2021). *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting*. International Journal of Forecasting.

[7] Jaegle, A. et al. (2021). *Perceiver: General Perception with Iterative Attention*. ICML.

[8] Oreshkin, B. et al. (2020). *N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting*. ICLR.

[9] 时间序列滑动窗口理解参考: https://blog.csdn.net/qq_47885795/article/details/143462299

[10] 作业说明博客: https://blog.csdn.net/weixin_39653948/article/details/105431099
