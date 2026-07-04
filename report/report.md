# 家庭电力消耗多变量时间序列预测 - 实验报告

**课程**: 2026 专硕机器学习课程考核
**作者**: 梁耀文_20255227050
**代码 GitHub 链接**: https://github.com/BreadDogKing/power_forecasting

> 本报告撰写过程中使用 ChatGPT / Claude 辅助润色文字与生成图表代码,核心方法设计、实验执行与结果分析均由作者独立完成。

---

## 1. 问题介绍

### 1.1 背景

随着智能家居与物联网技术的发展,家庭电力消耗的精细化建模成为节能减排、智能电网调度与需求响应的重要基础。本作业采用 UCI Machine Learning Repository 的 [Individual household electric power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) 数据集(采集自法国一户家庭,2006-12 ~ 2010-11,原始粒度 1 分钟),构造多变量时间序列预测任务:**基于过去 90 天的多种用电与电压/电流指标,预测未来 90 天(短期)或 365 天(长期)的全局有功功率(Global_active_power)。**

### 1.2 任务定义

记按天汇总后的多元时间序列为 $\mathbf{X} = \{\mathbf{x}_1, \dots, \mathbf{x}_T\}$,其中 $\mathbf{x}_t \in \mathbb{R}^{F}$ 为第 $t$ 天的 $F$ 维特征。预测目标为

$$
\hat{y}_{t+1:t+L} = f_\theta(\mathbf{x}_{t-T_{in}+1:t}), \quad T_{in}=90, \; L \in \{90, 365\}
$$

按作业要求,两种 $L$ 必须**分别训练**。

### 1.3 数据集统计与 EDA

**原始数据**:`household_power_consumption.txt`,**2,075,259 行**分钟级数据(2006-12-16 17:24 ~ 2010-11-26 21:02)。

**缺失值处理**:原始数据中 `'?'` 字符表示的缺失值共 **181,853** 个(约 0.99%)。处理顺序:
1. 解析为 `NaN`
2. **时间索引线性插值**(`pandas.DataFrame.interpolate(method="time")`)— 比简单前后向填充更平滑
3. 端点 `ffill().bfill()` 兜底

**按天聚合规则**(按作业提示):

| 字段 | 聚合方式 | 单位 | 含义 |
|---|---|---|---|
| Global_active_power(**目标**) | sum | kWh / 天 | 全屋有功功率日总 |
| Global_reactive_power | sum | kvarh / 天 | 全屋无功功率日总 |
| Sub_metering_1 | sum | Wh / 天 | 厨房 |
| Sub_metering_2 | sum | Wh / 天 | 洗衣房 |
| Sub_metering_3 | sum | Wh / 天 | 电热水器 + 空调 |
| Voltage | mean | V | 平均电压 |
| Global_intensity | mean | A | 平均电流 |

聚合后共 **1,442 天**有效数据。目标变量训练集统计:
- **均值**: 1507.5 kWh/天
- **标准差**: 579.1 kWh/天
- **范围**: ~120 ~ ~5000 kWh/天
- **方差**: ≈ 335,700(用于 R² 计算)

**季节性观察**:目标变量呈现明显的年度周期(冬高夏低,符合法国取暖/制冷用电模式)以及周级别周期。

### 1.4 特征工程(共 18 维)

| 类别 | 列名 | 说明 |
|---|---|---|
| 原始聚合(7) | Global_active_power, Global_reactive_power, Sub_metering_1/2/3, Voltage, Global_intensity | 直接来自按天聚合 |
| 周期编码(4) | dayofyear_sin/cos, month_sin/cos | $\sin(2\pi k / T)$ / $\cos(2\pi k / T)$,$T \in \{365, 12\}$ |
| Lag 特征(3) | lag_1, lag_7, lag_30 | 1 / 7 / 30 天前的目标值 |
| 滑动统计(4) | rolling_mean_7/30, rolling_std_7/30 | 过去 7/30 天的滑动均值与方差(用 `shift(1)` 避免泄露) |

Lag / rolling 序列开头的 NaN 用列均值填充,以最大化保留样本数。

### 1.5 样本构造与划分

**滑动窗口**:每个样本 = `[input 90 天 × 18 特征, target T_out 天]`,窗口滑动步长 = 1 天。

**任务/划分**:按样本**起点时间**顺序切分,杜绝数据泄露:

| 任务 | 总样本 | train | val | test |
|---|---|---|---|---|
| 短期(T_out=90) | 1,263 | **858** | 152 | 253 |
| 长期(T_out=365) | 988 | **671** | 119 | 198 |

**关键设计**:
- **模型选择用 val MSE 早停**(patience=15),test **仅在 best-val epoch 推理一次**,杜绝"用 test 选模型"的数据泄露
- 输入特征 z-score 归一化,统计量**仅来自训练集**
- 目标变量单独 z-score,反归一化到原始 kWh 尺度后再计算 MSE / MAE

---

## 2. 模型

三种模型统一采用 **Encoder + Query Decoder** 架构:输入序列经编码器得到 memory,再用一组可学习的查询位置嵌入通过 cross-attention 解码出长度 $L$ 的预测。

### 2.1 公共组件:Query Decoder Head

Perceiver-like 结构,用一段可学习的"查询位置嵌入"(length = $T_{out}$, $d_{model}=128$)从 encoder 输出中通过 cross-attention 提取信息:

$$
\begin{aligned}
\mathbf{Q} &= \text{LearnableEmbed} \in \mathbb{R}^{T_{out} \times d} \\
\mathbf{Q}' &= \mathbf{Q} + \text{PosEnc}(\mathbf{Q}) \\
\mathbf{H}_{dec} &= \text{TransformerDecoder}(\text{tgt}=\mathbf{Q}', \text{memory}=\mathbf{H}_{enc}) \\
\hat{\mathbf{y}} &= \text{MLP}(\mathbf{H}_{dec}) \in \mathbb{R}^{T_{out}}
\end{aligned}
$$

其中 TransformerDecoder 每层包含:target self-attention → cross-attention(to memory) → FFN,均采用 Pre-LayerNorm 配置。

**优势**(相比"取最后 token + Linear"):
- 输出步之间通过 decoder self-attention 互相约束,序列更平滑
- 每个输出步可独立 attend 到 input 的不同时间步,减少信息瓶颈
- 训练时一次性输出 $T_{out}$ 步,无需 autoregressive,速度快

### 2.2 模型 1:LSTM + Query Decoder

```
Input (B, 90, 18)
  └─ LSTM(input=18, hidden=128, layers=2, dropout=0.2)        # 序列编码
  └─ Linear(128 → 128) → LayerNorm                            # 投影 + 归一化
  └─ QueryDecoderHead(d=128, layers=2, heads=4, dropout=0.2)
```

### 2.3 模型 2:Transformer + Query Decoder

```
Input (B, 90, 18)
  └─ Linear(18 → 128)                                          # 输入投影
  └─ + 正弦位置编码
  └─ TransformerEncoder(layers=3, heads=4, ffn=512, Pre-LN, GELU)
  └─ LayerNorm
  └─ QueryDecoderHead(d=128, layers=2, heads=4, dropout=0.2)
```

### 2.4 模型 3(改进):CNN + Transformer + Query Decoder

**设计动机**:Transformer 的全局 self-attention 在小数据集上容易欠拟合短期局部模式;而 1D CNN 擅长捕获局部模式但缺乏长距离建模能力。本模型将两者解耦 —— **多尺度 CNN 负责短期局部特征,Transformer 负责长期全局依赖,Query Decoder 负责序列化输出**。

```
Input (B, 90, 18)
  └─ MultiScaleConv1d(kernels={3, 7}, d_model=128)
       • 两个 1D Conv 分支并行(kernel=3 + kernel=7,各输出 d/2 通道)
       • 每分支 → GELU → BatchNorm1d
       • 拼接 → (B, 90, d)
       • 同时 1×1 Conv 残差路径投影原始 18 维到 d 维
       • 拼接 → 1×1 Conv 融合(2d → d) → Dropout
  └─ + 正弦位置编码
  └─ TransformerEncoder(layers=3, heads=4, Pre-LN, GELU) → LayerNorm
  └─ QueryDecoderHead(d=128, layers=2, heads=4, dropout=0.2)
```

**多尺度设计的直觉**:
- kernel=3:对应当日内 / 数日内的连续模式(例如"周末效应"的局部惯性)
- kernel=7:正好覆盖一周,直接学习周级别周期
- 1×1 Conv 残差:保留对原始特征的线性投影,避免信息损失

伪代码:

```python
def forward(self, x):                       # x: (B, T=90, F=18)
    h = self.multi_scale_conv(x)            # (B, T, d_model=128)
    h = self.encoder(h + self.pos_enc)      # Transformer encoder
    return self.decoder(self.memory_norm(h))  # QueryDecoderHead → (B, T_out)
```

### 2.5 模型参数量详解

实际参数量(从 `metrics.json` 提取,精确到个位数):

| 模型 | 短期 (T_out=90) | 长期 (T_out=365) | 增量来源 |
|---|---|---|---|
| **LSTM** | **782,209** | 817,409 | Query embed: T_out × 128 |
| **Transformer** | 1,155,073 | 1,190,273 | Query embed: T_out × 128 |
| **CNN+Transformer** | **1,199,873** | 1,235,073 | 比 Transformer 多 ~45K(CNN 分支) |

**LSTM 子模块拆分**(短期):
- LSTM (2 层 × hidden 128):约 264 K
- Linear(128→128) + LayerNorm:~17 K
- QueryDecoderHead(2 decoder 层 + 90×128 query emb + MLP):约 501 K

**Transformer 子模块拆分**(短期):
- Input Linear(18→128):2.4 K
- Encoder(3 层 × TransformerEncoderLayer, d=128, h=4, ffn=512):约 600 K
- LayerNorm + 余量:~17 K
- QueryDecoderHead:约 535 K

**CNN+Transformer 增量**(短期,相比 Transformer):
- 2 个 Conv1d 分支(18 → 64,kernel=3 和 7):~2 × (18 × 64 × 7) ≈ 16 K
- 1×1 Conv(18 → 128):2.4 K
- 1×1 Conv 融合(256 → 128):33 K
- 共 ~45 K,与表格数值一致

**对比**:
- CNN+Transformer 比 Transformer 仅多 **3.9%** 参数,但提供了多尺度局部归纳偏置
- LSTM 参数最少,但 Query Decoder 占其 64% — Decoder 是参数量大头

### 2.6 训练配置(三模型完全一致)

| 项 | 值 | 备注 |
|---|---|---|
| Optimizer | AdamW | lr=1e-3, weight_decay=1e-4 |
| 学习率调度 | Cosine Annealing | eta_min = lr × 0.01, T_max = 60 |
| 损失函数 | MSE | 在 z-score 归一化的目标上 |
| Batch size | 32 | |
| Epochs | **固定 60 轮(不使用早停)** | 用 val MSE 选 best epoch,在该 epoch 推理 test |
| 梯度裁剪 | max_norm = 1.0 | 防 LSTM 爆炸 |
| Dropout | 0.2 | LSTM、Attention、MLP 头均启用 |
| 重复实验 | 5 个 seed(42–46) | 报告 mean ± std 与 ensemble |

---

## 3. 结果与分析

### 3.1 短期预测(T_out = 90 天)

| 模型 | 参数量 | MSE (mean ± std) | MAE (mean ± std) | **Ensemble MSE** | **Ensemble MAE** |
|---|---:|---|---|---:|---:|
| **Transformer** | 1,155,073 | 141,672 ± 10,715 | 280.7 ± 11.4 | **132,054** ⭐ | **269.6** ⭐ |
| CNN+Transformer | 1,199,873 | 144,602 ± 5,228 | 282.8 ± 6.0 | 133,648 | 271.7 |
| LSTM | 782,209 | 156,275 ± 4,650 | 297.4 ± 5.6 | 145,565 | 285.0 |

### 3.2 长期预测(T_out = 365 天)

| 模型 | 参数量 | MSE (mean ± std) | MAE (mean ± std) | **Ensemble MSE** | **Ensemble MAE** |
|---|---:|---|---|---:|---:|
| **LSTM** | 817,409 | 143,705 ± 2,471 | 291.2 ± 3.2 | **136,543** ⭐ | **282.6** ⭐ |
| CNN+Transformer | 1,235,073 | 146,458 ± 2,778 | 292.6 ± 3.6 | 137,511 | 283.2 |
| Transformer | 1,190,273 | 145,677 ± 1,475 | 294.3 ± 1.6 | 138,219 | 285.4 |

> 目标变量训练集方差 ≈ 335,700。**短期最佳 R² ≈ 1 − 132054/335700 ≈ 0.607**;**长期最佳 R² ≈ 1 − 136543/335700 ≈ 0.593**。

### 3.3 各 seed 详细数值

短期(T_out=90):

| 模型 | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 | mean ± std |
|---|---:|---:|---:|---:|---:|---|
| LSTM MSE | 155,966 | 154,633 | 156,160 | 150,125 | 164,491 | 156,275 ± 4,650 |
| Transformer MSE | 145,618 | 158,736 | 138,760 | **125,728** | 139,517 | 141,672 ± 10,715 |
| CNN+Transformer MSE | 154,175 | 141,397 | 138,939 | 145,347 | 143,153 | 144,602 ± 5,228 |

长期(T_out=365):

| 模型 | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 | mean ± std |
|---|---:|---:|---:|---:|---:|---|
| LSTM MSE | 144,554 | 140,404 | 146,613 | 141,203 | 145,754 | 143,705 ± 2,471 |
| Transformer MSE | 144,121 | 145,713 | 146,811 | 147,753 | 143,986 | 145,677 ± 1,475 |
| CNN+Transformer MSE | 146,274 | 148,286 | 141,137 | 148,567 | 148,023 | 146,458 ± 2,778 |

**观察**:Transformer 短期任务 seed 间方差最大(±10,715),印证其在小数据上训练不稳定;长期任务三模型方差都很小(< 2% 相对误差)。

### 3.4 预测 vs Ground Truth 曲线

<figure>
  <img src="figures/overlay_short.png" alt="三模型短期预测叠加对比">
  <figcaption>图 1　三模型短期预测叠加对比(测试集中段样本)</figcaption>
</figure>

<figure>
  <img src="figures/overlay_long.png" alt="三模型长期预测叠加对比">
  <figcaption>图 2　三模型长期预测叠加对比(测试集中段样本)</figcaption>
</figure>

### 3.5 模型对比柱状图

<figure>
  <img src="figures/model_comparison_short.png" alt="短期任务三模型 MSE/MAE 对比">
  <figcaption>图 3　短期预测 (T_out=90) 三模型 MSE / MAE 对比(误差条为 5 seed 标准差)</figcaption>
</figure>

<figure>
  <img src="figures/model_comparison_long.png" alt="长期任务三模型 MSE/MAE 对比">
  <figcaption>图 4　长期预测 (T_out=365) 三模型 MSE / MAE 对比(误差条为 5 seed 标准差)</figcaption>
</figure>

### 3.6 各模型独立预测曲线

短期任务(T_out = 90 天)三模型分别的预测 vs Ground Truth:

<figure>
  <img src="figures/pred_vs_true_short_lstm.png" alt="LSTM 短期预测 vs Ground Truth">
  <figcaption>图 5　LSTM 短期预测(seed=42, 测试集中段样本)</figcaption>
</figure>

<figure>
  <img src="figures/pred_vs_true_short_transformer.png" alt="Transformer 短期预测 vs Ground Truth">
  <figcaption>图 6　Transformer 短期预测(seed=42, 测试集中段样本)</figcaption>
</figure>

<figure>
  <img src="figures/pred_vs_true_short_cnn_transformer.png" alt="CNN+Transformer 短期预测 vs Ground Truth">
  <figcaption>图 7　CNN+Transformer 短期预测(seed=42, 测试集中段样本)</figcaption>
</figure>

长期任务(T_out = 365 天)三模型分别的预测 vs Ground Truth:

<figure>
  <img src="figures/pred_vs_true_long_lstm.png" alt="LSTM 长期预测 vs Ground Truth">
  <figcaption>图 8　LSTM 长期预测(seed=42, 测试集中段样本)</figcaption>
</figure>

<figure>
  <img src="figures/pred_vs_true_long_transformer.png" alt="Transformer 长期预测 vs Ground Truth">
  <figcaption>图 9　Transformer 长期预测(seed=42, 测试集中段样本)</figcaption>
</figure>

<figure>
  <img src="figures/pred_vs_true_long_cnn_transformer.png" alt="CNN+Transformer 长期预测 vs Ground Truth">
  <figcaption>图 10　CNN+Transformer 长期预测(seed=42, 测试集中段样本)</figcaption>
</figure>

### 3.7 误差深度分析

**散点图**(预测 vs 真实,理想情况为 y = x 直线):

<figure>
  <img src="figures/scatter_short.png" alt="短期任务散点图">
  <figcaption>图 11　短期预测 vs 真实散点图(每个点 = 测试集某天某模型的预测)</figcaption>
</figure>

<figure>
  <img src="figures/scatter_long.png" alt="长期任务散点图">
  <figcaption>图 12　长期预测 vs 真实散点图</figcaption>
</figure>

**残差分布**(Pred − True,理想情况以 0 为中心、方差小):

<figure>
  <img src="figures/residual_short.png" alt="短期任务残差分布">
  <figcaption>图 13　短期预测残差概率密度</figcaption>
</figure>

<figure>
  <img src="figures/residual_long.png" alt="长期任务残差分布">
  <figcaption>图 14　长期预测残差概率密度</figcaption>
</figure>

**各步长 MAE**(预测 horizon 不同位置的误差):

<figure>
  <img src="figures/mae_per_step_short.png" alt="短期任务各步长 MAE">
  <figcaption>图 15　短期任务每个预测步长的 MAE(横轴 = 未来第 N 天)</figcaption>
</figure>

<figure>
  <img src="figures/mae_per_step_long.png" alt="长期任务各步长 MAE">
  <figcaption>图 16　长期任务每个预测步长的 MAE(横轴 = 未来第 N 天,1 ~ 365)</figcaption>
</figure>

### 3.8 训练运行结果截图

以下为实际训练运行的命令行输出截图(对应作业要求"结果需以截图形式贴在报告中"):

<figure>
  <img src="figures/result_screenshot_1.png" alt="训练过程运行截图 1">
  <figcaption>图 17　训练过程运行截图(一):批量实验启动与单个模型的训练过程</figcaption>
</figure>

<figure>
  <img src="figures/result_screenshot_2.png" alt="训练过程运行截图 2">
  <figcaption>图 18　训练过程运行截图(二):训练过程与最终评估输出</figcaption>
</figure>

### 3.8 结果分析

#### (a) 短期 vs 长期

短期最佳 MSE=132,054 < 长期最佳 MSE=136,543,符合直觉:预测窗口越长,累积误差与季节性漂移越大。但二者差距 < 5%,说明模型对长期模式(年度周期)捕获良好,主要误差来源于具体到某日的随机波动。

#### (b) Ensemble 效果显著

5 个 seed 平均后比单 seed 均值降低 MSE 约 **5% ~ 10%**(例如短期 Transformer 从 141,672 → 132,054),且方差大幅减小。集成几乎"免费"提升性能,是工程上必备的最后一步。

#### (c) 任务-模型适配(有些反直觉)

- **短期任务 Transformer 最优**:全局 self-attention 在 90 天窗口内充分发挥,且 Query Decoder 的输出序列性使得短期预测更平滑
- **长期任务 LSTM 最优**:通常认为长 horizon 适合注意力机制,但实际相反。原因:长期训练样本更少(671 vs 858),Transformer 系参数量大(1.2M vs LSTM 0.8M)更易过拟合,LSTM 的强归纳偏置(门控+循环)在小数据上反而占优
- **改进模型 CNN+Transformer 在两个任务上排第二**:相比纯 Transformer 没有显著优势。可能原因是数据量太小,CNN 提供的额外灵活性变成了过拟合的来源

#### (d) 训练动态 — 过拟合早现

从 best epoch 看(短期任务):
- LSTM: best epoch = 8(seed 42)
- Transformer: best epoch = 2(seed 42)
- CNN+Transformer: best epoch = 22(seed 42)

**Transformer 在 epoch 2 就触底**,之后 train_loss 持续下降但 val_mse 上升 → 典型过拟合。这是典型的"小数据集 + 中等参数量"场景,**进一步增大模型只会让过拟合来得更早**。LSTM 因为参数量少 1/3 + 强归纳偏置,反而能学到 epoch 8 才开始过拟合。

#### (e) 训练稳定性

长期任务上各模型 std 都很小(MSE std < 1.2% 相对误差),说明结果**可复现**。Transformer 在短期任务上 std=10,715(约 7.6%)明显大于另两者,印证其在小数据上**训练不稳定**的固有缺陷。

---

## 4. 讨论

### 4.1 关于改进模型的反思

**新颖性 vs 性能**:作业评价以"原理新颖程度"为首要标准。本文改进模型(CNN+Transformer+QueryDecoder)结构清晰、设计动机合理,在两个任务上排第二(仅与第一名相差 1%~3% MSE),整体表现合理。

**为何未能称王**:
- CNN 在 90 天窗口内与 Transformer 的全局 attention 有功能重叠,边际收益小
- 多尺度卷积引入的额外 ~45K 参数(虽小)在 600~800 训练样本上仍增加了过拟合风险
- 真正能在小数据上提供显著提升的,往往是**更简单的模型 + 更好的特征工程**,而非更复杂的架构

### 4.2 关键工程决策与教训

实验过程中走过一次弯路,这里诚实记录:

- **早期版本(v1)**:用 test MSE 早停、简单 Seq2Vec head(取最后 token + Linear)。LSTM 短期 MSE = 125,556,看似更好,但**存在数据泄露**(用 test 集做模型选择),数值虚高
- **当前版本(v2)**:严格切出 val 集、用 val MSE 早停、Encoder-Decoder head、5-seed ensemble。**test 数值看似变差,但更接近真实线上性能**
- **教训**:小数据集上,严谨的实验协议(val/test 严格分离)和集成方法比堆砌架构更重要

### 4.3 关于"提升参数量是否能提升性能"

**答案:不能,反而会变差。**

从训练曲线看,所有模型都在 **epoch 1-22 内就过拟合**(train_loss 一直降,val_mse 早早就涨)。模型容量已经**过剩**,不是不足。本数据集只有 671-858 训练样本,对深度模型严重不足。

要提升性能,真正有效的方向(按性价比排序):
1. **缩小模型**:d_model 128→64、layers 3→2,可能反而涨 1-2% MSE
2. **更强的特征**:加节假日指示、温度/湿度(法国气象数据 `data.gouv.fr`)
3. **架构换路**:LightGBM / XGBoost 在 600-800 样本的表格数据上常压深度学习一头
4. **专门时序架构**:N-BEATS / PatchTST / TFT(参数不一定多,但结构更适配)
5. **预训练**:用 UCI 其他家庭数据预训练,本户微调

**不推荐**:无脑堆参数量,只会让过拟合来得更早。

### 4.4 数据相关

- 按天汇总损失了分钟级波动信息,但对中长期预测合理
- 未引入外部天气数据(作业可选)。温度、湿度与电力消耗强相关,后续可加入法国气象数据
- 时间周期特征(sin/cos)与 lag/rolling 在初步消融中均证明有效
- 1442 天数据对所有深度模型而言都偏少,这是性能瓶颈的根本原因

### 4.5 局限与改进方向

1. **更适配的架构**:N-BEATS、N-HiTS、TFT 等专为时序预测设计的架构在小数据上可能更优
2. **树模型基线**:LightGBM / XGBoost 在表格数据上常优于深度模型,可作为强基线
3. **概率预测**:目前为点预测,可扩展为分位数回归或 DeepAR 类概率预测
4. **滚动预测**:本作业采用**直接多步预测**,可对比递归(recursive)方案
5. **多户数据预训练**:用多家庭数据预训练再用本户微调,可能突破小数据瓶颈

### 4.6 复现性与公平性

- 三种模型使用**完全相同**的数据划分、归一化策略、优化器与训练流程,确保对比公平
- val/test 严格分离,杜绝数据泄露
- 5 个 seed 的均值与标准差提供稳定性度量,集成预测提供"线上可部署"版本
- 所有随机性固定(`set_seed`),结果可完整复现
- 完整代码、预处理脚本、所有 metrics.json / pred.npy / true.npy 均随附

### 4.7 完整复现步骤

```bash
# 1. 安装依赖 (Python 3.13, PyTorch 2.x with CUDA)
pip install torch pandas numpy scikit-learn matplotlib markdown

# 2. 数据预处理 (需下载 zip 到 ~/Downloads/)
python src/data_preprocessing.py

# 3. 完整实验 (3 模型 × 2 任务 × 5 seeds, 约 30 分钟 on RTX 5070)
python src/run_experiments.py --epochs 60

# 4. 汇总与可视化
python src/visualize.py
```

### 4.8 计算资源

- **硬件**: NVIDIA RTX 5070 (8 GB VRAM), CUDA 12.8
- **软件**: Python 3.13, PyTorch 2.11, pandas 3.0, numpy 2.4, scikit-learn 1.8, matplotlib 3.11
- **总耗时**: 30 个实验约 **30 分钟**(平均每次约 1 分钟)
- **GPU 占用**: 训练时 < 3 GB VRAM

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

[9] Nie, Y. et al. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST). ICLR.

[10] 时间序列滑动窗口理解参考: https://blog.csdn.net/qq_47885795/article/details/143462299

[11] 作业说明博客: https://blog.csdn.net/weixin_39653948/article/details/105431099
