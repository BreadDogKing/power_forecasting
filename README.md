# 家庭电力消耗多变量时间序列预测

2026 专硕机器学习课程考核作业。基于 UCI *Individual household electric power consumption* 数据集,对未来 90 天(短期)和 365 天(长期)的全局有功功率进行多变量时间序列预测,实现并对比三种模型:

1. **LSTM**(基线 1)
2. **Transformer**(基线 2)
3. **CNN + Transformer**(改进模型,多尺度 1D 卷积 + Transformer 编码)

## 项目结构

```
power_forecasting/
├── data/
│   ├── raw/                              # 原始分钟级 txt
│   ├── daily_full.csv                    # 按天汇总(11 列特征)
│   ├── train.csv / test.csv              # 数据快照
├── src/
│   ├── data_preprocessing.py             # 分钟→按天汇总
│   ├── dataset.py                        # 滑动窗口样本 + DataLoader
│   ├── models/
│   │   ├── lstm.py
│   │   ├── transformer.py
│   │   └── cnn_transformer.py
│   ├── train.py                          # 单次训练
│   ├── run_experiments.py                # 批量实验(3 模型 × 2 任务 × 5 seeds)
│   ├── utils.py                          # seed/device/evaluate
│   └── visualize.py                      # 结果汇总 + 绘图
├── results/                              # 各次实验 metrics.json + pred/true
├── figures/                              # 可视化输出
├── report/
│   └── report.md                         # 实验报告
└── README.md
```

## 环境与依赖

- Python 3.13
- PyTorch 2.11 (CUDA 12.8, NVIDIA RTX 5070)
- pandas / numpy / scikit-learn / matplotlib

## 复现步骤

```bash
# 1. 数据预处理 (生成 data/daily_full.csv)
python src/data_preprocessing.py

# 2. 单次实验示例
python src/train.py --model lstm --t_out 90 --seed 42 --epochs 40

# 3. 完整实验 (30 次运行, 约 10-15 分钟 on RTX 5070)
python src/run_experiments.py --epochs 40

# 4. 汇总与可视化
python src/visualize.py
```

## 数据集说明

- 时间跨度: 2006-12-16 ~ 2010-11-26,共 **1442 天**
- 按天汇总规则:
  - **求和**:`Global_active_power`、`Global_reactive_power`、`Sub_metering_1/2/3`
  - **求均**:`Voltage`、`Global_intensity`
- 额外特征:`dayofyear_sin/cos`、`month_sin/cos` 周期编码
- 共 11 个特征列,目标变量为 `Global_active_power`

## 样本与划分

- 滑动窗口:输入 90 天 → 预测未来 T_out 天
- 短期任务(T_out=90):1263 个样本 → 训练 858 / 验证 152 / 测试 253
- 长期任务(T_out=365):988 个样本 → 训练 671 / 验证 119 / 测试 198
- 按样本**起点时间**顺序切分:train → val → test,杜绝数据泄露
- **val MSE 早停,test 仅在 best-val epoch 推理一次**

## 评估指标

- **MSE** (Mean Squared Error)
- **MAE** (Mean Absolute Error)
- 5 个 seed(42-46),报告 mean ± std
- **Ensemble**:5 个 seed 预测做算术平均
- 指标在反归一化后的真实尺度(kWh/天)上计算

## 备注

- 缺失值('?'字符)用时间索引线性插值 + 前后向填充
- 输入特征与目标均做 z-score 归一化(统计量仅来自训练集)
- 三模型统一 Encoder + Query Decoder 架构(cross-attention 解码)
- 特征工程:7 原始 + 4 周期编码 + 7 lag/rolling = 18 维
- Optimizer: AdamW (weight_decay=1e-4) + Cosine LR + 梯度裁剪(1.0)+ 早停(patience=15, 基于 val MSE)
- Dropout 0.2, Batch size 32, Epochs 上限 60
- 第三部分(改进模型)的动机与设计详见 `report/report.md`
