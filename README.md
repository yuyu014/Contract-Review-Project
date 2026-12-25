# 基于大语言模型的中文合同审核项目
本项目为《机器学习实验》期末综合实践项目。包含数据EDA分析、数据清洗、传统SVM基线复现，以及大语言模型的提示词工程评估。

## 运行说明
- 环境安装：`pip install -r requirements.txt`
- 运行 `01_eda.py` 生成图表
- 运行 `02_clean_data.py` 清洗数据
- 运行 `03_baseline_svm.py` 跑通基线

## 复现记录
已成功跑通SVM基线，测试集宏平均F1值为0.61。大模型对比实验将在后续M3阶段进行。

## M3阶段新增模型
- 运行 `04_random_forest.py` 测试随机森林模型。
- 运行 `05_finetune_bert.py` 进行RoBERTa微调（需注意显存限制）。
- 运行 `06_llm_prompting.py` 测试大模型API审核效果。

## M4阶段对比实验说明
- `07_rf_tuning.py`: 随机森林调参与评估
- `08_bert_tuning.py`: RoBERTa调参及测试集分类报告
- `09_llm_eval.py`: GLM-4大模型批量评估
- `10_plot_comparison.py`: 模型指标对比柱状图生成

## M5阶段优化与失败归因说明

本阶段代码与结果位于仓库根目录及 `m5_results/` 文件夹中。

### 优化脚本
- `12_optimize_llm_cot.py`：GLM-4 提示词升级为标签边界定义 + 思维链 + JSON 输出约束
- `13_optimize_roberta_weighted.py`：RoBERTa 引入类别加权交叉熵损失，提高高风险类别权重
- `14_optimize_rf_resample.py`：随机森林对少数类过采样并设置类别权重
- `15_analyze_failure_and_plot.py`：汇总优化前后指标、生成失败案例明细和对比柱状图

### 结果文件说明
- `m5_results/m5_before_after_metrics.csv`：优化前后指标对比表
- `m5_results/m5_failure_cases.csv`：失败案例归因明细
- `m5_results/m5_optimization_comparison.png`：图4-1 优化前后评估指标对比柱状图
- 其余 json 与 predictions.csv 为各模型优化后的逐样本预测与指标原始记录

## M6阶段（第15周）可视化与英文写作说明

- `16_visualize_contract_cases.py`：生成合同审核案例可视化图与预测矩阵
- `m6_results/contract_case_visualization.png`：典型高风险条款多模型审核案例图
- `m6_results/contract_case_prediction_matrix.csv`：20条测试样本多模型预测矩阵
- 英文摘要、英文章节及报告初稿见 `report_assets/` 目录
