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
