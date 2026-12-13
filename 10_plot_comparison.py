import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 顺序：准确率(Accuracy), 宏平均F1(Macro-F1), 高风险召回率(High Recall)
svm_scores = [0.85, 0.71, 0.00]   # M2阶段的基线数据
rf_scores = [0.85, 0.67, 0.00]    # 随机森林真实结果
bert_scores = [0.85, 0.67, 0.00]  # RoBERTa真实结果
llm_scores = [0.50, 0.45, 0.67]   # 智谱大模型真实结果

labels = ['Accuracy (准确率)', 'Macro-F1 (宏平均)', 'High-Risk Recall (高风险召回)']
x = np.arange(len(labels))
width = 0.18

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - 1.5*width, svm_scores, width, label='基线 SVM', color='#d3d3d3')
rects2 = ax.bar(x - 0.5*width, rf_scores, width, label='随机森林', color='#1f77b4')
rects3 = ax.bar(x + 0.5*width, bert_scores, width, label='RoBERTa微调', color='#ff7f0e')
rects4 = ax.bar(x + 1.5*width, llm_scores, width, label='大模型 (GLM-4)', color='#2ca02c')

ax.set_ylabel('分数', fontsize=12)
ax.set_title('图3-1 三种模型与基线模型评估指标对比柱状图', fontsize=14, pad=15)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.legend(loc='upper right')
ax.set_ylim(0, 1.1)

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)
autolabel(rects4)

plt.tight_layout()
plt.savefig('m4_comparison_bar.png', dpi=300)
plt.show()