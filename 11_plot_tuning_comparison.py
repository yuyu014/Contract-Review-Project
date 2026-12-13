import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ================= 准备数据 =================
labels = ['Accuracy', 'Macro-F1', '高风险召回']

# 1. 随机森林 (RF) 调参前后数据
rf_before = [0.80, 0.60, 0.00]
rf_after = [0.85, 0.67, 0.00]

# 2. RoBERTa (BERT) 调参前后数据
bert_before = [0.75, 0.55, 0.00]
bert_after = [0.85, 0.67, 0.00]

# 3. GLM-4 (LLM) 调参前后数据 (Zero-shot -> Few-shot)
llm_before = [0.65, 0.50, 0.33]
llm_after = [0.50, 0.45, 0.67]

x = np.arange(len(labels))
width = 0.35

# 创建 1行3列 的图表画布
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# ================= 子图 1: 随机森林 =================
ax1 = axes[0]
rects1_b = ax1.bar(x - width/2, rf_before, width, label='调参前 (默认参数)', color='#aec7e8')
rects1_a = ax1.bar(x + width/2, rf_after, width, label='调参后 (200树, 深度10)', color='#1f77b4')
ax1.set_title('模型A：随机森林调参前后对比', fontsize=14)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_ylim(0, 1.1)
ax1.legend()

# ================= 子图 2: RoBERTa =================
ax2 = axes[1]
rects2_b = ax2.bar(x - width/2, bert_before, width, label='调参前 (LR=2e-5, 3轮)', color='#ffbb78')
rects2_a = ax2.bar(x + width/2, bert_after, width, label='调参后 (LR=3e-5, 5轮)', color='#ff7f0e')
ax2.set_title('模型B：RoBERTa调参前后对比', fontsize=14)
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.set_ylim(0, 1.1)
ax2.legend()

# ================= 子图 3: GLM-4 大模型 =================
ax3 = axes[2]
rects3_b = ax3.bar(x - width/2, llm_before, width, label='调参前 (Zero-shot)', color='#98df8a')
rects3_a = ax3.bar(x + width/2, llm_after, width, label='调参后 (Few-shot)', color='#2ca02c')
ax3.set_title('模型C：GLM-4大模型提示词对比', fontsize=14)
ax3.set_xticks(x)
ax3.set_xticklabels(labels)
ax3.set_ylim(0, 1.1)
ax3.legend()

# ================= 添加数值标签函数 =================
def autolabel(rects, ax):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1_b, ax1); autolabel(rects1_a, ax1)
autolabel(rects2_b, ax2); autolabel(rects2_a, ax2)
autolabel(rects3_b, ax3); autolabel(rects3_a, ax3)

# 调整间距并保存
plt.tight_layout()
plt.savefig('m4_tuning_comparison.png', dpi=300)
plt.show()