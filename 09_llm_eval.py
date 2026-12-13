import pandas as pd
from zhipuai import ZhipuAI
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import time

# 填入你的智谱 API KEY
client = ZhipuAI(api_key="b3b35d2b668c4a78aa80e18c60899629.DDtledAId4hhQ4al")

print("开始大模型 API 抽样评估...")
df = pd.read_csv('cleaned_contracts.csv')
_, X_test, _, y_test = train_test_split(
    df['text_content'], df['risk_level'], test_size=0.2, random_state=42
)

# 随机抽样 30 条做测试，防止API超时
# 动态判断测试集大小，防止抽样数大于总数
sample_size = min(30, len(X_test))
test_df = pd.DataFrame({'text': X_test.values, 'true_label': y_test.values}).sample(n=sample_size, random_state=42)
preds = []
start_time = time.time()

for idx, row in test_df.iterrows():
    text = row['text']
    prompt = f"""
    你是一个资深法务专家。请判断以下合同条款的风险等级，仅输出“无、低、中、高”四个字中的一个，不要输出任何其他解释。
    示例：输入：若乙方违约，需承担无限连带责任并放弃一切抗辩权。输出：高
    输入：{text} 输出：
    """
    try:
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        res_text = response.choices[0].message.content.strip()
        # 清洗一下可能带有的标点
        for label in ['高', '中', '低', '无']:
            if label in res_text:
                res_text = label
                break
        preds.append(res_text)
    except Exception as e:
        print(f"API报错: {e}")
        preds.append("无") # 兜底
    time.sleep(1) # 暂停1秒防并发限流

print(f"大模型 API 评估耗时: {time.time() - start_time:.2f} 秒")
acc = accuracy_score(test_df['true_label'], preds)
print(f"大模型 Few-shot 测试集抽样 Accuracy: {acc:.4f}")
print("====== 分类报告 ======")
print(classification_report(test_df['true_label'], preds, labels=['无', '低', '中', '高']))