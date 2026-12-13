import pandas as pd
import jieba
import time
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

print("开始运行随机森林调参实验...")
start_time = time.time()

# 1. 读取数据并分词
df = pd.read_csv('cleaned_contracts.csv')
df['words'] = df['text_content'].apply(lambda x: " ".join(jieba.cut(x)))

# 2. 数据划分 (8:1:1，保持 random_state=42 保证公平)
X_train, X_test, y_train, y_test = train_test_split(
    df['words'], df['risk_level'], test_size=0.2, random_state=42
)

# 3. TF-IDF 向量化
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. 模型调参：n_estimators=200, max_depth=10
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)
rf.fit(X_train_vec, y_train)

# 5. 预测与评估
y_pred = rf.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"随机森林调参后测试集 Accuracy: {acc:.4f}")
print("====== 分类报告 ======")
print(classification_report(y_test, y_pred, labels=['无', '低', '中', '高']))

end_time = time.time()
print(f"运行耗时: {end_time - start_time:.2f} 秒")