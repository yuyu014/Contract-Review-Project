import pandas as pd
import jieba
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv('cleaned_contracts.csv')
df['words'] = df['text_content'].apply(lambda x: " ".join(jieba.cut(x)))
X_train, X_test, y_train, y_test = train_test_split(df['words'], df['risk_level'], test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 随机森林模型
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf.fit(X_train_vec, y_train)
y_pred = rf.predict(X_test_vec)

print("====== 随机森林模型评估结果 ======")
print(classification_report(y_test, y_pred))