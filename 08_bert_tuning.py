import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com" # 防止网络超时

import pandas as pd
import torch
import time
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

print("开始运行 RoBERTa 调参实验...")
start_time = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前运行设备: {device}")

model_name = "hfl/chinese-roberta-wwm-ext"
tokenizer = AutoTokenizer.from_pretrained(model_name)

df = pd.read_csv('cleaned_contracts.csv')
X_train, X_test, y_train, y_test = train_test_split(
    df['text_content'], df['risk_level'], test_size=0.2, random_state=42
)

class ContractDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(texts.tolist(), truncation=True, padding=True, max_length=128)
        self.label_map = {'无': 0, '低': 1, '中': 2, '高': 3}
        self.labels = [self.label_map[l] for l in labels]

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_loader = DataLoader(ContractDataset(X_train, y_train), batch_size=4, shuffle=True)
test_loader = DataLoader(ContractDataset(X_test, y_test), batch_size=4, shuffle=False)

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=4)
model.to(device)
# 调参：学习率改为 3e-5
optimizer = AdamW(model.parameters(), lr=3e-5)

# 调参：Epoch 增加到 5
epochs = 5
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        optimizer.zero_grad()
        inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
        labels = batch['labels'].to(device)
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs} 完成, 平均 Loss: {total_loss/len(train_loader):.4f}")

# ================= 测试集评估 =================
print("开始测试集评估...")
model.eval()
preds, true_labels = [], []
with torch.no_grad():
    for batch in test_loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
        outputs = model(**inputs)
        preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().numpy())
        true_labels.extend(batch['labels'].cpu().numpy())

# 将数字映射回文字标签以便输出
label_names = ['无', '低', '中', '高']
true_labels_text = [label_names[i] for i in true_labels]
preds_text = [label_names[i] for i in preds]

acc = accuracy_score(true_labels_text, preds_text)
print(f"RoBERTa 调参后测试集 Accuracy: {acc:.4f}")
print("====== 分类报告 ======")
print(classification_report(true_labels_text, preds_text, labels=label_names))
print(f"运行耗时: {time.time() - start_time:.2f} 秒")