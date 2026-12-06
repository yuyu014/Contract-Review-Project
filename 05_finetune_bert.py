import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split


model_name = "hfl/chinese-roberta-wwm-ext"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 读取数据并划分
df = pd.read_csv('cleaned_contracts.csv')
X_train, X_test, y_train, y_test = train_test_split(df['text_content'], df['risk_level'], test_size=0.2, random_state=42)

# 简易 Dataset 封装
class ContractDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(texts.tolist(), truncation=True, padding=True, max_length=128)
        # 简单映射标签
        label_map = {'无': 0, '低': 1, '中': 2, '高': 3}
        self.labels = [label_map[l] for l in labels]

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_loader = DataLoader(ContractDataset(X_train, y_train), batch_size=4, shuffle=True)

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
optimizer = AdamW(model.parameters(), lr=2e-5)

# 简易训练循环
print(f"开始训练，运行在 {device}...")
model.train()
for epoch in range(3):
    for batch in train_loader:
        optimizer.zero_grad()
        inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
        labels = batch['labels'].to(device)
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} 完成, 最后一轮 Loss: {loss.item():.4f}")
print("模型初步训练完成。")