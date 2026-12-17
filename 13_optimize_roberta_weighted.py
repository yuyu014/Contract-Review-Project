import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import sys
sys.modules['tensorflow'] = None  # 强制屏蔽tensorflow导入
import json
import time
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, recall_score

MODEL_NAME = "hfl/chinese-roberta-wwm-ext"
OUT_DIR = "m5_results"
os.makedirs(OUT_DIR, exist_ok=True)


class ContractDataset(Dataset):
    """
    合同条款数据集封装。
    输入：texts 文本列表，labels 风险标签列表
    输出：供 DataLoader 使用的张量字典
    """
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True, max_length=128
        )
        self.label_map = {"无": 0, "低": 1, "中": 2, "高": 3}
        self.labels = [self.label_map[l] for l in labels]

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def main():
    print("开始 M5 RoBERTa 类别加权损失优化实验...")
    start_time = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前运行设备: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=4)
    model.to(device)

    df = pd.read_csv("cleaned_contracts.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text_content"], df["risk_level"], test_size=0.2, random_state=42
    )

    train_dataset = ContractDataset(X_train, y_train, tokenizer)
    test_dataset = ContractDataset(X_test, y_test, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    # 类别权重：提高高风险和中风险样本的损失权重
    class_weights = torch.tensor([1.0, 2.0, 2.0, 5.0], dtype=torch.float).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    optimizer = AdamW(model.parameters(), lr=3e-5)
    epochs = 5

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            labels = batch["labels"].to(device)
            outputs = model(**inputs)
            logits = outputs.logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} 完成, 平均 Loss: {total_loss/len(train_loader):.4f}")

    print("开始测试集评估...")
    model.eval()
    true_labels_num = []
    pred_labels_num = []
    probs_list = []

    with torch.no_grad():
        for batch in test_loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            labels = batch["labels"].to(device)
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(outputs.logits, dim=-1)
            true_labels_num.extend(labels.cpu().numpy().tolist())
            pred_labels_num.extend(preds.cpu().numpy().tolist())
            probs_list.extend(probs.cpu().numpy().tolist())

    label_names = ["无", "低", "中", "高"]
    true_labels = [label_names[i] for i in true_labels_num]
    pred_labels = [label_names[i] for i in pred_labels_num]

    rows = []
    for i in range(len(true_labels)):
        true_label = true_labels[i]
        pred_label = pred_labels[i]
        prob = probs_list[i]
        raw_output = f"probs(无,低,中,高)={prob[0]:.3f},{prob[1]:.3f},{prob[2]:.3f},{prob[3]:.3f}"

        if pred_label == true_label:
            error_type = "正确"
        elif true_label == "高" and pred_label != "高":
            error_type = "高风险漏报"
        elif true_label != "高" and pred_label == "高":
            error_type = "误报为高风险"
        else:
            error_type = "其他误判"

        rows.append({
            "sample_id": f"T{i+1:02d}",
            "true_label": true_label,
            "pred_label": pred_label,
            "is_correct": pred_label == true_label,
            "error_type": error_type,
            "raw_output": raw_output
        })

    result_df = pd.DataFrame(rows)
    pred_csv = os.path.join(OUT_DIR, "m5_roberta_opt_predictions.csv")
    result_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    acc = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, labels=label_names, average="macro", zero_division=0)
    high_recall = recall_score(true_labels, pred_labels, labels=["高"], average="macro", zero_division=0)

    runtime = time.time() - start_time
    metrics = {
        "model_name": "RoBERTa类别加权优化",
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "high_recall": float(high_recall),
        "runtime_seconds": float(runtime)
    }
    metrics_path = os.path.join(OUT_DIR, "m5_roberta_opt_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("====== M5 RoBERTa优化后分类报告 ======")
    print(classification_report(true_labels, pred_labels, labels=label_names, zero_division=0))
    print(f"Accuracy: {acc:.4f}, Macro-F1: {macro_f1:.4f}, 高风险召回率: {high_recall:.4f}")
    print(f"运行耗时: {runtime:.2f} 秒")
    print(f"逐样本结果已保存: {pred_csv}")
    print(f"指标已保存: {metrics_path}")


if __name__ == "__main__":
    main()