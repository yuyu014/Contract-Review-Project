import os
import json
import time
import pandas as pd
import jieba
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, recall_score

OUT_DIR = "m5_results"
os.makedirs(OUT_DIR, exist_ok=True)


def build_result_df(test_texts, true_labels, pred_labels, sample_prefix="T"):
    """
    根据测试文本、真实标签和预测标签生成逐样本记录。
    输入：test_texts 文本列表，true_labels 真实标签，pred_labels 预测标签
    输出：DataFrame
    """
    rows = []
    for i, (text, true_label, pred_label) in enumerate(zip(test_texts, true_labels, pred_labels)):
        if pred_label == true_label:
            error_type = "正确"
        elif true_label == "高" and pred_label != "高":
            error_type = "高风险漏报"
        elif true_label != "高" and pred_label == "高":
            error_type = "误报为高风险"
        else:
            error_type = "其他误判"

        rows.append({
            "sample_id": f"{sample_prefix}{i+1:02d}",
            "true_label": true_label,
            "pred_label": pred_label,
            "is_correct": pred_label == true_label,
            "error_type": error_type,
            "raw_output": f"文本截断: {str(text)[:80]}"
        })
    return pd.DataFrame(rows)


def main():
    print("开始 M5 随机森林过采样与类别权重优化实验...")
    start_time = time.time()

    df = pd.read_csv("cleaned_contracts.csv")
    df["words"] = df["text_content"].apply(lambda x: " ".join(jieba.cut(str(x))))

    X_train, X_test, y_train, y_test = train_test_split(
        df["words"], df["risk_level"], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 生成 M4 配置 RF 的逐样本预测证据
    rf_m4 = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    )
    rf_m4.fit(X_train_vec, y_train)
    pred_m4 = rf_m4.predict(X_test_vec)
    df_m4 = build_result_df(X_test, y_test, pred_m4, sample_prefix="T")
    df_m4.insert(0, "model_name", "M4-RF")
    df_m4.to_csv(os.path.join(OUT_DIR, "m4_rf_failure_evidence.csv"), index=False, encoding="utf-8-sig")

    # M5优化：对训练集中的中、高风险样本做简单过采样，再训练类别权重RF
    train_df = pd.DataFrame({"words": X_train.values, "label": y_train.values})
    parts = [train_df]
    for label, repeat in [("中", 2), ("高", 5), ("低", 2)]:
        sub = train_df[train_df["label"] == label]
        if len(sub) > 0:
            parts.append(pd.concat([sub] * (repeat - 1), ignore_index=True))
    train_balanced = pd.concat(parts, ignore_index=True)

    vectorizer_bal = TfidfVectorizer(max_features=5000)
    X_bal_vec = vectorizer_bal.fit_transform(train_balanced["words"])
    y_bal = train_balanced["label"]

    rf_opt = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight={"无": 1, "低": 2, "中": 3, "高": 8},
        random_state=42
    )
    rf_opt.fit(X_bal_vec, y_bal)
    pred_opt = rf_opt.predict(vectorizer_bal.transform(X_test))

    df_opt = build_result_df(X_test, y_test, pred_opt, sample_prefix="T")
    df_opt.insert(0, "model_name", "M5-RF-Oversample")
    pred_csv = os.path.join(OUT_DIR, "m5_rf_opt_predictions.csv")
    df_opt.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    true_labels = list(y_test)
    pred_labels = list(pred_opt)

    acc = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, labels=["无", "低", "中", "高"], average="macro", zero_division=0)
    high_recall = recall_score(true_labels, pred_labels, labels=["高"], average="macro", zero_division=0)

    runtime = time.time() - start_time
    metrics = {
        "model_name": "随机森林过采样与类别权重优化",
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "high_recall": float(high_recall),
        "runtime_seconds": float(runtime)
    }
    metrics_path = os.path.join(OUT_DIR, "m5_rf_opt_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("====== M5 随机森林优化后分类报告 ======")
    print(classification_report(true_labels, pred_labels, labels=["无", "低", "中", "高"], zero_division=0))
    print(f"Accuracy: {acc:.4f}, Macro-F1: {macro_f1:.4f}, 高风险召回率: {high_recall:.4f}")
    print(f"运行耗时: {runtime:.2f} 秒")
    print(f"逐样本结果已保存: {pred_csv}")
    print(f"M4 RF失败证据已保存: {os.path.join(OUT_DIR, 'm4_rf_failure_evidence.csv')}")
    print(f"指标已保存: {metrics_path}")


if __name__ == "__main__":
    main()