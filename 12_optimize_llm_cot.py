import os
import json
import re
import time
import pandas as pd
from zhipuai import ZhipuAI
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, recall_score

# ================= 配置 =================
API_KEY = "b3b35d2b668c4a78aa80e18c60899629.DDtledAId4hhQ4al"
MODEL_NAME = "glm-4-flash"
OUT_DIR = "m5_results"
os.makedirs(OUT_DIR, exist_ok=True)

client = ZhipuAI(api_key=API_KEY)


def parse_label(raw_text):
    """
    从大模型输出中解析风险等级标签。
    输入：raw_text 模型原始输出字符串
    输出：pred_label 预测标签（无/低/中/高），parse_ok 是否解析成功
    """
    if raw_text is None:
        return "无", False

    text = str(raw_text).strip()

    # 优先尝试解析 JSON
    try:
        clean = text.replace("```json", "").replace("```", "").strip()
        obj = json.loads(clean)
        label = str(obj.get("label", "")).strip()
        if label in ["无", "低", "中", "高"]:
            return label, True
    except Exception:
        pass

    # 次选：正则提取 "label": "高"
    m = re.search(r'"label"\s*:\s*"([无低中高])"', text)
    if m:
        return m.group(1), True

    # 兜底：从文本中寻找最后一个出现的标签词
    candidates = []
    for label in ["无", "低", "中", "高"]:
        pos = text.rfind(label)
        if pos != -1:
            candidates.append((pos, label))
    if candidates:
        candidates.sort()
        return candidates[-1][1], True

    return "无", False


def build_prompt(text):
    """
    构建带标签边界定义和思维链要求的提示词。
    输入：text 合同条款文本
    输出：prompt 字符串
    """
    return f"""
你是一名资深合同审核法务专家。请判断以下合同条款的风险等级，只能从“无、低、中、高”四个标签中选择一个。

标签边界定义：
- 无：标准格式条款、双方权利义务对等、无实质风险。
- 低：存在常规约束或合理期限要求，但总体公平合理。
- 中：条款明显偏向一方、违约金较高等，但通常仍可协商或由法院调整。
- 高：显失公平、单方绝对解释权、无限连带责任、畸高违约金、放弃抗辩权、免除自身主要责任等霸王条款。

请先简要说明判断理由，再输出 JSON：
{{"reason": "不超过50字的理由", "label": "无/低/中/高"}}

示例：
条款：本合同一式两份，双方各执一份，具有同等法律效力。
输出：{{"reason": "标准格式条款，无实质风险。", "label": "无"}}

条款：若乙方逾期交货，需按合同总额的每日百分之十支付违约金。
输出：{{"reason": "违约金比例畸高，明显超出合理范围。", "label": "高"}}

现在请审核：
条款：{text}
输出：
"""


def main():
    print("开始 M5 大模型 CoT 提示词优化评估...")
    start_time = time.time()

    df = pd.read_csv("cleaned_contracts.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text_content"], df["risk_level"], test_size=0.2, random_state=42
    )

    sample_size = min(20, len(X_test))
    test_df = pd.DataFrame({
        "text": X_test.values,
        "true_label": y_test.values
    }).sample(n=sample_size, random_state=42).reset_index(drop=True)

    sample_ids = [f"T{i+1:02d}" for i in range(len(test_df))]
    rows = []
    preds = []

    for idx, row in test_df.iterrows():
        text = row["text"]
        true_label = row["true_label"]
        sample_id = sample_ids[idx]

        prompt = build_prompt(text)
        raw_output = ""
        parse_ok = False

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            raw_output = response.choices[0].message.content
            pred_label, parse_ok = parse_label(raw_output)
        except Exception as e:
            raw_output = f"API_ERROR: {e}"
            pred_label = "无"
            parse_ok = False

        preds.append(pred_label)

        if not parse_ok:
            error_type = "API或解析失败"
        elif pred_label == true_label:
            error_type = "正确"
        elif true_label == "高" and pred_label != "高":
            error_type = "高风险漏报"
        elif true_label != "高" and pred_label == "高":
            error_type = "误报为高风险"
        else:
            error_type = "其他误判"

        rows.append({
            "sample_id": sample_id,
            "true_label": true_label,
            "pred_label": pred_label,
            "is_correct": pred_label == true_label,
            "error_type": error_type,
            "raw_output": str(raw_output).replace("\n", " ")[:1000]
        })

        time.sleep(0.5)

    result_df = pd.DataFrame(rows)
    pred_csv = os.path.join(OUT_DIR, "m5_llm_opt_predictions.csv")
    result_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    true_labels = result_df["true_label"].tolist()
    pred_labels = result_df["pred_label"].tolist()

    acc = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, labels=["无", "低", "中", "高"], average="macro", zero_division=0)
    high_recall = recall_score(true_labels, pred_labels, labels=["高"], average="macro", zero_division=0)

    runtime = time.time() - start_time
    metrics = {
        "model_name": "GLM-4-Flash-CoT优化",
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "high_recall": float(high_recall),
        "runtime_seconds": float(runtime)
    }
    metrics_path = os.path.join(OUT_DIR, "m5_llm_opt_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("====== M5 大模型优化后分类报告 ======")
    print(classification_report(true_labels, pred_labels, labels=["无", "低", "中", "高"], zero_division=0))
    print(f"Accuracy: {acc:.4f}, Macro-F1: {macro_f1:.4f}, 高风险召回率: {high_recall:.4f}")
    print(f"运行耗时: {runtime:.2f} 秒")
    print(f"逐样本结果已保存: {pred_csv}")
    print(f"指标已保存: {metrics_path}")


if __name__ == "__main__":
    main()