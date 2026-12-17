import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "m5_results"

# M4阶段已知指标：Accuracy, Macro-F1, 高风险召回率
M4_METRICS = {
    "RF": {"accuracy": 0.85, "macro_f1": 0.67, "high_recall": 0.00},
    "RoBERTa": {"accuracy": 0.85, "macro_f1": 0.67, "high_recall": 0.00},
    "GLM-4": {"accuracy": 0.50, "macro_f1": 0.45, "high_recall": 0.67},
}


def load_metrics(filename):
    """
    读取优化后指标JSON。
    输入：filename 指标文件名
    输出：dict 指标字典，若不存在返回 None
    """
    path = os.path.join(OUT_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    rf_opt = load_metrics("m5_rf_opt_metrics.json")
    bert_opt = load_metrics("m5_roberta_opt_metrics.json")
    llm_opt = load_metrics("m5_llm_opt_metrics.json")

    if not (rf_opt and bert_opt and llm_opt):
        print("缺少优化结果指标文件，请先依次运行 12、13、14 脚本。")
        return

    # ================= 1. 优化前后结果对比表 =================
    rows = []
    rows.append(["基线SVM", "M2基线", 0.85, 0.71, 0.00, 0.10])
    rows.append(["随机森林", "M4优化前", M4_METRICS["RF"]["accuracy"], M4_METRICS["RF"]["macro_f1"], M4_METRICS["RF"]["high_recall"], 0.66])
    rows.append(["随机森林", "M5优化后", rf_opt["accuracy"], rf_opt["macro_f1"], rf_opt["high_recall"], rf_opt["runtime_seconds"]])
    rows.append(["RoBERTa", "M4优化前", M4_METRICS["RoBERTa"]["accuracy"], M4_METRICS["RoBERTa"]["macro_f1"], M4_METRICS["RoBERTa"]["high_recall"], 95.77])
    rows.append(["RoBERTa", "M5优化后", bert_opt["accuracy"], bert_opt["macro_f1"], bert_opt["high_recall"], bert_opt["runtime_seconds"]])
    rows.append(["GLM-4", "M4优化前", M4_METRICS["GLM-4"]["accuracy"], M4_METRICS["GLM-4"]["macro_f1"], M4_METRICS["GLM-4"]["high_recall"], 33.60])
    rows.append(["GLM-4", "M5优化后", llm_opt["accuracy"], llm_opt["macro_f1"], llm_opt["high_recall"], llm_opt["runtime_seconds"]])

    metrics_df = pd.DataFrame(rows, columns=[
        "模型", "阶段", "Accuracy", "Macro_F1", "High_Recall", "Runtime_s"
    ])
    metrics_csv = os.path.join(OUT_DIR, "m5_before_after_metrics.csv")
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    # ================= 2. 失败案例明细汇总 =================
    failure_files = [
        ("M4-RF", "m4_rf_failure_evidence.csv"),
        ("M5-RF", "m5_rf_opt_predictions.csv"),
        ("M5-RoBERTa", "m5_roberta_opt_predictions.csv"),
        ("M5-GLM4", "m5_llm_opt_predictions.csv"),
    ]
    failure_parts = []
    for model_name, filename in failure_files:
        path = os.path.join(OUT_DIR, filename)
        if os.path.exists(path):
            df = pd.read_csv(path)
            if "model_name" not in df.columns:
                df.insert(0, "model_name", model_name)
            else:
                df["model_name"] = model_name
            failure_parts.append(df)

    if failure_parts:
        all_df = pd.concat(failure_parts, ignore_index=True)
        fail_df = all_df[all_df["is_correct"] == False].copy()
        # 优先展示高风险漏报和误报
        order_map = {"高风险漏报": 0, "误报为高风险": 1, "其他误判": 2, "API或解析失败": 3}
        fail_df["order"] = fail_df["error_type"].map(order_map).fillna(9)
        fail_df = fail_df.sort_values(["order", "model_name", "sample_id"])
        fail_df = fail_df.drop(columns=["order"])
        failure_csv = os.path.join(OUT_DIR, "m5_failure_cases.csv")
        fail_df.to_csv(failure_csv, index=False, encoding="utf-8-sig")
        print(f"失败案例明细已保存: {failure_csv}，共 {len(fail_df)} 条")
    else:
        print("未找到逐样本预测文件，跳过失败案例汇总。")

    # ================= 3. 图4-1 优化前后评估指标对比柱状图 =================
    labels = ["Accuracy", "Macro-F1", "高风险召回"]
    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 子图1：随机森林
    ax1 = axes[0]
    before_rf = [M4_METRICS["RF"]["accuracy"], M4_METRICS["RF"]["macro_f1"], M4_METRICS["RF"]["high_recall"]]
    after_rf = [rf_opt["accuracy"], rf_opt["macro_f1"], rf_opt["high_recall"]]
    b1 = ax1.bar(x - width/2, before_rf, width, label="M4优化前", color="#aec7e8")
    a1 = ax1.bar(x + width/2, after_rf, width, label="M5优化后", color="#1f77b4")
    ax1.set_title("随机森林优化前后对比")
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.1); ax1.legend()

    # 子图2：RoBERTa
    ax2 = axes[1]
    before_bert = [M4_METRICS["RoBERTa"]["accuracy"], M4_METRICS["RoBERTa"]["macro_f1"], M4_METRICS["RoBERTa"]["high_recall"]]
    after_bert = [bert_opt["accuracy"], bert_opt["macro_f1"], bert_opt["high_recall"]]
    b2 = ax2.bar(x - width/2, before_bert, width, label="M4优化前", color="#ffbb78")
    a2 = ax2.bar(x + width/2, after_bert, width, label="M5优化后", color="#ff7f0e")
    ax2.set_title("RoBERTa优化前后对比")
    ax2.set_xticks(x); ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 1.1); ax2.legend()

    # 子图3：GLM-4
    ax3 = axes[2]
    before_llm = [M4_METRICS["GLM-4"]["accuracy"], M4_METRICS["GLM-4"]["macro_f1"], M4_METRICS["GLM-4"]["high_recall"]]
    after_llm = [llm_opt["accuracy"], llm_opt["macro_f1"], llm_opt["high_recall"]]
    b3 = ax3.bar(x - width/2, before_llm, width, label="M4优化前", color="#98df8a")
    a3 = ax3.bar(x + width/2, after_llm, width, label="M5优化后", color="#2ca02c")
    ax3.set_title("GLM-4优化前后对比")
    ax3.set_xticks(x); ax3.set_xticklabels(labels)
    ax3.set_ylim(0, 1.1); ax3.legend()

    def annotate_bars(rects, ax):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}", xy=(rect.get_x()+rect.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

    for rects, ax in [(b1, ax1), (a1, ax1), (b2, ax2), (a2, ax2), (b3, ax3), (a3, ax3)]:
        annotate_bars(rects, ax)

    fig.suptitle("图4-1 优化前后评估指标对比柱状图", fontsize=16, y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "m5_optimization_comparison.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"优化前后指标表已保存: {metrics_csv}")
    print(f"图4-1 已保存: {fig_path}")


if __name__ == "__main__":
    main()