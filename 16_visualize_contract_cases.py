import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "m6_results"
os.makedirs(OUT_DIR, exist_ok=True)


def load_pred(path, model_col_value):
    """
    读取逐样本预测文件并补充模型名称。
    输入：path 文件路径，model_col_value 模型标识
    输出：DataFrame
    """
    df = pd.read_csv(path)
    if "model_name" not in df.columns:
        df.insert(0, "model_name", model_col_value)
    else:
        df["model_name"] = model_col_value
    return df


def build_test_sample_df():
    """
    按M2-M5相同划分复现20条测试样本，并与大模型优化预测合并。
    输入：无
    输出：包含sample_id、条款文本、真实标签、GLM-4预测和理由的DataFrame
    """
    df = pd.read_csv("cleaned_contracts.csv")
    _, X_test, _, y_test = train_test_split(
        df["text_content"], df["risk_level"],
        test_size=0.2, random_state=42
    )
    sample_size = min(20, len(X_test))
    sample_df = pd.DataFrame({
        "text": X_test.values,
        "true_label": y_test.values
    }).sample(n=sample_size, random_state=42).reset_index(drop=True)
    sample_df["sample_id"] = [f"T{i+1:02d}" for i in range(len(sample_df))]
    return sample_df


def main():
    print("开始生成M6合同审核案例可视化图...")

    # 1. 读取各模型预测文件
    rf_pred = load_pred("m5_results/m5_rf_opt_predictions.csv", "随机森林优化")
    bert_pred = load_pred("m5_results/m5_roberta_opt_predictions.csv", "RoBERTa优化")
    llm_pred = load_pred("m5_results/m5_llm_opt_predictions.csv", "GLM-4优化")

    # 2. 构建预测矩阵
    pivot_rf = rf_pred.set_index("sample_id")["pred_label"]
    pivot_bert = bert_pred.set_index("sample_id")["pred_label"]
    pivot_llm = llm_pred.set_index("sample_id")["pred_label"]
    true_series = rf_pred.set_index("sample_id")["true_label"]

    matrix_df = pd.DataFrame({
        "真实标签": true_series,
        "随机森林": pivot_rf,
        "RoBERTa": pivot_bert,
        "GLM-4": pivot_llm
    })

    label_to_num = {"无": 0, "低": 1, "中": 2, "高": 3}
    heat_data = matrix_df.applymap(lambda x: label_to_num.get(str(x), 0)).values

    # 3. 合并文本与大模型理由，挑一个高风险案例
    sample_df = build_test_sample_df()
    sample_df = sample_df.merge(
        llm_pred[["sample_id", "true_label", "pred_label", "raw_output"]],
        on="sample_id", how="left", suffixes=("", "_llm")
    )

    high_cases = sample_df[sample_df["true_label"] == "高"]
    if len(high_cases) > 0:
        # 优先挑一个随机森林漏报的大模型识别正确的高风险案例
        high_cases = high_cases.copy()
        rf_map = pivot_rf.to_dict()
        candidate = high_cases[
            high_cases["sample_id"].apply(lambda x: rf_map.get(x) != "高")
        ]
        if len(candidate) > 0:
            case_row = candidate.iloc[0]
        else:
            case_row = high_cases.iloc[0]
    else:
        case_row = sample_df.iloc[0]

    case_text = str(case_row["text"])
    if len(case_text) > 120:
        case_text = case_text[:120] + "..."

    case_id = case_row["sample_id"]
    case_true = case_row["true_label"]
    case_llm = case_row["pred_label"]
    case_llm_raw = str(case_row["raw_output"])
    if len(case_llm_raw) > 450:
        case_llm_raw = case_llm_raw[:450] + "..."

    rf_case_pred = matrix_df.loc[case_id, "随机森林"] if case_id in matrix_df.index else "-"
    bert_case_pred = matrix_df.loc[case_id, "RoBERTa"] if case_id in matrix_df.index else "-"

    # 4. 绘图
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0], height_ratios=[1, 1])

    # 左图：预测矩阵热力图
    ax1 = fig.add_subplot(gs[:, 0])
    im = ax1.imshow(heat_data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=3)
    ax1.set_xticks(np.arange(len(matrix_df.columns)))
    ax1.set_xticklabels(matrix_df.columns, fontsize=11)
    ax1.set_yticks(np.arange(len(matrix_df.index)))
    ax1.set_yticklabels(matrix_df.index, fontsize=8)
    ax1.set_title("图6-1 合同条款多模型预测结果对比", fontsize=14, pad=12)

    for i in range(heat_data.shape[0]):
        for j in range(heat_data.shape[1]):
            label = matrix_df.iloc[i, j]
            ax1.text(j, i, str(label), ha="center", va="center", fontsize=8, color="black")

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_ticks([0, 1, 2, 3])
    cbar.set_ticklabels(["无", "低", "中", "高"])

    # 右上：合同条款文本与预测结果
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.set_title("典型高风险条款审核案例", fontsize=14, pad=10)
    info_text = (
        f"样本编号：{case_id}\n"
        f"真实标签：{case_true}\n"
        f"随机森林预测：{rf_case_pred}\n"
        f"RoBERTa预测：{bert_case_pred}\n"
        f"GLM-4预测：{case_llm}\n\n"
        f"条款原文：\n{case_text}"
    )
    ax2.text(0.01, 0.95, info_text, va="top", fontsize=10, wrap=True)

    # 右下：大模型理由
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    ax3.set_title("GLM-4优化后风险判断理由（截取）", fontsize=13, pad=10)
    ax3.text(0.01, 0.95, case_llm_raw, va="top", fontsize=9, wrap=True)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "contract_case_visualization.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()

    matrix_df.to_csv(os.path.join(OUT_DIR, "contract_case_prediction_matrix.csv"), encoding="utf-8-sig")
    print(f"案例可视化图已保存：{fig_path}")
    print(f"预测矩阵已保存：{os.path.join(OUT_DIR, 'contract_case_prediction_matrix.csv')}")


if __name__ == "__main__":
    main()