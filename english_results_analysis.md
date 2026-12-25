# English Writing Draft: Contract Risk Identification

## 1. Abstract

### 1.1 English Abstract

Automated review of Chinese commercial contracts remains challenging because high-risk clauses are rare, domain-specific, and often depend on long-range syntactic cues rather than keyword frequency alone. This project compares conventional machine learning, a fine-tuned Chinese RoBERTa model, and a prompt-engineered large language model on a clause-level contract risk classification task. A cleaned corpus of contract clauses was split under a fixed random seed, and all models were evaluated on the same test split using accuracy, macro-F1, and high-risk recall. Baseline SVM and random forest models achieved high overall accuracy but failed to recall any high-risk clause, revealing a typical majority-class bias under severe class imbalance. A fine-tuned RoBERTa model initially showed the same failure mode; after applying class-weighted cross-entropy loss, it achieved 1.00 accuracy, 1.00 macro-F1, and 1.00 high-risk recall on the current test set, although the small test size calls for cautious interpretation. A GLM-4 model with boundary-aware chain-of-thought prompting improved accuracy from 0.50 to 0.65 and macro-F1 from 0.45 to 0.59, while maintaining 0.67 high-risk recall. Failure analysis shows that low-risk and medium-risk clauses are the main source of confusion, and that lexical features cannot represent the semantic difference between ordinary penalty clauses and unfair high-risk clauses. The results suggest that class-weighted fine-tuning and structured prompt design are both effective for contract risk identification, while a larger and more balanced test set is required for reliable generalization claims.

**Keywords:** contract risk identification; large language model; RoBERTa; class-imbalanced classification; prompt engineering; chain-of-thought; clause-level review

### 1.2 Chinese Abstract

中文商业合同自动审查仍面临明显困难：高风险条款数量稀少、领域性强，且其风险往往取决于长距离句法线索而不是关键词频率。本项目在条款级合同风险分类任务上比较了传统机器学习、中文 RoBERTa 微调模型和提示词工程化的大语言模型。清洗后的合同条款语料在固定随机种子下划分，所有模型在同一测试集上使用准确率、宏平均 F1 和高风险召回率进行评估。基线 SVM 与随机森林整体准确率较高，但高风险召回率为零，暴露出严重类别不平衡下的多数类偏置。微调 RoBERTa 初期也出现同样失败模式；引入类别加权交叉熵损失后，在当前测试集上达到 1.00 准确率、1.00 宏平均 F1 和 1.00 高风险召回率，但测试集规模较小，仍需谨慎解释。采用标签边界定义与思维链提示的 GLM-4 模型将准确率从 0.50 提升至 0.65，宏平均 F1 从 0.45 提升至 0.59，高风险召回率保持 0.67。失败分析表明，低风险与中风险条款是主要混淆来源，词频特征无法表达普通违约金条款与显失公平高风险条款之间的语义差异。结果表明，类别加权微调与结构化提示设计对合同风险识别均有效，但更可靠的一般化结论仍需要更大、更均衡的测试集支撑。

**关键词：** 合同风险识别；大语言模型；RoBERTa；类别不平衡分类；提示词工程；思维链；条款级审查

## 2. Experimental Results and Analysis

### 2.1 Overall Performance and Class-Imbalance Behavior

The main comparison is summarized in Figure 3-1 and Table 3-2. The baseline SVM, random forest, and RoBERTa before optimization all reached an accuracy of 0.85 and a macro-F1 of 0.67, but their high-risk recall remained 0.00. This pattern is consistent with severe class imbalance: high-risk clauses account for only 3 of the 20 test samples, and models trained with standard cross-entropy can minimize loss by predicting the majority classes. The same behavior was observed in the random forest after oversampling and class-weight adjustment, indicating that lexical TF-IDF features alone cannot separate high-risk clauses from ordinary clauses that share similar vocabulary.

### 2.2 Effect of Class-Weighted Fine-Tuning

After replacing standard cross-entropy with class-weighted cross-entropy, the fine-tuned RoBERTa model reached 1.00 accuracy, 1.00 macro-F1, and 1.00 high-risk recall on the current test split, as shown in Figure 4-1 and Table 4-1. The improvement is consistent with the design of weighted loss: by assigning higher weights to medium-risk and high-risk classes, the model is forced to attend to minority-class cues rather than relying on majority-class priors. However, the test set contains only 20 samples, with 3 high-risk samples. A perfect score on such a small split should be treated as a promising signal rather than a robust generalization result. As reported in ContractEval, proprietary and open-source LLMs still require targeted fine-tuning and careful benchmarking in high-stakes legal settings.

### 2.3 Prompt Optimization for the Large Language Model

The GLM-4 model before optimization reached 0.50 accuracy, 0.45 macro-F1, and 0.67 high-risk recall. The low accuracy came mainly from confusion between low-risk and medium-risk clauses. After adding explicit label-boundary definitions and chain-of-thought reasoning to the prompt, accuracy increased to 0.65 and macro-F1 to 0.59, while high-risk recall remained 0.67, as shown in Figure 4-1. This pattern suggests that structured prompting improves label discrimination without necessarily improving minority-class recall further. The result is broadly consistent with the observation that reasoning mode can improve output effectiveness while sometimes reducing correctness on simpler sub-tasks, and with later work showing that chain-of-thought prompting and structured output constraints can improve clause identification accuracy in contract review.

### 2.4 Clause-Level Failure Cases

Figure 5-1 shows the clause-level prediction matrix of the 20 test samples and one representative high-risk case. The matrix reveals three stable patterns. First, SVM, random forest, and RoBERTa before optimization almost never predicted high for high-risk clauses; they mapped these clauses to medium or low. Second, the GLM-4 model after optimization correctly identified more high-risk clauses but over-predicted high for some medium-risk and low-risk clauses. Third, low-risk and medium-risk clauses with similar surface wording were the most frequent source of disagreement. In the representative case, the clause stating that any dispute arising from the contract shall be submitted to the court where Party A is located was labeled high-risk, but the random forest and RoBERTa predicted medium-risk, while GLM-4 also predicted medium-risk and gave a short explanation about exclusive jurisdiction limiting Party B’s rights. This case illustrates that the boundary between medium and high is not only a lexical issue but also a legal-interpretation issue.

### 2.5 Implications for Visualization and Final Reporting

The comparison supports two conclusions for the final report. First, overall accuracy is misleading under class imbalance; high-risk recall and macro-F1 must be reported together. Second, the improvement from class-weighted loss and structured prompting is real on the current test set, but the small test size limits the strength of the claim. The final report will therefore present the M4 comparison and M5 optimization as evidence that class weighting and prompt structure are useful design choices, while explicitly flagging the need for a larger and more balanced evaluation set.

## 3. Chinese Translation

### 3.1 整体性能与类别不平衡行为

主要对比结果见图3-1和表3-2。基线SVM、随机森林以及优化前的RoBERTa均达到0.85准确率和0.67宏平均F1，但高风险召回率均为0.00。这一模式与严重类别不平衡一致：高风险条款在20条测试样本中仅占3条，采用标准交叉熵训练的模型可以通过预测多数类来最小化损失。随机森林在过采样和类别权重调整后仍出现相同行为，说明仅靠TF-IDF词频特征无法将高风险条款与共享相似词汇的普通条款区分开。

### 3.2 类别加权微调的效果

将标准交叉熵替换为类别加权交叉熵后，微调RoBERTa在当前测试集上达到1.00准确率、1.00宏平均F1和1.00高风险召回率，见图4-1和表4-1。该提升与加权损失的设计一致：通过给中风险和高风险类别更高权重，模型被迫关注少数类线索，而不是依赖多数类先验。但测试集仅有20条样本，其中高风险仅3条，因此小样本上的满分应视为有希望的信号，而不是稳健的泛化结论。ContractEval也指出，在高风险法律场景中，开源模型仍需要针对性微调和谨慎的基准评估。

### 3.3 大模型提示词优化

优化前GLM-4达到0.50准确率、0.45宏平均F1和0.67高风险召回率，低准确率主要来自低风险与中风险条款之间的混淆。加入明确标签边界定义和思维链推理后，准确率提升至0.65，宏平均F1提升至0.59，高风险召回率保持0.67，见图4-1。该模式说明结构化提示可以改善标签区分度，但不一定进一步提高少数类召回。该结果与“推理模式可能提高输出有效性、但在简单子任务上降低正确性”的观察基本一致，也与后续工作中“思维链提示和结构化输出约束可提高合同审查条款识别准确率”的结论一致。

### 3.4 条款级失败案例

图5-1展示了20条测试样本的条款级预测矩阵和一个典型高风险案例。矩阵呈现三个稳定模式。第一，SVM、随机森林和优化前RoBERTa几乎从不把高风险条款预测为高，而是映射为中或低。第二，优化后GLM-4识别出更多高风险条款，但对部分中风险和低风险条款过度预测为高。第三，表面措辞相似的低风险与中风险条款是分歧最频繁的来源。在典型案例中，约定争议由甲方所在地法院排他管辖的条款被标注为高风险，但随机森林和RoBERTa预测为中风险，GLM-4也预测为中风险，并给出排他性管辖条款可能限制乙方权益的简短理由。该案例说明中风险与高风险的边界不仅是词汇问题，也是法律解释问题。

### 3.5 对可视化与最终报告的启示

该对比支持两个结论。第一，在类别不平衡下整体准确率具有误导性，高风险召回率与宏平均F1必须同时报告。第二，类别加权损失和结构化提示在当前测试集上的提升是真实的，但测试集规模限制了结论强度。因此最终报告将把M4对比与M5优化呈现为类别加权和提示结构是有效设计选择的证据，同时明确标注需要更大、更均衡的评估集。

## 4. References

### 4.1 English References

[1] Shuang Liu, Zelong Li, Ruoyun Ma, Haiyan Zhao, Mengnan Du. ContractEval: Benchmarking LLMs for Clause-Level Legal Risk Identification in Commercial Contracts. arXiv:2508.03080, 2025. https://arxiv.org/abs/2508.03080

[2] Amrita Singh, et al. A Survey of Classification Tasks and Approaches for Legal Contracts. arXiv:2507.21108, 2025. https://arxiv.org/abs/2507.21108

[3] Metadata Extraction Leveraging Large Language Models. arXiv:2510.19334, 2025. https://arxiv.org/abs/2510.19334

### 4.2 Chinese References

[4] 李江伟, 陈思敏, 徐跃, 许励. 基于大模型技术的合同审查应用. 邮政研究, 2026. DOI:10.13955/j.yzyj.2026.03.02.06

[5] 王浩畅, 郑冠彧, 赵铁军. 面向合同信息抽取的动态多任务学习方法. 软件学报, 2024. https://doi.org/10.13328/j.cnki.jos.006931

## 5. Notes

- This file is an independent English writing draft for M6. The section numbers are local to this file and do not depend on the weekly report numbering.
- Figure and table references should be synchronized with the final Chinese report before submission.
- The English abstract and chapter were written by the author and language-polished with AI assistance.
