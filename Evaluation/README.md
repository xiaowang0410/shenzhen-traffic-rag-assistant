# Evaluation

这个目录负责深圳交规助手的 RAG 评测，不参与线上问答链路。

## 文件职责

- `life_scenario_dataset.py`：构建贴近市民真实使用的生活场景评测集，是正式报告的主评测集。
- `dataset_builder.py`：从知识库文档生成“问题-标准答案-标准来源”的全量文档覆盖题，主要作为压力测试。
- `retrieval_evaluator.py`：评测正确来源是否出现在 Top K 检索结果中。
- `answer_evaluator.py`：评测最终答案是否引用正确来源、覆盖关键点，并在域外问题上正确拒答。
- `report.py`：把评测结果写成面试可讲的 Markdown 报告。
- `run_evaluation.py`：串联题册生成、检索评测、答案评测和报告生成。
- `self_check.py`：轻量自检，验证评测代码本身可以运行。

## 评测口径

检索层看 `Recall@1`、`Recall@3`、`Recall@5`、`MRR`、`Source Group Coverage`。

答案层看 `Source Correct Rate`、`Term Coverage`、`Source Group Coverage`、`Answer Pass Rate`、`Out-of-scope Accuracy`。

广州、北京、上海等非深圳问题属于域外问题，不参与普通检索 Recall，单独计算拒答准确率。

默认运行的是生活场景题：

```powershell
python -m Evaluation.run_evaluation --target-count 500 --retrieval-limit 50 --answer-limit 10 --top-k 5
```

500 道并行评测：

```powershell
python -m Evaluation.run_evaluation --target-count 500 --retrieval-limit 500 --answer-limit 500 --retrieval-workers 6 --answer-workers 3 --top-k 5
```

如果要跑原来的文档覆盖压力测试：

```powershell
python -m Evaluation.run_evaluation --dataset documents --retrieval-limit 50 --skip-answers
```
