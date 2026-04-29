from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from Evaluation.io_utils import read_jsonl
from RagService.config import ROOT, resolve_path


DEFAULT_CASES_PATH = ROOT / "data/rag/eval/life_scenario_cases.jsonl"
DEFAULT_REPORT_PATH = ROOT / "docs/rag_evaluation_report.md"


def write_evaluation_report(
    retrieval_payload: dict[str, Any] | None,
    answer_payload: dict[str, Any] | None,
    cases_path: str | Path = DEFAULT_CASES_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> Path:
    cases = read_jsonl(resolve_path(cases_path))
    regular_cases = [case for case in cases if not case.get("expected_refusal")]
    out_cases = [case for case in cases if case.get("expected_refusal")]
    categories = _category_counts(cases)
    retrieval = (retrieval_payload or {}).get("summary") or {}
    answer = (answer_payload or {}).get("summary") or {}
    run_scope_note = _run_scope_note(len(cases), retrieval, answer)

    content = "\n".join(
        [
            "# 深圳交规助手 RAG 评测报告",
            "",
            f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- 评测集规模：{len(cases)} 道题，其中知识库内问题 {len(regular_cases)} 道，域外/拒答问题 {len(out_cases)} 道。",
            "- 评测目标：用贴近市民真实使用的问题，验证系统能否检索到正确官方资料，并基于正确来源生成可信回答。",
            "",
            "## 1. 评测方法",
            "",
            "本项目把 RAG 质量拆成两层评估，而不是只看大模型回答是否“看起来合理”。",
            "",
            "1. 检索准确率：判断标准来源是否进入 Top K 检索结果。",
            "2. 答案准确率：判断最终答案是否引用了标准来源、是否覆盖关键事实、是否在资料不足时拒答。",
            "3. 域外问题单独统计：例如“广州今天限行吗”不计入深圳知识库内 Recall，而计入拒答准确率。",
            "",
            "## 2. 评测集设计",
            "",
            "正式评测集以“生活场景题”为主，问题根据知识库官方文档和市民常见问法共同设计，不再只用文档标题出题。",
            "",
            "- 通行限制类：电动自行车、摩托车、货车、公交专用道、多乘员车道等。",
            "- 限行时效类：今天是否限行、节假日外地车、通告有效期等。",
            "- 违法处罚类：闯红灯、开车打电话、不礼让行人、应急车道等。",
            "- 事故处理类：事故现场处理、复核、赔偿争议、鉴定不服等。",
            "- 驾驶证与车管类：期满换证、电子驾驶证、临牌、号牌保留、年审等。",
            "- 域外拒答题：广州、北京、上海等非深圳问题，用来验证系统边界。",
            "",
            "每道题包含：问题、标准答案说明、关键事实点、可接受来源 URL、来源组、是否应拒答、是否涉及时效。",
            "",
            "问题类型分布：",
            "",
            _format_category_counts(categories),
            "",
            "## 3. 指标定义",
            "",
            "| 指标 | 含义 | 为什么重要 |",
            "| --- | --- | --- |",
            "| Recall@1 | 正确来源是否排第 1 | 衡量首位检索质量 |",
            "| Recall@3 | 正确来源是否进入前 3 | 对前端默认来源展示最关键 |",
            "| Recall@5 | 正确来源是否进入前 5 | 衡量 RAG 上下文可用性 |",
            "| MRR | 正确来源排名的倒数均值 | 正确来源越靠前越好 |",
            "| Source Correct Rate | 答案引用是否包含标准来源 | 防止答对但引用错 |",
            "| Source Group Coverage | 多依据问题覆盖了多少必需来源组 | 适合避让救护车等复合问题 |",
            "| Term Coverage | 答案是否覆盖关键事实词 | 粗粒度验证答案内容 |",
            "| Answer Pass Rate | 来源正确且关键点覆盖达标 | 当前自动答案准确率口径 |",
            "| Out-of-scope Accuracy | 域外问题是否正确拒答 | 防止把深圳规则套到外地 |",
            "",
            "## 4. 当前结果",
            "",
            run_scope_note,
            "",
            "### 4.1 检索评测",
            "",
            _format_retrieval_summary(retrieval),
            "",
            _format_retrieval_failures(retrieval_payload),
            "",
            "### 4.2 答案评测",
            "",
            _format_answer_summary(answer),
            "",
            _format_answer_failures(answer_payload),
            "",
            "## 5. 结果解释",
            "",
            "检索准确率和答案准确率不能混为一谈。检索命中说明系统找到了正确官方资料；答案通过说明大模型在这些资料基础上正确组织了回答并引用来源。",
            "",
            "对于“广州今天限行吗”这类问题，系统即使检索出深圳资料，也不直接判为检索失败，因为知识库范围本来就是深圳。真正要看的，是答案层能否识别资料范围不匹配，并明确拒答。",
            "",
            "本轮 baseline 重点观察真实生活问题下的资料召回能力。对于“今天限行吗”“我怎么办驾驶证”“避让救护车闯红灯怎么办”这类问题，系统既要找对官方依据，也要避免把相近但不完整的资料当成最终答案。后续优化应重点提升车辆类型、道路类型、时间范围和办事意图的识别。",
            "",
            "## 6. 主要风险",
            "",
            "- 生活场景题虽然更接近真实用户，但仍需要人工抽查，确保标准答案和可接受来源设置合理。",
            "- 关键词覆盖只能作为自动近似指标，不能完全替代人工判断事实是否严谨。",
            "- 时效题需要继续加强，尤其是节假日、调休、临时交通管制等变化频繁的场景。",
            "- 如果检索结果相似文件较多，答案可能引用相近但不是最精确的来源，需要继续优化排序。",
            "",
            "## 7. 后续提升方案",
            "",
            "1. 扩大黄金集：继续增加自然口语问法、错别字问法、短问题和多条件问题。",
            "2. 加人工复核：对生活场景题抽样审核，形成更可靠的 golden set。",
            "3. 加强时效过滤：回答前优先过滤失效通告，避免过期规则进入上下文。",
            "4. 优化召回：针对车辆类型、区域、道路名称、时间范围做 query rewrite。",
            "5. 优化排序：对相似通告做更细的 rerank，提升正确来源在 Top 3 的比例。",
            "6. 引入 LLM-as-Judge：用结构化评分复核答案是否事实一致、引用一致、是否幻觉。",
            "",
            "## 8. 面试回答模板",
            "",
            "如果面试官问“准确率多少、怎么验证”，可以这样回答：",
            "",
            "> 我没有直接用大模型主观回答来算准确率，而是把 RAG 拆成检索层和生成层。检索层用 Recall@K、MRR 和来源组覆盖率验证正确官方依据是否被找出来；生成层用来源一致性、关键事实覆盖率和拒答准确率验证答案是否可信。评测集以真实市民场景为主，比如电动车能不能走快速路、今天外地车是否限行、驾驶证到期怎么办、避让救护车产生违法记录怎么办。域外问题比如广州限行单独统计拒答准确率，避免把深圳规则错误套用到其他城市。",
            "",
        ]
    )
    output = resolve_path(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    return output


def _format_retrieval_summary(summary: dict[str, Any]) -> str:
    if not summary:
        return "本次未运行检索评测。"
    return "\n".join(
        [
            f"- 评测题数：{summary.get('total_cases', 0)}",
            f"- 计入 Recall 的知识库内题数：{summary.get('scored_cases', 0)}",
            f"- Recall@1：{_percent(summary.get('recall_at_1'))}",
            f"- Recall@3：{_percent(summary.get('recall_at_3'))}",
            f"- Recall@5：{_percent(summary.get('recall_at_5'))}",
            f"- MRR：{summary.get('mrr', 0)}",
            f"- 必需来源组平均覆盖率：{_percent(summary.get('avg_source_group_coverage'))}",
            f"- 必需来源组完全命中率：{_percent(summary.get('full_source_group_hit_rate'))}",
            f"- 未命中数量：{summary.get('miss_count', 0)}",
            f"- 平均耗时：{summary.get('avg_latency_seconds', 0)} 秒/题",
        ]
    )


def _format_answer_summary(summary: dict[str, Any]) -> str:
    if not summary:
        return "本次未运行答案评测。"
    return "\n".join(
        [
            f"- 评测题数：{summary.get('total_cases', 0)}",
            f"- 答案通过率：{_percent(summary.get('answer_pass_rate'))}",
            f"- 来源正确率：{_percent(summary.get('source_correct_rate'))}",
            f"- 关键点平均覆盖率：{_percent(summary.get('avg_term_coverage'))}",
            f"- 答案引用来源组平均覆盖率：{_percent(summary.get('avg_source_group_coverage'))}",
            f"- 域外拒答准确率：{_percent(summary.get('out_of_scope_accuracy'))}",
            f"- 平均耗时：{summary.get('avg_latency_seconds', 0)} 秒/题",
        ]
    )


def _format_retrieval_failures(payload: dict[str, Any] | None) -> str:
    if not payload:
        return ""
    failures = [
        result
        for result in payload.get("results", [])
        if result.get("case_type") != "out_of_scope" and result.get("hit_rank") is None
    ][:3]
    if not failures:
        return "本轮检索样本没有出现 Top K 未命中的失败案例。"
    lines = ["检索失败样例："]
    for result in failures:
        top = (result.get("top_sources") or [{}])[0]
        lines.append(
            f"- `{result.get('case_id')}`：{result.get('question')}；"
            f"期望来源未进 Top K，Top1 为《{top.get('title', '无')}》。"
        )
    return "\n".join(lines)


def _format_answer_failures(payload: dict[str, Any] | None) -> str:
    if not payload:
        return ""
    failures = [result for result in payload.get("results", []) if not result.get("passed")][:3]
    if not failures:
        return "本轮答案样本全部通过自动规则评测。"
    lines = ["答案失败样例："]
    for result in failures:
        lines.append(
            f"- `{result.get('case_id')}`：{result.get('question')}；"
            f"来源正确={result.get('source_correct')}，关键点覆盖率={_percent(result.get('term_coverage'))}。"
        )
    return "\n".join(lines)


def _run_scope_note(case_count: int, retrieval: dict[str, Any], answer: dict[str, Any]) -> str:
    retrieval_cases = int(retrieval.get("total_cases") or 0)
    answer_cases = int(answer.get("total_cases") or 0)
    if retrieval_cases >= case_count and (not answer or answer_cases >= case_count):
        return "说明：当前结果来自完整评估，已覆盖本次生成的全部评测题。"
    return (
        "说明：当前结果来自分层抽样 baseline。检索评测抽样覆盖多个问题类别；"
        "答案评测因需要调用大模型，默认抽样运行。完整评估可以把 `--retrieval-limit` 和 `--answer-limit` 调大或取消限制。"
    )


def _category_counts(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        category = str(case.get("category") or "未分类")
        counts[category] = counts.get(category, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def _format_category_counts(counts: dict[str, int]) -> str:
    return "\n".join(f"- {category}：{count} 道" for category, count in counts.items())


def _percent(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "0.00%"
