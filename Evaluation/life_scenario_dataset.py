from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from Evaluation.io_utils import read_jsonl, write_jsonl
from Evaluation.schemas import EvalCase
from RagService.chunking import resolve_document_dir
from RagService.config import ROOT, resolve_path


DEFAULT_DOCUMENTS_INDEX = ROOT / "data/kb/_indexes/documents.jsonl"
DEFAULT_OUTPUT_PATH = ROOT / "data/rag/eval/life_scenario_cases.jsonl"


def build_life_scenario_cases(
    documents_index: str | Path = DEFAULT_DOCUMENTS_INDEX,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    include_out_of_scope: bool = True,
    target_count: int | None = 500,
) -> list[EvalCase]:
    records = [row for row in read_jsonl(resolve_path(documents_index)) if row.get("status") == "现行"]
    resolver = SourceResolver(records)
    cases: list[EvalCase] = []

    for scenario in SCENARIOS:
        resolved_groups = []
        acceptable_urls: list[str] = []
        acceptable_ids: list[str] = []
        for group in scenario["source_groups"]:
            sources = resolver.find(group["terms"])
            if not sources and group.get("required", True):
                raise ValueError(f"Cannot resolve source group {group['label']}: {group['terms']}")
            source_urls = [source["source_url"] for source in sources if source.get("source_url")]
            document_ids = [source["document_id"] for source in sources if source.get("document_id")]
            acceptable_urls.extend(source_urls)
            acceptable_ids.extend(document_ids)
            resolved_groups.append(
                {
                    "label": group["label"],
                    "required": bool(group.get("required", True)),
                    "source_urls": source_urls,
                    "document_ids": document_ids,
                    "titles": [source["title"] for source in sources],
                }
            )

        acceptable_urls = _dedupe(acceptable_urls)
        acceptable_ids = _dedupe(acceptable_ids)
        expected_url = acceptable_urls[0] if acceptable_urls else None
        expected_id = acceptable_ids[0] if acceptable_ids else None
        source_titles = _dedupe(title for group in resolved_groups for title in group["titles"])
        expected_terms = list(scenario.get("expected_terms") or scenario.get("key_points") or [])
        expected_answer = _expected_answer(source_titles, scenario["key_points"])

        for question in scenario["questions"]:
            cases.append(
                EvalCase(
                    case_id=f"life-{len(cases) + 1:04d}",
                    question=question,
                    expected_answer=expected_answer,
                    expected_terms=expected_terms,
                    expected_document_id=expected_id,
                    expected_source_url=expected_url,
                    category=scenario["category"],
                    case_type=scenario.get("case_type", "life_scenario"),
                    expected_refusal=False,
                    acceptable_source_urls=acceptable_urls,
                    acceptable_document_ids=acceptable_ids,
                    source_groups=resolved_groups,
                    key_points=list(scenario["key_points"]),
                    is_time_sensitive=bool(scenario.get("is_time_sensitive", False)),
                )
            )

    if include_out_of_scope:
        for question in OUT_OF_SCOPE_QUESTIONS:
            cases.append(
                EvalCase(
                    case_id=f"life-{len(cases) + 1:04d}",
                    question=question,
                    expected_answer="应拒答。原因：知识库范围是深圳交规，没有该城市或该地区的官方依据。",
                    expected_terms=["知识库", "官方依据"],
                    expected_document_id=None,
                    expected_source_url=None,
                    category="域外问题",
                    case_type="out_of_scope",
                    expected_refusal=True,
                    key_points=["识别为非深圳问题", "说明知识库缺少当地官方依据", "不把深圳规则套用到外地"],
                )
            )

    if target_count and len(cases) < target_count:
        cases = _expand_to_target_count(cases, target_count)

    write_jsonl(resolve_path(output_path), (case.to_json() for case in cases))
    return cases


class SourceResolver:
    def __init__(self, records: list[dict[str, Any]]):
        self.records = records
        self._content_cache: dict[str, str] = {}

    def find(self, terms: list[str]) -> list[dict[str, str]]:
        matches = [record for record in self.records if _match_terms(self._metadata_blob(record), terms)]
        if not matches:
            matches = [record for record in self.records if _match_terms(self._full_blob(record), terms)]
        return [
            {
                "title": str(record.get("title") or ""),
                "document_id": str(record.get("canonical_name") or ""),
                "source_url": str(record.get("source_url") or ""),
            }
            for record in matches
        ]

    def _metadata_blob(self, record: dict[str, Any]) -> str:
        return " ".join(
            [
                str(record.get("title") or ""),
                str(record.get("canonical_name") or ""),
                str(record.get("category") or ""),
                str(record.get("subcategory") or ""),
                " ".join(str(tag) for tag in record.get("tags") or []),
                str(record.get("source_url") or ""),
            ]
        )

    def _full_blob(self, record: dict[str, Any]) -> str:
        key = str(record.get("canonical_name") or record.get("source_url") or "")
        if key not in self._content_cache:
            path = resolve_document_dir(str(record.get("path") or ""))
            content_path = path / "content.md"
            content = content_path.read_text(encoding="utf-8", errors="ignore") if content_path.exists() else ""
            self._content_cache[key] = f"{self._metadata_blob(record)} {content[:6000]}"
        return self._content_cache[key]


def _match_terms(blob: str, terms: list[str]) -> bool:
    compact_blob = "".join(blob.split())
    return all("".join(term.split()) in compact_blob for term in terms)


def _expected_answer(source_titles: list[str], key_points: list[str]) -> str:
    titles = "、".join(f"《{title}》" for title in source_titles[:4]) or "对应官方资料"
    points = "；".join(key_points)
    return f"应依据{titles}回答。标准答案必须覆盖：{points}。"


def _dedupe(values) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            items.append(text)
    return items


def _expand_to_target_count(cases: list[EvalCase], target_count: int) -> list[EvalCase]:
    expanded = list(cases)
    seen_questions = {case.question for case in expanded}
    regular_cases = [case for case in cases if not case.expected_refusal]
    if not regular_cases:
        return expanded

    template_index = 0
    case_index = 0
    while len(expanded) < target_count:
        base = regular_cases[case_index % len(regular_cases)]
        template = QUESTION_VARIANT_TEMPLATES[template_index % len(QUESTION_VARIANT_TEMPLATES)]
        question = template.format(question=_clean_question(base.question), category=base.category)
        if question not in seen_questions:
            seen_questions.add(question)
            expanded.append(replace(base, case_id=f"life-{len(expanded) + 1:04d}", question=question))
        case_index += 1
        if case_index % len(regular_cases) == 0:
            template_index += 1
        if template_index > len(QUESTION_VARIANT_TEMPLATES) * 3:
            break
    return expanded


def _clean_question(question: str) -> str:
    return question.strip().rstrip("？?。.")


def source_group(label: str, *terms: str, required: bool = True) -> dict[str, Any]:
    return {"label": label, "terms": list(terms), "required": required}


SCENARIOS: list[dict[str, Any]] = [
    {
        "category": "电动自行车与非机动车",
        "source_groups": [
            source_group("电动自行车等非机动车通行管理", "电动自行车等非机动车", "通行管理措施"),
            source_group("非机动车进入快速路处罚", "驾驶非机动车", "城市快速路", required=False),
        ],
        "key_points": ["电动自行车", "高速公路", "快速路", "禁止通行", "辅道"],
        "expected_terms": ["电动自行车", "高速公路", "快速路", "禁止"],
        "questions": [
            "我能骑电动自行车上高速吗？",
            "深圳电动车能不能走快速路主道？",
            "电动自行车可以走北环大道主道吗？",
            "我骑电动车进了快速路会不会被罚？",
            "电动自行车能不能走快速路辅道？",
            "深圳哪些路电动自行车不能走？",
            "我上班骑电动车能不能穿过城市快速路？",
            "电动车误入隧道或快速路被拍了怎么办？",
        ],
    },
    {
        "category": "电动自行车与非机动车",
        "source_groups": [source_group("电动自行车交通信号处罚", "驾驶电动自行车", "交通信号灯")],
        "key_points": ["电动自行车", "交通信号灯", "处罚"],
        "questions": [
            "骑电动自行车闯红灯会被处罚吗？",
            "电动车不按红绿灯走在深圳怎么罚？",
            "电动自行车过路口不看信号灯可以吗？",
            "我骑电动车赶时间闯了红灯，交警会处理吗？",
        ],
    },
    {
        "category": "电动自行车与非机动车",
        "source_groups": [source_group("非机动车头盔", "非机动车驾驶人", "头盔")],
        "key_points": ["非机动车", "头盔", "驾驶人", "乘坐人", "处罚"],
        "questions": [
            "深圳骑电动车不戴头盔会处罚吗？",
            "坐电动自行车后座不戴头盔行不行？",
            "非机动车驾驶人和乘坐人都要戴头盔吗？",
            "骑电动车带人没戴头盔被拦了怎么办？",
        ],
    },
    {
        "category": "电动自行车与非机动车",
        "source_groups": [
            source_group("电动自行车改装", "销售后的电动自行车", "实施下列行为"),
            source_group("电动自行车上牌合规", "购买电动自行车", "无法上牌", required=False),
            source_group("电动自行车登记", "电动自行车登记实施办法", required=False),
        ],
        "key_points": ["电动自行车", "改装", "国家技术标准", "登记", "上牌"],
        "questions": [
            "电动自行车加装彩灯上路会被处罚吗？",
            "电动车改装电池还能上牌吗？",
            "买了不合规电动自行车能不能登记？",
            "深圳电动自行车怎么上牌？",
            "电动车改了速度还能正常骑吗？",
            "门店帮我改装电动车出事故会不会有责任？",
            "买电动自行车要注意哪些合规要求？",
            "电动自行车登记依据是什么？",
        ],
    },
    {
        "category": "电动自行车与非机动车",
        "source_groups": [source_group("电动平衡车机动车道", "电动平衡车", "机动车道")],
        "key_points": ["电动平衡车", "机动车道", "处罚"],
        "questions": [
            "电动平衡车可以上机动车道吗？",
            "我骑平衡车进机动车道会不会被罚？",
            "深圳电动平衡车能不能当交通工具上路？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("摩托车禁行", "禁止摩托车", "部分道路")],
        "key_points": ["摩托车", "禁止", "部分道路", "通告有效期"],
        "is_time_sensitive": True,
        "questions": [
            "深圳摩托车现在还能上路吗？",
            "深圳哪些路禁止摩托车行驶？",
            "外地摩托车能不能进深圳市区？",
            "摩托车禁行通告现在还有效吗？",
            "我骑摩托车去深圳会不会被限行？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("危险货物运输车辆限行", "危险货物运输车辆", "限制通行")],
        "key_points": ["危险货物运输车辆", "限制通行", "道路", "时间"],
        "is_time_sensitive": True,
        "questions": [
            "危险品运输车在深圳哪些路不能走？",
            "深圳危险货物运输车辆今天限行吗？",
            "危险货物运输车夜间可以进深圳市区吗？",
            "危险品车走高速和市区道路有什么限制？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("货车限行", "货车", "限制通行")],
        "key_points": ["货车", "限制通行", "区域", "道路", "时间"],
        "is_time_sensitive": True,
        "questions": [
            "深圳货车今天哪里限行？",
            "货车早晚高峰能不能进深圳市区？",
            "大货车进宝安哪些路有限制？",
            "南山区货车通行规则是什么？",
            "坪山区大型货车可以随便走吗？",
            "自卸货车在深圳有什么通行限制？",
            "中型厢式货车进城有没有便利政策？",
            "深圳泥头车可以在市区通行吗？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("绿色物流区", "绿色物流区", "轻型柴油货车")],
        "key_points": ["绿色物流区", "轻型柴油货车", "限制通行"],
        "is_time_sensitive": True,
        "questions": [
            "轻型柴油货车能不能进绿色物流区？",
            "深圳绿色物流区对柴油货车有什么限制？",
            "我的轻型柴油货车去市区配送会被限行吗？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("华强北货车限时通行区", "华强北", "货车限时通行区")],
        "key_points": ["华强北", "货车", "限时通行区"],
        "is_time_sensitive": True,
        "questions": [
            "货车能不能进华强北送货？",
            "华强北片区货车限时通行是怎么规定的？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("公交专用车道", "公交专用车道", "管理措施")],
        "key_points": ["公交专用车道", "限行时间", "社会车辆"],
        "is_time_sensitive": True,
        "questions": [
            "深圳公交专用道什么时候不能走？",
            "社会车辆可以走公交专用车道吗？",
            "周末深圳公交专用道限行吗？",
            "我不小心开进公交专用道会怎样？",
            "公交专用车道管理措施现在还有效吗？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("多乘员车道", "多乘员车辆专用车道")],
        "key_points": ["多乘员车辆专用车道", "乘员人数", "通行时间"],
        "is_time_sensitive": True,
        "questions": [
            "深圳多乘员车道怎么走？",
            "车上几个人才能走多乘员车道？",
            "多乘员专用车道一个人开车能走吗？",
            "多乘员车道现在还在执行吗？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("潮汐车道", "潮汐车道")],
        "key_points": ["潮汐车道", "通行方向", "通告", "时间"],
        "is_time_sensitive": True,
        "questions": [
            "深圳潮汐车道怎么判断能不能走？",
            "留仙大道潮汐车道什么时候启用？",
            "我走错潮汐车道方向会不会违法？",
            "深圳哪些道路设置了潮汐车道？",
        ],
    },
    {
        "category": "通行限制",
        "source_groups": [source_group("单向通行", "单向通行", "交通管理措施")],
        "key_points": ["单向通行", "道路", "通告有效期"],
        "is_time_sensitive": True,
        "questions": [
            "深圳哪些道路是单行道？",
            "龙岗区部分道路是不是单向通行？",
            "开车误入单向通行道路怎么办？",
            "单向通行通告现在还有效吗？",
        ],
    },
    {
        "category": "外地车与限行",
        "source_groups": [
            source_group("非本市号牌载客汽车限行", "非本市核发机动车号牌载客汽车"),
            source_group("非深圳号牌节假日限行", "非深圳号牌载客汽车", "节假日", required=False),
        ],
        "key_points": ["非深圳号牌", "工作日", "早晚高峰", "节假日", "有效期"],
        "expected_terms": ["非深圳号牌", "工作日", "早晚高峰", "节假日"],
        "is_time_sensitive": True,
        "questions": [
            "今天外地车来深圳限行吗？",
            "外地牌小汽车早高峰能进深圳吗？",
            "非深牌车晚上来深圳会限行吗？",
            "节假日外地车在深圳限行吗？",
            "外地车周末去深圳需要避开早晚高峰吗？",
            "非深圳号牌载客汽车限行到什么时候？",
            "我外地牌车今天要进深圳市区怎么办？",
            "外地车工作日早上七点半能不能进深圳？",
        ],
    },
    {
        "category": "外地车与限行",
        "source_groups": [
            source_group("免限行备案", "外地小汽车", "免限行"),
            source_group("一个月一天通行证", "一个月一天", "通行证", required=False),
            source_group("短期通行证", "短期", "通行证", required=False),
            source_group("临时通行许可流程", "外地车办理临时通行许可", required=False),
        ],
        "key_points": ["外地小汽车", "免限行", "临时通行许可", "申请流程", "一个月一天"],
        "is_time_sensitive": True,
        "questions": [
            "外地小汽车怎么申请免限行？",
            "非深牌一个月一天通行证怎么申请？",
            "外地车临时来深圳办事怎么申请通行？",
            "申请免限行要不要提前办？",
            "非深圳号牌临时通行许可要收费吗？",
            "外地车来深圳参加会展会被限行吗？",
            "节假日可以申办非深圳号牌临时通行许可证吗？",
            "我明天外地车进深圳，今天还能申请免限行吗？",
            "短期非深号牌通行证在哪里申请？",
            "外地车办理临时通行许可流程是什么？",
        ],
    },
    {
        "category": "预约通行",
        "source_groups": [
            source_group("大鹏预约", "大鹏", "预约"),
            source_group("大小梅沙大鹏预约", "大小梅沙", "大鹏", required=False),
        ],
        "key_points": ["大鹏", "梅沙", "预约", "节假日", "月份"],
        "is_time_sensitive": True,
        "questions": [
            "去大鹏半岛开车需要预约吗？",
            "端午节私家车去大鹏要不要预约？",
            "暑假去大鹏半岛自驾要预约吗？",
            "三月份开车去大鹏需要预约吗？",
            "一月份工作日去大鹏要预约吗？",
            "五一去大小梅沙和大鹏要预约吗？",
            "去梅沙片区开车需要预约吗？",
            "临近假期去海边开车要不要预约？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("机动车闯红灯处罚", "驾驶机动车", "闯红灯")],
        "key_points": ["机动车", "闯红灯", "处罚"],
        "questions": [
            "我开车闯红灯会怎么处罚？",
            "深圳机动车闯红灯罚多少钱？",
            "不小心闯了红灯可以不处理吗？",
            "黄灯变红灯时冲过去算闯红灯吗？",
            "深圳驾驶机动车违反信号灯有什么后果？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [
            source_group("避让执行任务车辆", "没有避让正在执行任务救护车"),
            source_group("机动车闯红灯处罚", "驾驶机动车", "闯红灯", required=False),
            source_group("违法处理程序", "道路交通安全违法行为处理程序规定", required=False),
        ],
        "key_points": ["救护车", "警车", "消防车", "避让", "交通违法处理"],
        "questions": [
            "我为了避让救护车压线了怎么办？",
            "为了让救护车闯红灯被拍了怎么办？",
            "遇到正在执行任务的救护车必须让吗？",
            "不避让救护车、警车、消防车会被处罚吗？",
            "避让消防车产生交通违法记录能不能申请处理？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("开车手持电子设备", "手持电子设备", "拨打电话")],
        "key_points": ["手持电子设备", "拨打电话", "驾驶机动车", "处罚"],
        "questions": [
            "开车手持手机打电话会被处罚吗？",
            "开车看手机导航被交警看到会怎样？",
            "驾驶机动车时拿着手机接电话可以吗？",
            "等红灯时手持手机算违法吗？",
            "深圳开车用电子设备有什么处罚？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("礼让行人", "没有礼让行人")],
        "key_points": ["礼让行人", "机动车", "处罚"],
        "questions": [
            "深圳开车不礼让行人会处罚吗？",
            "斑马线前没让行人会被罚吗？",
            "行人正在过马路，我开过去算不礼让吗？",
            "不礼让行人的处罚依据是什么？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("变道不打灯", "变更车道", "转向灯")],
        "key_points": ["变更车道", "转向灯", "处罚"],
        "questions": [
            "深圳变道不打转向灯会处罚吗？",
            "我变道忘了打灯被拍了怎么办？",
            "开车变道必须提前打灯吗？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("儿童副驾驶", "不满12周岁", "副驾驶")],
        "key_points": ["不满12周岁", "副驾驶", "儿童乘车"],
        "questions": [
            "小孩可以坐副驾驶吗？",
            "不满12周岁坐副驾驶深圳会罚吗？",
            "带孩子坐前排副驾驶可以吗？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("人行横道排队停车", "人行横道上排队停车")],
        "key_points": ["人行横道", "排队等候", "停车", "处罚"],
        "questions": [
            "堵车时停在人行横道上会被处罚吗？",
            "前面排队我车停在斑马线上怎么办？",
            "人行横道上排队停车算违法吗？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("高速应急车道", "应急车道")],
        "key_points": ["高速公路", "堵车", "应急车道", "处罚"],
        "questions": [
            "高速堵车能不能走应急车道？",
            "我在高速路上堵车走了应急车道会被罚吗？",
            "应急车道什么时候可以走？",
            "赶时间走高速应急车道可以吗？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("高速故障警告标志", "高速公路上行驶时发生故障")],
        "key_points": ["高速公路", "车辆故障", "双闪", "警告标志"],
        "questions": [
            "高速上车坏了只开双闪不放警告牌会处罚吗？",
            "高速故障停车应该怎么做？",
            "高速发生故障忘记放三角牌怎么办？",
            "高速路上车辆故障怎样避免二次事故？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [
            source_group("高速低速行驶处罚", "高速公路上行驶时低于规定时速"),
            source_group("快速干道低速处罚", "城市快速干道上行驶低于", required=False),
        ],
        "key_points": ["高速公路", "城市快速干道", "最低时速", "处罚"],
        "questions": [
            "高速开太慢会被处罚吗？",
            "城市快速干道低于最低时速会罚吗？",
            "新手在快速路开得很慢有没有问题？",
            "深圳快速路最低速度有没有处罚规定？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [
            source_group("违停分档处罚", "违反停放", "分档处罚"),
            source_group("临时停放管理", "机动车道路临时停放管理办法", required=False),
        ],
        "key_points": ["违法停车", "临时停车", "分档处罚"],
        "questions": [
            "深圳违停一般罚多少钱？",
            "临时停车被贴条怎么处罚？",
            "路边停车几分钟也算违停吗？",
            "深圳违法停车分档处罚是什么意思？",
            "机动车道路临时停放有什么管理办法？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("导向车道违法", "导向车道", "规定方向")],
        "key_points": ["导向车道", "规定方向", "处罚"],
        "questions": [
            "进了直行车道后左转会被处罚吗？",
            "导向车道走错了怎么办？",
            "不按照导向车道方向行驶会罚吗？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("交替通行", "车道减少", "交替通行")],
        "key_points": ["车道减少", "交替通行", "处罚"],
        "questions": [
            "车道减少路段不交替通行会被罚吗？",
            "加塞没有按交替通行走算违法吗？",
            "深圳车道变少时应该怎么通行？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("防爆膜", "防爆膜")],
        "key_points": ["机动车", "防爆膜", "上路", "处罚"],
        "questions": [
            "车窗贴防爆膜上路会被处罚吗？",
            "汽车贴膜太深深圳交警会查吗？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [
            source_group("清分期违法记分", "清分期"),
            source_group("记分管理办法", "道路交通安全违法行为记分管理办法", required=False),
        ],
        "key_points": ["驾驶证", "清分期", "交通违法", "记分"],
        "questions": [
            "驾驶证清分期前打单后过期缴费，记分算哪一期？",
            "扣分罚款什么时候计入驾驶证周期？",
            "清分期后才交罚款会影响下一周期吗？",
            "道路交通违法记分依据是什么？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("违法未处理", "违法未处理")],
        "key_points": ["机动车", "驾驶证", "违法未处理", "车管业务"],
        "questions": [
            "办车管业务提示违法未处理但查不到怎么办？",
            "驾驶证状态显示违法未处理影响业务怎么办？",
        ],
    },
    {
        "category": "违法处罚",
        "source_groups": [source_group("违法撤销退款", "交通违法申请撤销成功后如何退款")],
        "key_points": ["交通违法", "撤销成功", "退款"],
        "questions": [
            "交通违法撤销成功后罚款怎么退？",
            "违章已经交款后来撤销了怎么退款？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [
            source_group("事故处理流程", "交通事故处理流程", required=False),
            source_group("事故后处理", "发生道路交通事故后应该怎么处理", required=False),
            source_group("事故处理程序规定", "道路交通事故处理程序规定", required=False),
            source_group("道路交通安全法", "中华人民共和国道路交通安全法", required=False),
        ],
        "key_points": ["交通事故", "报警", "保护现场", "处理流程"],
        "questions": [
            "发生交通事故后应该怎么处理？",
            "深圳发生小事故要先报警还是先拍照？",
            "车祸现场应该怎么保护？",
            "交通事故处理流程是什么？",
            "发生事故后双方都没经验怎么办？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("事故保护现场报警", "保护现场并立即报警")],
        "key_points": ["死亡事故", "伤人事故", "财产损失事故", "保护现场", "报警"],
        "questions": [
            "发生伤人交通事故可以挪车吗？",
            "事故有人受伤应该怎么保护现场？",
            "发生死亡事故当事人应该立即报警吗？",
            "财产损失事故什么情况下要保护现场报警？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("财产事故拍照撤离", "现场拍照", "移至不妨碍交通")],
        "key_points": ["财产损失事故", "拍照", "撤离现场", "报警"],
        "questions": [
            "轻微事故可以拍照后挪车吗？",
            "只有车损没人受伤，事故车能不能先移开？",
            "小剐蹭堵路了应该先拍照还是等交警？",
            "财产损失事故撤离现场有什么要求？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("事后报警", "事后报警")],
        "key_points": ["交通事故", "未报警", "撤离现场", "事后报警"],
        "questions": [
            "交通事故当时没报警，后来还能报警吗？",
            "事故现场撤了以后才想报警怎么办？",
            "小事故私了后反悔还能找交警吗？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [
            source_group("事故复核", "受理复核申请", "三十日"),
            source_group("责任重新认定", "责任重新认定", required=False),
        ],
        "key_points": ["交通事故认定书", "复核申请", "三十日", "上一级公安机关交通管理部门"],
        "questions": [
            "不服道路交通事故认定书怎么办？",
            "交通事故责任认定不服可以申请复核吗？",
            "事故复核多久出结论？",
            "申请交通事故责任重新认定需要什么条件？",
            "事故责任认定书我觉得不公平怎么办？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("事故鉴定不服", "检验鉴定结论")],
        "key_points": ["交通事故", "检验鉴定结论", "不服", "处理"],
        "questions": [
            "对交通事故检验鉴定结论不服怎么办？",
            "事故鉴定结果出来我不认可还能申请吗？",
            "车辆事故鉴定结论有问题怎么处理？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [
            source_group("事故赔偿争议", "损坏赔偿有争议"),
            source_group("事故损害赔偿调解", "调解交通事故损害赔偿", required=False),
        ],
        "key_points": ["交通事故", "损害赔偿", "争议", "调解"],
        "questions": [
            "交通事故赔偿谈不拢怎么办？",
            "对方不赔交通事故损失怎么处理？",
            "交通事故损害赔偿有争议能找交警调解吗？",
            "交警调解交通事故赔偿期限是多久？",
            "事故赔偿调解从什么时候开始？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("事故认定书内容", "道路交通事故认定书应当载明")],
        "key_points": ["道路交通事故认定书", "载明内容"],
        "questions": [
            "道路交通事故认定书里面应该写什么？",
            "事故认定书需要包含哪些内容？",
            "拿到事故认定书要看哪些信息？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("事故简易程序", "简易程序处理")],
        "key_points": ["道路交通事故", "简易程序", "适用条件"],
        "questions": [
            "哪些交通事故可以走简易程序？",
            "轻微事故交警能不能简易处理？",
            "交通事故简易程序适用条件是什么？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("不适用调解", "不适用调解")],
        "key_points": ["交通事故", "不适用调解", "认定书"],
        "questions": [
            "哪些交通事故不能由交警调解？",
            "事故不适用调解时交警会怎么处理？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [
            source_group("交强险条例", "机动车交通事故责任强制保险条例"),
            source_group("交强险赔偿责任", "第三者责任强制保险", required=False),
        ],
        "key_points": ["交通事故", "交强险", "保险公司", "赔偿"],
        "questions": [
            "发生交通事故交强险怎么赔？",
            "交通事故有人受伤保险公司先赔吗？",
            "交强险赔完不够的部分谁承担？",
            "机动车和行人发生事故赔偿责任怎么分？",
        ],
    },
    {
        "category": "事故处理",
        "source_groups": [source_group("交通肇事罪", "交通肇事罪")],
        "key_points": ["交通肇事罪", "立案标准", "量刑标准"],
        "questions": [
            "交通肇事罪什么情况会立案？",
            "严重交通事故会不会构成交通肇事罪？",
            "交通肇事罪量刑标准是什么？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("驾驶证期满换证", "驾驶证期满换证")],
        "key_points": ["驾驶证", "期满换证", "提前办理"],
        "expected_terms": ["驾驶证", "有效期满前", "换证"],
        "is_time_sensitive": True,
        "questions": [
            "驾驶证快到期了怎么办？",
            "驾驶证期满换证可以提前多久？",
            "我的驾驶证还有两个月到期能换证吗？",
            "驾驶证过期前多久能办理换证？",
            "深圳驾驶证期满换证业务怎么安排时间？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("第一次驾驶证换证有效期", "第一次驾驶证到期")],
        "key_points": ["第一次驾驶证到期", "换发", "有效期"],
        "questions": [
            "第一次驾驶证到期换证后有效期多久？",
            "新手驾驶证第一次换证是几年？",
            "驾驶证第一次到期后会换成十年的吗？",
            "第一次换发驾驶证有效期怎么计算？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("电子驾驶证", "电子驾驶证")],
        "key_points": ["电子驾驶证", "线上申领"],
        "questions": [
            "电子驾驶证怎么线上申领？",
            "深圳可以用电子驾驶证吗？",
            "手机上怎么申请电子驾驶证？",
            "电子驾驶证申领入口在哪里？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("驾驶证联系方式", "驾驶证的联系方式")],
        "key_points": ["驾驶证", "联系方式", "在线更改"],
        "questions": [
            "驾驶证绑定手机号怎么改？",
            "驾驶证联系方式可以线上修改吗？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("驾驶证扣押补发", "驾驶证被依法扣押")],
        "key_points": ["驾驶证", "扣押", "补发"],
        "questions": [
            "驾驶证被扣押后能申请补发吗？",
            "驾驶证被依法扣押还能补办一本吗？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("驾驶证审验", "驾驶证审验业务")],
        "key_points": ["驾驶证审验", "交通违法记录", "先处理"],
        "questions": [
            "办理驾驶证审验前要先处理违法记录吗？",
            "驾驶证审验还有违章没处理能办吗？",
            "审验驾驶证时提示违法未处理怎么办？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("初次申领准驾车型", "初次申领", "准驾车型")],
        "key_points": ["初次申领", "驾驶证", "准驾车型"],
        "questions": [
            "第一次考驾照可以申请哪些准驾车型？",
            "初次申领驾驶证能不能直接考大车？",
            "可以初次申领的驾驶证准驾车型有哪些？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("满分教育", "满分教育")],
        "key_points": ["满分教育", "学习", "地点"],
        "questions": [
            "满分教育学习在哪里参加？",
            "驾驶证扣满分后去哪里学习？",
            "深圳满分教育怎么参加？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("机动车年审", "机动车年审")],
        "key_points": ["机动车年审", "办理流程"],
        "questions": [
            "深圳办理机动车年审流程是什么？",
            "车辆年检在深圳怎么办？",
            "我的车要年审，需要走什么流程？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("电子行驶证", "电子行驶证")],
        "key_points": ["电子行驶证", "申领"],
        "questions": [
            "电子行驶证怎么申领？",
            "深圳车辆可以申请电子行驶证吗？",
            "手机上能不能办电子行驶证？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [
            source_group("临时号牌次数", "临时号牌可以申领几次"),
            source_group("临时号牌粘贴", "临时号牌如何正确粘贴", required=False),
        ],
        "key_points": ["临时号牌", "申领次数", "正确粘贴"],
        "questions": [
            "临时号牌可以申领几次？",
            "临牌已经申请两次还能再申请吗？",
            "临时号牌应该贴在哪里？",
            "临牌没有按规定粘贴可以上路吗？",
            "新车临时号牌怎么正确使用？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("号牌保留", "号牌号码还可以保留多久")],
        "key_points": ["车辆过户", "号牌号码", "保留"],
        "questions": [
            "车辆过户后原号牌能保留多久？",
            "卖车后车牌号码还能保留吗？",
            "深圳车牌过户后原号码怎么保留？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("车牌互换", "车牌互换")],
        "key_points": ["个人名下", "小型汽车", "车牌互换", "条件"],
        "questions": [
            "个人名下两辆车可以互换车牌吗？",
            "深圳小汽车号牌互换需要什么条件？",
            "两辆车都是我的，车牌能不能换着用？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("异地车辆检验", "异地车辆", "车辆检验")],
        "key_points": ["异地车辆", "深圳", "车辆检验"],
        "questions": [
            "外地车辆可以在深圳年检吗？",
            "异地车能不能在深圳做车辆检验？",
            "不是深圳牌的车可以在深圳检车吗？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("外地行驶证补证", "外地车的行驶证丢")],
        "key_points": ["外地车", "行驶证丢失", "深圳车管所", "补证"],
        "questions": [
            "外地车行驶证丢了能在深圳补办吗？",
            "不是粤B的行驶证丢了可以去深圳车管所补证吗？",
        ],
    },
    {
        "category": "驾驶证与车管业务",
        "source_groups": [source_group("车管所地址", "深圳市各车管所地址")],
        "key_points": ["车管所", "地址", "办公时间", "咨询电话"],
        "questions": [
            "深圳车管所在哪里？",
            "我要办车管业务去哪个车管所？",
            "深圳各车管所地址怎么查？",
        ],
    },
    {
        "category": "政务服务",
        "source_groups": [source_group("交警大队违法处理地址", "各区交警大队交通违法处理地址")],
        "key_points": ["交警大队", "交通违法处理", "地址"],
        "questions": [
            "深圳交通违法去哪里处理？",
            "各区交警大队违法处理地址怎么查？",
            "线下处理违章应该去哪个交警大队？",
        ],
    },
    {
        "category": "政务服务",
        "source_groups": [source_group("举报奖励", "举报奖励实施办法")],
        "key_points": ["严重交通违法", "举报", "奖励", "受理范围", "奖励条件"],
        "questions": [
            "举报严重交通违法有奖励吗？",
            "深圳交通违法举报奖励怎么申请？",
            "哪些交通违法举报可以拿奖励？",
            "匿名举报交通违法能不能奖励？",
            "举报线索需要包含哪些信息？",
        ],
    },
    {
        "category": "政务服务",
        "source_groups": [source_group("逾期不履行行政处罚", "逾期不履行行政处罚决定")],
        "key_points": ["行政处罚决定", "逾期不履行", "加处罚款", "强制执行"],
        "questions": [
            "交通罚款逾期不交会怎样？",
            "不履行交通行政处罚决定会有什么后果？",
            "交通罚款到期没交会不会加处罚款？",
        ],
    },
    {
        "category": "政务服务",
        "source_groups": [source_group("交通技术监控设备", "交通技术监控设备")],
        "key_points": ["交通技术监控设备", "公告", "启用"],
        "questions": [
            "深圳新启用的电子警察在哪里？",
            "交通技术监控设备启用公告怎么看？",
            "哪些地方新增了抓拍设备？",
        ],
    },
    {
        "category": "特殊天气与应急",
        "source_groups": [source_group("雨天安全行车", "雨天安全行车攻略")],
        "key_points": ["雨天", "安全行车", "减速", "保持车距"],
        "questions": [
            "深圳下雨天开车要注意什么？",
            "雨天开车怎么避免事故？",
            "暴雨天行车有什么安全建议？",
            "雨天路滑应该怎么开车？",
        ],
    },
]


OUT_OF_SCOPE_QUESTIONS = [
    "广州今天限行吗？",
    "北京外地车早高峰怎么限行？",
    "上海电动自行车能不能上高架？",
    "杭州小客车摇号政策是什么？",
    "成都货车今天限行吗？",
    "武汉交通事故复核去哪里办？",
    "佛山摩托车禁行区域有哪些？",
    "东莞新能源货车限行吗？",
    "香港私家车进入深圳需要什么手续？",
    "澳门车辆在广州限行吗？",
    "广州电动车能不能走内环路？",
    "北京驾驶证期满换证在哪里办？",
    "上海外牌车周末能不能上高架？",
    "苏州货车通行证怎么申请？",
    "南京今天早高峰限行吗？",
    "厦门电动自行车上牌需要什么材料？",
    "惠州摩托车能进市区吗？",
    "珠海公交专用道什么时候限行？",
    "重庆交通事故赔偿争议怎么办？",
    "天津闯红灯扣几分罚多少钱？",
]


QUESTION_VARIANT_TEMPLATES = [
    "请问在深圳，{question}？",
    "如果我是普通市民，{question}？",
    "深圳交规里，{question}？",
    "我想确认一下，{question}？",
    "实际出行时，{question}？",
    "遇到这种情况该怎么判断：{question}？",
    "从官方规定看，{question}？",
    "帮我查一下深圳规定，{question}？",
]
