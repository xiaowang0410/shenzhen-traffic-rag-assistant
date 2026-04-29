from __future__ import annotations

import re

from RagService.schemas import SearchHit


AUTHORITY_BONUS = {
    "基础法规条例": 0.008,
    "时效性更新库": 0.007,
    "交通事故核心": 0.006,
    "交通违法判定与处罚": 0.005,
    "通行规则细则": 0.004,
    "车辆与驾驶人管理": 0.003,
    "交管政务与便民规则": 0.002,
    "典型事故案例": -0.004,
    "derived": -0.008,
}
CURRENT_QUERY = re.compile(r"现在|现行|最新|目前|还能|能不能|可不可以|是否可以|怎么执行")
INTENT_TERMS = {
    "外地车": ("非深圳号牌", "非深号牌", "外地车", "临时通行", "载客汽车"),
    "外地牌": ("非深圳号牌", "非深号牌", "临时通行", "载客汽车"),
    "电动车": ("电动自行车", "非机动车"),
    "电动自行车": ("电动自行车", "非机动车"),
    "摩托车": ("摩托车",),
    "事故认定书": ("道路交通事故认定书", "复核"),
}


def apply_legal_ranking_rules(query: str, hits: list[SearchHit]) -> list[SearchHit]:
    wants_current = bool(CURRENT_QUERY.search(query))
    for hit in hits:
        bonus = AUTHORITY_BONUS.get(hit.chunk.category, 0.0)
        if hit.chunk.status == "现行":
            bonus += 0.004
        elif wants_current:
            bonus -= 1.0
        if "案例" in hit.chunk.category and not re.search(r"案例|现实|事故|怎么处理|怎么判", query):
            bonus -= 0.006
        if "深圳" in hit.chunk.source_org:
            bonus += 0.002
        haystack = f"{hit.chunk.title}\n{hit.chunk.text}"
        for trigger, terms in INTENT_TERMS.items():
            if trigger in query and any(term in haystack for term in terms):
                bonus += 0.012
        hit.rule_score = bonus
        hit.score = float(hit.score) + bonus
    return sorted(hits, key=lambda item: item.score, reverse=True)
