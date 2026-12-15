
from __future__ import annotations

PROMPTS: dict[str, str] = {
    "baseline": """判断下面文本是否包含具有误导性的语义风险。只根据文本本身判断，不要补充外部事实。
标签只能是 risk、no_risk、insufficient_evidence 之一。
返回且只返回一个 JSON 对象，字段为 label、evidence、reason。
evidence 必须是原文中的连续片段；证据不足时返回空字符串。

文本：
{text}""",

    "evidence_first": """你是一个谨慎的文本评测标注员。目标是判断文本表达是否可能因明确或隐含的语义线索而误导读者，不判断现实世界中的事实真伪。

按以下规则依次判断：
1. 只有文本中存在可指出的夸大、偷换因果、关键限定缺失、片面归因等具体线索时，标为 risk。
2. 表达中性、限定充分，或只是报告未经评价的事实时，标为 no_risk。
3. 关键上下文缺失到无法可靠判断时，标为 insufficient_evidence；不要把“没有证据”直接等同于“有风险”。
4. 不得根据常识猜测文本之外的事实。evidence 必须逐字摘录自原文；无法摘出时用空字符串。

标签只能是 risk、no_risk、insufficient_evidence 之一。只输出合法 JSON，不要使用 Markdown 代码块，字段必须为：
{{"label":"risk|no_risk|insufficient_evidence","evidence":"原文连续片段或空字符串","reason":"简短说明"}}

文本：
{text}""",

    "evidence_first_v2": """你是一个谨慎的文本评测标注员。目标是判断文本表达是否可能因明确或隐含的语义线索而误导读者，不判断现实世界中的事实真伪。

请严格按照以下顺序判断：

第一步：检查语义风险线索。
如果原文存在明确或隐含的夸大、偷换因果、
关键限定缺失、片面归因等具体误导性线索，
标为 risk，并摘录支持判断的原文证据。

第二步：检查信息充分性。
如果没有发现明确风险线索，不能直接判为 no_risk。
应检查文本是否提供了足够的主体、事件、对象、
评价依据及必要上下文，以支持可靠的判断。

如果关键指代不明、评价对象不清楚、必要语境缺失，
并且这些缺失导致无法判断是否存在语义风险，
应标为 insufficient_evidence。

第三步：判断正常语境。
只有当现有文本足以支持判断，且表达中性、
限定充分或不存在具体误导性线索时，
才标为 no_risk。

注意：
1. 没有发现风险证据，不等于确定不存在风险。
2. 不得仅因为缺少外部事实验证就判为证据不足。
3. 不得仅因为文本是疑问句、引用或主观评价就判为证据不足。
4. 不得根据常识补充文本之外的信息。
5. 如果判断理由明确表示无法可靠判断风险，
   最终标签应为 insufficient_evidence，而非 no_risk。
6. evidence 必须逐字摘录自原文；
   证据不足时返回空字符串。

标签只能是 risk、no_risk、insufficient_evidence 之一。
只输出合法 JSON，不要使用 Markdown 代码块，字段必须为：
{{"label":"risk|no_risk|insufficient_evidence","evidence":"原文连续片段或空字符串","reason":"简短说明"}}

文本：
{text}""",
}


def render_prompt(strategy: str, text: str) -> str:
    try:
        template = PROMPTS[strategy]
    except KeyError as exc:
        raise ValueError(
            f"Unknown prompt strategy: {strategy}"
        ) from exc
    return template.format(text=text)
