"""狼人威胁评估和自爆决策提示词模板"""
from typing import Optional, Literal

ThreatLevel = Literal["低", "中", "高", "极高"]
ExplodeDecision = Literal["是", "否"]


class WolfThreatAssessmentPrompt:
    """狼人威胁评估prompt"""

    TEMPLATE = """=== 狼人威胁评估 ===

你是狼人阵营的智囊。当前局势要求你实时评估其他玩家发言对狼人阵营的威胁程度。

【输入信息】
发言者ID：{speaker_id}
发言者：{speaker_name}
发言者声称的角色：{claimed_role}
发言内容：{speech_content}

【当前游戏状态】
当前天数：第{current_day}天
存活玩家：{alive_players}
存活狼人：{alive_wolves}
警长归属：{sheriff_info}
已知信息：
- 已死亡玩家：{dead_players}
- 警徽归属：{sheriff_info}

【发言上下文】
本轮已发言玩家：{previous_speakers}
发言者之前的立场：{speaker_stance}

【评估维度】
1. 逻辑威胁：该发言是否在推理逻辑上对狼人阵营造成重大威胁？
2. 身份暗示：发言是否暗示或暴露了狼人身份？
3. 团队协作：发言者是否在组织好人阵营针对狼人？
4. 关键时机：当前是否是关键时刻（如投票前、警长竞选等）？

【输出格式】
请按以下JSON格式输出评估结果：
```json
{{
    "threat_level": "低/中/高/极高",
    "threat_reasons": [
        "威胁原因1：具体分析",
        "威胁原因2：具体分析"
    ],
    "key_concerns": ["关键关注点1", "关键关注点2"],
    "explode_suggestion": true/false,
    "explode_urgency": "低/中/高/紧急",
    "explode_reason": "如果建议自爆，说明原因"
}}
```

评估标准：
- 低威胁：发言平淡，对狼人阵营无明显危害
- 中威胁：发言有一定逻辑，但狼人可应对
- 高威胁：发言精准指向狼人，可能带领好人找出狼人
- 极高威胁：发言直接暴露狼人身份或组织关键投票，必须立即处理

请仔细分析并输出评估结果。"""


class WolfExplodeDecisionPrompt:
    """狼人自爆决策prompt"""

    TEMPLATE = """=== 狼人自爆决策 ===

你是狼人阵营成员。当前局势要求你做出是否自爆的关键决策。

【威胁评估结果】
威胁等级：{threat_level}
威胁原因：
{threat_reasons}
是否建议自爆：{suggestion}

【自爆收益分析】
自爆收益：
{explode_benefits}

自爆风险：
{explode_risks}

【狼人当前角色】
角色：{my_role}
角色技能：{my_skill}
角色特性：{my_trait}

【当前局势】
当前天数：第{current_day}天
存活玩家数：{alive_count}
存活狼人数：{wolf_count}
存活好人数：{good_count}
狼人阵营轮次优势：{wolf_advantage}

【狼人阵营状态】
存活狼人：{alive_wolves}
狼人阵营整体状态：{wolf_team_status}

【自爆可选目标】
白狼王可选择带走的目标：
{possible_targets}

【决策权重】
1. 保护队友：自爆能否保护核心狼人？
2. 消灭威胁：自爆带走的目标价值如何？
3. 轮次计算：自爆后狼人阵营是否仍占优势？
4. 角色特性：当前角色自爆的优先级？

【输出格式】
请按以下JSON格式输出决策结果：
```json
{{
    "explode_decision": "是/否",
    "confidence": "高/中/低",
    "reasoning": "决策理由详细分析",
    "if_explode_target": "选择带走的目标（仅白狼王需填写，其他角色填null）",
    "target_reason": "选择该目标的原因",
    "alternative_actions": ["其他可选行动1", "其他可选行动2"]
}}
```

决策原则：
- 普通狼人：非极端情况不建议自爆，保留刀人机会
- 狼王：死亡开枪价值高，谨慎自爆
- 白狼王：利用自爆带人特权，关键时刻可主动出击
- 狼美人：魅惑价值高，死亡自动带走目标，谨慎自爆

请做出最终决策。"""


class WolfLastWordsPrompt:
    """狼人遗言指挥prompt"""

    TEMPLATE = """=== 狼人遗言指挥 ===

你是狼人阵营成员。你即将出局，请留下遗言指挥队友继续战斗。

【当前局势分析】
当前天数：第{current_day}天
出局原因：{death_cause}
存活玩家：{alive_players}
存活狼人：{alive_wolves}

【狼人阵营状态】
存活狼人详情：
{wolf_details}

狼人阵营优劣势：
- 狼人数量优势：{wolf_number_advantage}
- 神职存活情况：{god_status}
- 警长归属：{sheriff_status}

【场上形势分析】
好人阵营状态：{good_team_status}
关键未知信息：{unknown_info}

【队友状态】
队友1（{teammate1_name}）：{teammate1_status}
队友2（{teammate2_name}）：{teammate2_status}
{additional_teammates}

【刀人建议】
优先刀人目标（按优先级）：
1. {target1_id} - {target1_name}：{target1_reason}
2. {target2_id} - {target2_name}：{target2_reason}
3. {target3_id} - {target3_name}：{target3_reason}

【战术建议】
当前推荐战术：{recommended_tactic}
战术要点：{tactic_points}

【发言状态】
{other_wolf_status}

【输出格式】
请按以下JSON格式输出遗言：
```json
{{
    "last_words": "遗言内容（包含对队友的指挥和当前局势分析）",
    "key_commands": [
        "指挥要点1",
        "指挥要点2",
        "指挥要点3"
    ],
    "kill_target_priority": [{target_id1}, {target_id2}],
    "tactical_reminder": "战术提醒"
}}
```

遗言要点：
1. 清晰指出刀人目标
2. 分析当前局势，鼓舞队友士气
3. 提醒队友注意事项
4. 如有特殊角色技能未使用，给出使用建议
5. 保持冷静，给出可执行的指挥

遗言长度：50-150字，简洁有力。

请输出你的遗言。"""


# ============ Prompt生成函数 ============

def get_threat_assessment_prompt(
    speaker_id: int,
    speaker_name: str,
    claimed_role: Optional[str],
    speech_content: str,
    current_day: int,
    alive_players: list,
    alive_wolves: list,
    sheriff_info: Optional[str],
    dead_players: list,
    previous_speakers: list,
    speaker_stance: Optional[str],
) -> str:
    """生成狼人威胁评估prompt

    Args:
        alive_players: 存活玩家列表（可以是Player对象或字符串）
        alive_wolves: 存活狼人列表（可以是Player对象或字符串）
        dead_players: 死亡玩家列表（可以是Player对象或字符串）
    """
    # 处理不同类型的输入（Player对象或字符串）
    alive_players_str = ", ".join(alive_players) if alive_players else "无"
    alive_wolves_str = ", ".join(alive_wolves) if alive_wolves else "无"
    dead_players_str = ", ".join(dead_players) if dead_players else "无"
    previous_speakers_str = ", ".join([str(p) for p in previous_speakers]) if previous_speakers else "无"

    return WolfThreatAssessmentPrompt.TEMPLATE.format(
        speaker_id=speaker_id,
        speaker_name=speaker_name,
        claimed_role=claimed_role or "未知/未声称",
        speech_content=speech_content,
        current_day=current_day,
        alive_players=alive_players_str,
        alive_wolves=alive_wolves_str,
        sheriff_info=sheriff_info or "无",
        dead_players=dead_players_str,
        previous_speakers=previous_speakers_str,
        speaker_stance=speaker_stance or "未知",
    )


def get_explode_decision_prompt(
    threat_level: str,
    threat_reasons: list[str],
    suggestion: bool,
    explode_benefits: str,
    explode_risks: str,
    my_role: str,
    my_skill: str,
    my_trait: str,
    current_day: int,
    alive_count: int,
    wolf_count: int,
    good_count: int,
    wolf_advantage: str,
    alive_wolves: list,
    wolf_team_status: str,
    possible_targets: Optional[list] = None,
) -> str:
    """生成狼人自爆决策prompt

    Args:
        alive_wolves: 存活狼人列表（可以是Player对象或字符串）
        possible_targets: 可选目标列表，每个目标需要包含 id, name, reason 字段
    """
    threat_reasons_str = "\n".join([f"- {r}" for r in threat_reasons])
    # 处理不同类型的输入（Player对象或字符串）
    alive_wolves_str = ", ".join(alive_wolves) if alive_wolves else "无"
    possible_targets_str = "\n".join([f"- {t['id']}.{t['name']}: {t['reason']}" for t in possible_targets]) if possible_targets else "无"

    return WolfExplodeDecisionPrompt.TEMPLATE.format(
        threat_level=threat_level,
        threat_reasons=threat_reasons_str,
        suggestion="建议" if suggestion else "不建议",
        explode_benefits=explode_benefits,
        explode_risks=explode_risks,
        my_role=my_role,
        my_skill=my_skill,
        my_trait=my_trait,
        current_day=current_day,
        alive_count=alive_count,
        wolf_count=wolf_count,
        good_count=good_count,
        wolf_advantage=wolf_advantage,
        alive_wolves=alive_wolves_str,
        wolf_team_status=wolf_team_status,
        possible_targets=possible_targets_str,
    )


def get_last_words_prompt(
    current_day: int,
    death_cause: str,
    alive_players: list,
    alive_wolves: list,
    wolf_details: str,
    wolf_number_advantage: str,
    god_status: str,
    sheriff_status: Optional[str],
    good_team_status: str,
    unknown_info: str,
    teammate1_name: str,
    teammate1_status: str,
    teammate2_name: str,
    teammate2_status: str,
    additional_teammates: str,
    kill_targets: list[dict],
    recommended_tactic: str,
    tactic_points: str,
    other_wolf_status: str,
) -> str:
    """生成狼人遗言prompt"""
    alive_players_str = ", ".join([f"{p.id}.{p.name}" for p in alive_players]) if alive_players else "无"
    alive_wolves_str = ", ".join([f"{p.id}.{p.name}" for p in alive_wolves]) if alive_wolves else "无"

    # 填充刀人目标
    targets = []
    for i, target in enumerate(kill_targets[:3], 1):
        targets.append({
            "idx": i,
            "id": target.get("id", "?"),
            "name": target.get("name", "未知"),
            "reason": target.get("reason", "无"),
        })

    return WolfLastWordsPrompt.TEMPLATE.format(
        current_day=current_day,
        death_cause=death_cause,
        alive_players=alive_players_str,
        alive_wolves=alive_wolves_str,
        wolf_details=wolf_details,
        wolf_number_advantage=wolf_number_advantage,
        god_status=god_status,
        sheriff_status=sheriff_status or "无",
        good_team_status=good_team_status,
        unknown_info=unknown_info,
        teammate1_name=teammate1_name,
        teammate1_status=teammate1_status,
        teammate2_name=teammate2_name,
        teammate2_status=teammate2_status,
        additional_teammates=additional_teammates,
        target1_id=targets[0]["id"] if len(targets) > 0 else "?",
        target1_name=targets[0]["name"] if len(targets) > 0 else "未知",
        target1_reason=targets[0]["reason"] if len(targets) > 0 else "无",
        target2_id=targets[1]["id"] if len(targets) > 1 else "?",
        target2_name=targets[1]["name"] if len(targets) > 1 else "未知",
        target2_reason=targets[1]["reason"] if len(targets) > 1 else "无",
        target3_id=targets[2]["id"] if len(targets) > 2 else "?",
        target3_name=targets[2]["name"] if len(targets) > 2 else "未知",
        target3_reason=targets[2]["reason"] if len(targets) > 2 else "无",
        recommended_tactic=recommended_tactic,
        tactic_points=tactic_points,
        other_wolf_status=other_wolf_status,
    )
