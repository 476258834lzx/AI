"""狼人战术分工系统 - 基于emotion_skills的狼队策略"""
import random
from typing import Optional, Dict, List
from .roles import RoleType, WOLF_ROLE_TYPES

# 所有可用任务
ALL_TASKS = ["bluff", "hook", "rush", "frame", "silent"]
ALL_NIGHT_ROLES = ["leader", "bluffer", "rusher", "supporter", "saboteur"]

# 发言风格到任务的映射
SPEECH_STYLE_ASSIGNMENTS = {
    "rational": {
        "name": "理性型",
        "day_task": "bluff",  # 悍跳 - 逻辑清晰，适合对跳
        "night_role": "leader",  # 主导决策
        "description": "逻辑清晰，分析冷静，适合悍跳预言家"
    },
    "agitation": {
        "name": "煽动型",
        "day_task": "rush",  # 冲票
        "night_role": "rusher",  # 主导冲锋
        "description": "善于说服他人，影响力强，适合冲票带队"
    },
    "performance": {
        "name": "表演型",
        "day_task": "hook",  # 倒钩
        "night_role": "supporter",  # 暗中配合
        "description": "演技出色，伪装自然，适合倒钩站边真预言家"
    },
    "pressure": {
        "name": "压力型",
        "day_task": "frame",  # 互踩做身份
        "night_role": "saboteur",  # 搅局者
        "description": "善于施压，让对手紧张，适合互踩做身份"
    },
    "pua": {
        "name": "PUA型",
        "day_task": "frame",  # 扰乱局势
        "night_role": "saboteur",  # 心理战
        "description": "心理操控能力强，话术精妙，适合分化好人"
    },
}

# 角色类型到任务的映射（优先级更高）
ROLE_ASSIGNMENTS = {
    RoleType.WHITE_WOLF_KING: {
        "name": "白狼王",
        "day_task": "bluff",  # 自爆带队
        "night_role": "saboteur",  # 可自爆带人
        "description": "死亡可带走一人，关键时刻自爆带队"
    },
    RoleType.WOLF_KING: {
        "name": "狼王",
        "day_task": "bluff",  # 悍跳
        "night_role": "leader",  # 死亡可开枪，带节奏
        "description": "死亡可开枪，适合悍跳并主导投票"
    },
    RoleType.WOLF_BEAUTY: {
        "name": "狼美人",
        "day_task": "hook",  # 倒钩魅惑
        "night_role": "supporter",  # 魅惑成功后带走神职
        "description": "魅惑价值高，魅惑成功后死亡带走目标"
    },
    RoleType.EVIL_KNIGHT: {
        "name": "恶灵骑士",
        "day_task": "frame",  # 不能自爆，搅局
        "night_role": "saboteur",  # 反伤
        "description": "不能自爆，攻击狼人自己会死"
    },
    RoleType.WEREWOLF: {
        "name": "普通狼人",
        "day_task": "silent",  # 默认潜水
        "night_role": "supporter",  # 配合
        "description": "灵活配合，根据局势选择任务"
    },
}

# 默认分工（当没有指定风格或角色时）
DEFAULT_ASSIGNMENT = {
    "day_task": "silent",
    "night_role": "supporter",
    "description": "默认低调配合"
}


def assign_wolf_strategy(
    player_id: int,
    role_type: Optional[RoleType],
    speech_style: Optional[str],
    current_day: int,
    existing_assignments: dict[int, str]
) -> dict:
    """
    为狼人分配战术策略

    Args:
        player_id: 狼人ID
        role_type: 角色类型
        speech_style: 发言风格（来自emotion_skills）
        current_day: 当前天数
        existing_assignments: 已分配的白天任务 {player_id: task}

    Returns:
        分配结果，包含 day_task, night_role, description
    """
    # 1. 首先检查角色类型映射（特殊角色优先级最高）
    if role_type and role_type in ROLE_ASSIGNMENTS:
        assignment = ROLE_ASSIGNMENTS[role_type].copy()
        # 普通狼人(WEREWOLF)不直接返回，继续检查风格
        if role_type != RoleType.WEREWOLF:
            # 检查是否与已有分配冲突（同一任务不能多人）
            if assignment["day_task"] in existing_assignments.values():
                # 角色专属任务被占用，降级为silent
                assignment["day_task"] = "silent"
            return assignment

    # 2. 检查发言风格映射
    if speech_style and speech_style in SPEECH_STYLE_ASSIGNMENTS:
        assignment = SPEECH_STYLE_ASSIGNMENTS[speech_style].copy()
        # 检查是否与已有分配冲突
        if assignment["day_task"] in existing_assignments.values():
            # 尝试分配其他可用任务
            available_tasks = ["bluff", "hook", "rush", "frame", "silent"]
            for task in available_tasks:
                if task not in existing_assignments.values():
                    assignment["day_task"] = task
                    break
            else:
                assignment["day_task"] = "silent"
        return assignment

    # 3. 基于天数分配（无风格/角色时）
    # 第一天通常需要悍跳预言家
    if current_day == 1:
        if "bluff" not in existing_assignments.values():
            return {
                "day_task": "bluff",
                "night_role": "leader",
                "description": "第一天悍跳预言家"
            }

    # 后续天数根据狼人数量分配
    return DEFAULT_ASSIGNMENT.copy()


def get_day_task_prompt(task: str, context: dict) -> str:
    """
    根据白天任务生成prompt指导

    Args:
        task: 任务类型 (bluff/hook/rush/frame/silent)
        context: 游戏上下文信息

    Returns:
        prompt指导文本
    """
    task_prompts = {
        "bluff": """【你的任务：悍跳神职】
你是狼人团队的核心，需要悍跳预言家或其他神职。
策略要点：
1. 发言要坚定果断，不要犹豫
2. 报出有逻辑的查验信息（可编造）
3. 要质疑或攻击真预言家
4. 必要时可以攻击队友来增加可信度（反向做身份）
5. 准备好应对质疑的说辞

你的任务是吸引好人的注意力，为队友创造机会。""",

        "hook": """【你的任务：倒钩】
你是一个倒钩狼，需要假装站边好人阵营，暗中帮助狼队。
策略要点：
1. 发言要像好人，不要过于激进
2. 可以适当站边真预言家，但要留下后路
3. 在关键时刻投狼人票（做身份）
4. 可以踩狼队友来增加可信度
5. 保持低调，不要抢焦点

你的任务是获取好人信任，在关键时刻发挥作用。""",

        "rush": """【你的任务：冲票带队】
你是狼队的冲锋手，需要在关键时刻带动投票。
策略要点：
1. 发言要有气势，果断指出"狼人"
2. 要能说服好人跟票
3. 在投票环节积极号票
4. 必要时可以保狼队友或踩好人
5. 观察局势，选择最佳时机冲锋

你的任务是主导投票方向，快速减少好人数。""",

        "frame": """【你的任务：互踩做身份】
你需要通过互踩来扰乱好人判断，为狼队争取空间。
策略要点：
1. 可以与队友"对立"发言
2. 扮演两个对立面的玩家
3. 制造好人之间的矛盾
4. 发言要有逻辑支撑
5. 保持自然的"误会"而非明显演戏

你的任务是搅乱局势，让好人无法统一判断。""",

        "silent": """【你的任务：潜水】
你是一个低调的狼人，需要减少存在感。
策略要点：
1. 发言简洁，不要抢焦点
2. 不要主动发起攻击
3. 适当附和多数派的意见
4. 投票跟随大流
5. 关键时刻（如狼队需要）再出手

你的任务是保持低调，在关键时刻发挥作用。""",
    }

    return task_prompts.get(task, task_prompts["silent"])


def get_night_role_prompt(role: str, context: dict) -> str:
    """
    根据夜间分工生成prompt指导

    Args:
        role: 夜间角色 (leader/bluffer/rusher/supporter/saboteur)
        context: 游戏上下文

    Returns:
        prompt指导文本
    """
    role_prompts = {
        "leader": """【夜间身份：主导者】
你是狼队的决策者，需要在夜间商讨中主导方向。
职责：
1. 分析当前局势，确定刀人目标
2. 协调队友分工
3. 分析场上关键人物
4. 为白天的发言定调

发言建议：直接、果断、有主见""",

        "bluffer": """【夜间身份：悍跳者】
你是团队的悍跳担当，需要在白天与神职对跳。
职责：
1. 确定悍跳的目标神职
2. 准备悍跳的说辞和查验信息
3. 与队友配合制造冲突
4. 分析谁是真神职

发言建议：自信、坚定、有逻辑""",

        "rusher": """【夜间身份：冲锋手】
你是团队的冲锋担当，需要在关键时刻带动节奏。
职责：
1. 确定需要冲票的目标
2. 准备号票的话术
3. 分析谁可以带动投票
4. 协调队友的站边

发言建议：有力、有感染力、果断""",

        "supporter": """【夜间身份：配合者】
你是团队的配合者，需要暗中帮助狼队。
职责：
1. 配合悍跳者的发言
2. 观察好人阵营的动向
3. 在关键时刻提供支援
4. 保护核心狼人

发言建议：低调、配合、适时出手""",

        "saboteur": """【夜间身份：搅局者】
你是团队的搅局者，需要扰乱好人的判断。
职责：
1. 制造好人之间的矛盾
2. 观察并利用好人的弱点
3. 必要时牺牲自己（自爆）
4. 分析谁是好人的弱点

发言建议：灵活、多变、找机会""",
    }

    return role_prompts.get(role, role_prompts["supporter"])


def assign_random_strategies(wolf_ids: list[int], role_types: list[Optional[RoleType]]) -> Dict[int, dict]:
    """
    为多个狼人随机分配不重复的策略

    用于人类玩家是狼人时，为AI队友分配不同策略

    Args:
        wolf_ids: 狼人ID列表
        role_types: 对应角色类型列表

    Returns:
        {player_id: {"day_task": "...", "night_role": "...", "speech_style": "..."}}
    """
    n = len(wolf_ids)
    if n == 0:
        return {}

    # 分配不重复的任务
    if n >= 5:
        # 狼人多于5人，使用所有任务，剩余用silent
        shuffled_tasks = ALL_TASKS.copy()
        random.shuffle(shuffled_tasks)
    else:
        # 狼人少于5人，随机选择n个不重复任务
        shuffled_tasks = random.sample(ALL_TASKS, n)

    # 分配夜间角色（可以有重复）
    shuffled_night_roles = ALL_NIGHT_ROLES.copy()
    random.shuffle(shuffled_night_roles)

    # 分配发言风格
    style_keys = list(SPEECH_STYLE_ASSIGNMENTS.keys())
    shuffled_styles = style_keys.copy()
    random.shuffle(shuffled_styles)

    assignments = {}
    for i, wolf_id in enumerate(wolf_ids):
        day_task = shuffled_tasks[i] if i < len(shuffled_tasks) else "silent"
        night_role = shuffled_night_roles[i % len(shuffled_night_roles)]
        speech_style = shuffled_styles[i % len(shuffled_styles)]

        # 角色类型映射
        role_type = role_types[i] if i < len(role_types) else None
        if role_type and role_type in ROLE_ASSIGNMENTS and role_type != RoleType.WEREWOLF:
            # 特殊角色保持固定分工
            role_assignment = ROLE_ASSIGNMENTS[role_type]
            day_task = role_assignment["day_task"]
            night_role = role_assignment["night_role"]

        assignments[wolf_id] = {
            "day_task": day_task,
            "night_role": night_role,
            "speech_style": speech_style,
        }

    return assignments


def get_strategy_description(task: str, role: str) -> str:
    """获取策略描述"""
    task_names = {
        "bluff": "悍跳神职",
        "hook": "倒钩伪装",
        "rush": "冲票带队",
        "frame": "互踩做身份",
        "silent": "潜水低调",
    }
    role_names = {
        "leader": "主导者",
        "bluffer": "悍跳者",
        "rusher": "冲锋手",
        "supporter": "配合者",
        "saboteur": "搅局者",
    }
    return f"{task_names.get(task, task)}({role_names.get(role, role)})"
