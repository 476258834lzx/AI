"""游戏状态定义"""
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING
from .roles import Camp, RoleType

if TYPE_CHECKING:
    from .roles import WOLF_ROLE_TYPES, GOD_ROLE_TYPES, GOOD_ROLE_TYPES


class PlayerStatus(Enum):
    """玩家状态"""
    ALIVE = "alive"           # 存活
    DEAD_NIGHT = "dead_night" # 夜间死亡
    DEAD_DAY = "dead_day"     # 白天死亡
    DEAD_REVIVE = "dead_revote" # 被女巫救活


class GamePhase(Enum):
    """游戏阶段"""
    NOT_START = "not_start"
    DAY = "day"
    NIGHT = "night"
    END = "end"


class GraphPhase(Enum):
    """图流程控制阶段（用于LangGraph状态机）"""
    # 初始化与裁判
    INIT = "init"
    JUDGE = "judge"
    GAME_END = "game_end"

    # 昼夜切换
    DAY_START = "day_start"
    NIGHT = "night"
    NIGHT_END = "night_end"

    # 白天流程
    SHERIFF_CHECK = "sheriff_check"
    SHERIFF_ELECTION = "sheriff_election"
    SHERIFF_END = "sheriff_end"
    ANNOUNCE_DEATHS_END = "announce_deaths_end"
    SPEECH_END = "speech_end"
    VOTE_END = "vote_end"

    # 狼人白天自爆
    EXPLODE_END = "explode_end"
    EXPLODE_TO_NIGHT = "explode_to_night"

    # 第一晚特殊
    CUPID_END = "cupid_end"
    WILD_CHILD_END = "wild_child_end"

    # 夜间阶段
    WOLF_KILL_END = "wolf_kill_end"
    WOLF_BEAUTY_END = "wolf_beauty_end"
    SEER_CHECK_END = "seer_check_end"
    FOX_CHECK_END = "fox_check_end"
    WITCH_HEAL_END = "witch_heal_end"
    WITCH_POISON_END = "witch_poison_end"
    GUARDIAN_PROTECT_END = "guardian_protect_end"
    FLUTIST_CHARM_END = "flutist_charm_end"
    HUNTER_CHOICE_END = "hunter_choice_end"
    BEAR_ROAR_END = "bear_roar_end"


class RoundPhase(Enum):
    """回合阶段"""
    # 白天阶段
    DAY_START = "day_start"
    SHERIFF_ELECTION = "sheriff_election"  # 警长竞选（仅第一天）
    DAY_SPEECH = "day_speech"              # 日常发言
    DAY_VOTE = "day_vote"                   # 放逐投票
    LAST_WORDS = "last_words"               # 遗言

    # 夜晚阶段
    NIGHT_START = "night_start"
    WOLF_KILL = "wolf_kill"                # 狼人刀人
    SEER_CHECK = "seer_check"              # 预言家查验
    WITCH_HEAL = "witch_heal"              # 女巫救人
    WITCH_POISON = "witch_poison"           # 女巫毒人
    GUARDIAN_PROTECT = "guardian_protect"  # 守卫守护
    HUNTER_CHOICE = "hunter_choice"        # 猎人选择
    NIGHT_END = "night_end"                # 夜晚结算


class NightPhase(Enum):
    """夜间动作阶段（固定顺序）"""
    WOLF_DISCUSS = "wolf_discuss"      # 狼人商讨（先讨论再刀人）
    WOLF_KILL = "wolf_kill"           # 狼人刀人
    SEER_CHECK = "seer_check"
    WITCH_HEAL = "witch_heal"
    WITCH_POISON = "witch_poison"
    GUARDIAN_PROTECT = "guardian_protect"
    HUNTER_CHOICE = "hunter_choice"


@dataclass
class Role:
    """角色信息"""
    name: str
    description: str
    camp: Camp = Camp.GOOD  # 默认好人阵营
    role_type: Optional[RoleType] = None  # 角色类型枚举关联
    can_vote: bool = True
    can_be_sheriff: bool = True
    can_shoot_on_death: bool = False  # 死亡时能否开枪（猎人）
    shoot_target_required: bool = False  # 是否需要选择开枪目标

    def is_wolf(self) -> bool:
        """检查是否为狼人角色"""
        if self.role_type:
            from .roles import WOLF_ROLE_TYPES
            return self.role_type in WOLF_ROLE_TYPES
        # 向后兼容：fallback 到名称判断
        return "狼" in self.name and self.name != "熊"

    def is_god(self) -> bool:
        """检查是否为神职"""
        if self.role_type:
            from .roles import GOD_ROLE_TYPES
            return self.role_type in GOD_ROLE_TYPES
        # 向后兼容
        god_names = ["预言家", "女巫", "猎人", "守卫", "骑士"]
        return self.name in god_names

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "can_vote": self.can_vote,
            "can_be_sheriff": self.can_be_sheriff,
        }


@dataclass
class Player:
    """玩家信息"""
    id: int
    name: str
    role: Optional[Role] = None
    status: PlayerStatus = PlayerStatus.ALIVE
    is_sheriff: bool = False
    is_cursed: bool = False        # 被吹笛人迷惑
    is_protected: bool = False    # 被守卫守护
    is_poisoned: bool = False     # 被女巫毒
    vote_count: int = 0           # 得票数
    last_words: str = ""           # 遗言

    def is_alive(self) -> bool:
        return self.status == PlayerStatus.ALIVE

    def can_vote(self) -> bool:
        return self.is_alive() and self.role and self.role.can_vote and not self.is_cursed

    def to_dict(self, hide_role: bool = False) -> dict:
        """转换为字典，hide_role=True时隐藏角色信息"""
        data = {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "is_sheriff": self.is_sheriff,
            "is_cursed": self.is_cursed,
            "vote_count": self.vote_count,
        }
        if not hide_role and self.role:
            data["role"] = self.role.name
        return data


@dataclass
class NightAction:
    """夜间动作记录"""
    phase: NightPhase
    actor_id: int  # 动作执行者ID
    target_id: Optional[int] = None  # 动作目标ID
    result: Optional[str] = None  # 动作结果
    success: bool = False


@dataclass
class DayAction:
    """白天动作记录"""
    phase: RoundPhase
    speaker_id: int
    content: str
    votes: dict = field(default_factory=dict)  # {player_id: target_id}


@dataclass
class Round:
    """回合信息"""
    day: int
    phase: RoundPhase
    actions: list = field(default_factory=list)  # NightAction or DayAction
    deaths: list = field(default_factory=list)  # [player_id, ...]
    # 重命名避免与 GameState.revives 冲突
    healed_players: list = field(default_factory=list)  # 被女巫救活的玩家ID列表
    # 发言摘要
    speech_summary: Optional[dict] = None  # 白天发言摘要


# ============ 拆分后的子状态类 ============

@dataclass
class NightState:
    """夜间状态 - 每个夜晚独立的上下文"""
    # 狼人相关
    wolf_kill_target: Optional[int] = None
    wolf_discuss_proposals: dict[int, int] = field(default_factory=dict)
    wolf_consensus_target: Optional[int] = None
    wolf_awaiting_confirm: list[int] = field(default_factory=list)

    # 神职技能结果
    seer_check_result: Optional[dict] = None
    fox_check_result: Optional[dict] = None
    fox_lost_skill: bool = False
    fox_last_check_has_wolf: bool = False

    # 女巫相关
    witch_heal_used: bool = False
    witch_poison_used: bool = False
    revives: list[int] = field(default_factory=list)

    # 守卫相关
    guardian_last_protect: Optional[int] = None

    # 猎人相关
    hunter_shoot_target: Optional[int] = None

    # 狼美人相关
    wolf_beauty_charm_target: Optional[int] = None

    # 恶灵骑士反伤
    evil_knight_checked_by: Optional[int] = None
    evil_knight_poisoned_by: Optional[int] = None

    # 吹笛人相关
    flutist_charmed_ids: list[int] = field(default_factory=list)

    # 熊相关
    bear_roared_today: bool = False

    def reset(self):
        """夜晚结束时重置临时状态"""
        self.wolf_kill_target = None
        self.wolf_consensus_target = None
        self.wolf_awaiting_confirm.clear()
        self.hunter_shoot_target = None
        self.wolf_beauty_charm_target = None
        self.evil_knight_checked_by = None
        self.bear_roared_today = False
        self.revives.clear()
        self.flutist_charmed_ids.clear()
        # 注意：witch_heal_used/poison_used 是永久状态，不重置
        # 注意：guardian_last_protect 是跨夜晚状态，需要保留


@dataclass
class DayState:
    """白天状态 - 每个白天独立的上下文"""
    # 警长竞选
    sheriff_id: Optional[int] = None
    sheriff_candidate_ids: list[int] = field(default_factory=list)
    sheriff_votes: dict[int, int] = field(default_factory=dict)

    # 投票放逐
    vote_records: list = field(default_factory=list)

    # 遗言
    last_words: str = ""

    # 发言顺序
    speech_order: list[int] = field(default_factory=list)
    speech_clockwise: Optional[bool] = None  # 发言方向：True=顺时针, False=逆时针, None=随机

    # 白天存活玩家
    alive_at_day_start: list[int] = field(default_factory=list)

    def reset(self):
        """白天结束时重置"""
        self.sheriff_candidate_ids.clear()
        self.sheriff_votes.clear()
        self.vote_records.clear()
        self.last_words = ""
        self.speech_order.clear()
        self.speech_clockwise = None
        self.alive_at_day_start.clear()


@dataclass
class PlayerState:
    """玩家持久状态"""
    # 基础信息
    id: int
    name: str
    role: Optional[Role] = None

    # 存活状态
    status: PlayerStatus = PlayerStatus.ALIVE
    death_cause: Optional[str] = None
    death_day: Optional[int] = None

    # 游戏内状态
    is_sheriff: bool = False
    is_cursed: bool = False
    is_protected: bool = False
    is_poisoned: bool = False
    vote_count: int = 0

    # 玩家私有知识
    known_info: list = field(default_factory=list)
    claimed_role: Optional[str] = None

    def is_alive(self) -> bool:
        return self.status == PlayerStatus.ALIVE

    def can_vote(self) -> bool:
        return self.is_alive() and self.role and self.role.can_vote and not self.is_cursed

    def to_dict(self, hide_role: bool = False) -> dict:
        data = {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "is_sheriff": self.is_sheriff,
            "is_cursed": self.is_cursed,
            "vote_count": self.vote_count,
        }
        if not hide_role and self.role:
            data["role"] = self.role.name
        return data

    @classmethod
    def from_player(cls, player: Player) -> "PlayerState":
        """从Player创建PlayerState"""
        return cls(
            id=player.id,
            name=player.name,
            role=player.role,
            status=player.status,
            is_sheriff=player.is_sheriff,
            is_cursed=player.is_cursed,
            is_protected=player.is_protected,
            is_poisoned=player.is_poisoned,
            vote_count=player.vote_count,
        )


# ============ 重构后的GameState ============

@dataclass
class GameState:
    """游戏状态聚合根"""
    # 核心数据
    players: dict[int, Player] = field(default_factory=dict)
    current_day: int = 0  # 初始化为0，第一晚递增后变成1（第一天）
    current_phase: RoundPhase = RoundPhase.DAY_START
    winner: Optional[str] = None
    round_history: list[Round] = field(default_factory=list)
    night_actions: list[NightAction] = field(default_factory=list)
    day_actions: list[DayAction] = field(default_factory=list)

    # 警长竞选标记（仅第一天进行）
    sheriff_election_done: bool = False
    # 夜晚计数（用于判断是第几晚）
    night_count: int = 0

    # 临时状态（委托给子状态类）
    night_state: NightState = field(default_factory=NightState)
    day_state: DayState = field(default_factory=DayState)

    # 全局关系（跨玩家）
    lovers: dict[int, int] = field(default_factory=dict)
    cupid_id: Optional[int] = None
    flutist_id: Optional[int] = None
    blood_moon_id: Optional[int] = None
    wild_child_id: Optional[int] = None
    wild_child_idol: Optional[int] = None
    love_chain_type: Optional[str] = None

    def __post_init__(self):
        """初始化临时状态"""
        if self.night_state is None:
            self.night_state = NightState()
        if self.day_state is None:
            self.day_state = DayState()

    def get_alive_players(self) -> list[Player]:
        return [p for p in self.players.values() if p.is_alive()]

    def get_players_by_camp(self, camp: str) -> list[Player]:
        """获取阵营玩家"""
        return [p for p in self.get_alive_players() if p.role and p.role.camp.value == camp]

    # ===== 状态切换方法 =====

    def advance_to_night(self):
        """进入夜晚 - 重置夜间临时状态"""
        # 保留跨夜晚状态（女巫技能使用标记、守卫上次守护目标）
        preserved_heal = self.night_state.witch_heal_used
        preserved_poison = self.night_state.witch_poison_used
        preserved_guardian = self.night_state.guardian_last_protect

        self.night_state = NightState()

        # 恢复跨夜晚状态
        self.night_state.witch_heal_used = preserved_heal
        self.night_state.witch_poison_used = preserved_poison
        self.night_state.guardian_last_protect = preserved_guardian

    def advance_to_day(self):
        """进入白天 - 重置白天临时状态"""
        # 保留跨天状态（警长、情侣关系等）
        preserved_sheriff = self.day_state.sheriff_id
        preserved_lovers = dict(self.lovers)
        preserved_sheriff_election_done = self.sheriff_election_done

        self.day_state = DayState()

        # 恢复跨天状态
        self.day_state.sheriff_id = preserved_sheriff
        self.lovers = preserved_lovers
        self.sheriff_election_done = preserved_sheriff_election_done

    # ===== 便捷代理属性 =====

    @property
    def sheriff_id(self) -> Optional[int]:
        return self.day_state.sheriff_id

    @sheriff_id.setter
    def sheriff_id(self, value: Optional[int]):
        self.day_state.sheriff_id = value

    @property
    def sheriff_candidate_ids(self) -> list[int]:
        return self.day_state.sheriff_candidate_ids

    @sheriff_candidate_ids.setter
    def sheriff_candidate_ids(self, value: list[int]):
        self.day_state.sheriff_candidate_ids = value

    @property
    def wolf_kill_target(self) -> Optional[int]:
        return self.night_state.wolf_kill_target

    @wolf_kill_target.setter
    def wolf_kill_target(self, value: Optional[int]):
        self.night_state.wolf_kill_target = value

    @property
    def seer_check_result(self) -> Optional[dict]:
        return self.night_state.seer_check_result

    @seer_check_result.setter
    def seer_check_result(self, value: Optional[dict]):
        self.night_state.seer_check_result = value

    @property
    def witch_heal_used(self) -> bool:
        return self.night_state.witch_heal_used

    @witch_heal_used.setter
    def witch_heal_used(self, value: bool):
        self.night_state.witch_heal_used = value

    @property
    def witch_poison_used(self) -> bool:
        return self.night_state.witch_poison_used

    @witch_poison_used.setter
    def witch_poison_used(self, value: bool):
        self.night_state.witch_poison_used = value

    @property
    def guardian_last_protect(self) -> Optional[int]:
        return self.night_state.guardian_last_protect

    @guardian_last_protect.setter
    def guardian_last_protect(self, value: Optional[int]):
        self.night_state.guardian_last_protect = value

    @property
    def revives(self) -> list[int]:
        return self.night_state.revives

    @revives.setter
    def revives(self, value: list[int]):
        self.night_state.revives = value

    @property
    def hunter_shoot_target(self) -> Optional[int]:
        return self.night_state.hunter_shoot_target

    @hunter_shoot_target.setter
    def hunter_shoot_target(self, value: Optional[int]):
        self.night_state.hunter_shoot_target = value

    @property
    def wolf_beauty_charm_target(self) -> Optional[int]:
        return self.night_state.wolf_beauty_charm_target

    @wolf_beauty_charm_target.setter
    def wolf_beauty_charm_target(self, value: Optional[int]):
        self.night_state.wolf_beauty_charm_target = value

    @property
    def evil_knight_checked_by(self) -> Optional[int]:
        return self.night_state.evil_knight_checked_by

    @evil_knight_checked_by.setter
    def evil_knight_checked_by(self, value: Optional[int]):
        self.night_state.evil_knight_checked_by = value

    @property
    def evil_knight_poisoned_by(self) -> Optional[int]:
        return self.night_state.evil_knight_poisoned_by

    @evil_knight_poisoned_by.setter
    def evil_knight_poisoned_by(self, value: Optional[int]):
        self.night_state.evil_knight_poisoned_by = value

    @property
    def fox_lost_skill(self) -> bool:
        return self.night_state.fox_lost_skill

    @fox_lost_skill.setter
    def fox_lost_skill(self, value: bool):
        self.night_state.fox_lost_skill = value

    @property
    def fox_last_check_has_wolf(self) -> bool:
        return self.night_state.fox_last_check_has_wolf

    @fox_last_check_has_wolf.setter
    def fox_last_check_has_wolf(self, value: bool):
        self.night_state.fox_last_check_has_wolf = value

    @property
    def bear_roared_today(self) -> bool:
        return self.night_state.bear_roared_today

    @bear_roared_today.setter
    def bear_roared_today(self, value: bool):
        self.night_state.bear_roared_today = value

    @property
    def flutist_charmed_ids(self) -> list[int]:
        return self.night_state.flutist_charmed_ids

    @flutist_charmed_ids.setter
    def flutist_charmed_ids(self, value: list[int]):
        self.night_state.flutist_charmed_ids = value

    @property
    def wolf_discuss_proposals(self) -> dict[int, int]:
        return self.night_state.wolf_discuss_proposals

    @wolf_discuss_proposals.setter
    def wolf_discuss_proposals(self, value: dict[int, int]):
        self.night_state.wolf_discuss_proposals = value

    @property
    def wolf_consensus_target(self) -> Optional[int]:
        return self.night_state.wolf_consensus_target

    @wolf_consensus_target.setter
    def wolf_consensus_target(self, value: Optional[int]):
        self.night_state.wolf_consensus_target = value

    @property
    def wolf_awaiting_confirm(self) -> list[int]:
        return self.night_state.wolf_awaiting_confirm

    @wolf_awaiting_confirm.setter
    def wolf_awaiting_confirm(self, value: list[int]):
        self.night_state.wolf_awaiting_confirm = value

    # ===== 情侣相关方法 =====

    def set_lovers(self, id1: int, id2: int):
        """设置情侣关系"""
        self.lovers[id1] = id2
        self.lovers[id2] = id1

    def get_lover(self, player_id: int) -> Optional[int]:
        """获取情侣ID"""
        return self.lovers.get(player_id)

    def is_lover(self, id1: int, id2: int) -> bool:
        """判断两人是否是情侣"""
        return self.lovers.get(id1) == id2

    def get_love_type(self, player_id: int) -> Optional[str]:
        """获取情侣类型（人人链/狼狼链/人狼链）"""
        if player_id not in self.lovers:
            return None
        lover_id = self.lovers[player_id]
        p1 = self.players.get(player_id)
        p2 = self.players.get(lover_id)
        if not p1 or not p2 or not p1.role or not p2.role:
            return None
        p1_is_wolf = self._is_wolf_role(p1.role.name)
        p2_is_wolf = self._is_wolf_role(p2.role.name)
        if p1_is_wolf and p2_is_wolf:
            return "狼狼链"
        elif not p1_is_wolf and not p2_is_wolf:
            return "人人链"
        else:
            return "人狼链"

    # ===== 中立角色方法 =====

    def set_cupid_id(self, cupid_id: int):
        self.cupid_id = cupid_id

    def set_flutist_id(self, flutist_id: int):
        self.flutist_id = flutist_id

    def set_blood_moon_id(self, blood_moon_id: int):
        self.blood_moon_id = blood_moon_id

    def set_wild_child_id(self, wild_child_id: int):
        self.wild_child_id = wild_child_id

    def set_wild_child_idol(self, idol_id: int):
        self.wild_child_idol = idol_id

    def is_wild_child_converted(self) -> bool:
        """野孩子是否已转换阵营"""
        if self.wild_child_idol is None or self.wild_child_id is None:
            return False
        idol = self.players.get(self.wild_child_idol)
        return idol is not None and not idol.is_alive()

    def is_cursed(self, player_id: int) -> bool:
        """检查玩家是否被吹笛人迷惑"""
        return player_id in self.flutist_charmed_ids

    def get_wolves(self) -> list[Player]:
        return self.get_players_by_camp("wolf")

    def get_goods(self) -> list[Player]:
        return self.get_players_by_camp("good")

    def is_couple_wolf_human(self) -> bool:
        """检查是否有人狼链情侣"""
        return self.love_chain_type == "人狼链"

    def _is_wolf_role(self, role_name: str) -> bool:
        """检查是否为狼人角色"""
        if not role_name:
            return False
        wolf_roles = ["狼人", "狼王", "白狼王", "狼美人", "恶灵骑士"]
        return role_name in wolf_roles

    def is_love_chain_alone(self) -> bool:
        """检查情侣（人狼链）是否存活到最后"""
        if not self.is_couple_wolf_human():
            return False

        if not self.lovers:
            return False

        cupid_or_lover_ids = []
        for pid in self.lovers:
            p = self.players.get(pid)
            if p and p.role and p.role.name == "丘比特" and p.is_alive():
                cupid_or_lover_ids.append(pid)
                lover_id = self.get_lover(pid)
                if lover_id is not None:
                    cupid_or_lover_ids.append(lover_id)
                break

        if not cupid_or_lover_ids:
            for pid in self.lovers:
                p = self.players.get(pid)
                lover_id = self.get_lover(pid)
                if p and lover_id is not None:
                    lover = self.players.get(lover_id)
                    if p.is_alive() and lover and lover.is_alive() and p.role and lover.role:
                        p_is_wolf = self._is_wolf_role(p.role.name)
                        l_is_wolf = self._is_wolf_role(lover.role.name)
                        if p_is_wolf != l_is_wolf:
                            cupid_or_lover_ids = [pid, lover_id]
                            break

        if len(cupid_or_lover_ids) < 2:
            return False

        alive = self.get_alive_players()
        other_alive = [p for p in alive if p.id not in cupid_or_lover_ids]
        return len(other_alive) == 0

    def to_god_view(self) -> dict:
        """上帝视角的完整信息"""
        return {
            "current_day": self.current_day,
            "current_phase": self.current_phase.value,
            "players": {pid: p.to_dict(hide_role=False) for pid, p in self.players.items()},
            "sheriff_id": self.sheriff_id,
            "round_history": [
                {
                    "day": r.day,
                    "phase": r.phase.value,
                    "actions": [
                        {"actor": a.actor_id, "target": a.target_id, "result": a.result, "success": a.success}
                        for a in r.actions
                    ],
                    "deaths": r.deaths,
                }
                for r in self.round_history
            ],
        }

    def to_player_view(self, player_id: int) -> dict:
        """玩家视角的信息（隐藏他人角色）"""
        players_info = {}
        for pid, p in self.players.items():
            if pid == player_id:
                players_info[pid] = p.to_dict(hide_role=False)
            else:
                players_info[pid] = p.to_dict(hide_role=True)

        return {
            "current_day": self.current_day,
            "current_phase": self.current_phase.value,
            "players": players_info,
            "sheriff_id": self.sheriff_id,
            "my_id": player_id,
            "round_history": [
                {
                    "day": r.day,
                    "phase": r.phase.value,
                    "actions": r.actions,
                    "deaths": r.deaths,
                }
                for r in self.round_history[-3:]
            ],
        }
