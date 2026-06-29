"""Core models for the deterministic Werewolf rules engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Optional


class Camp(str, Enum):
    GOOD = "good"
    WOLF = "wolf"
    NEUTRAL = "neutral"
    THIRD_PARTY = "third_party"


class RoleType(str, Enum):
    VILLAGER = "villager"
    PROPHET = "prophet"
    WITCH = "witch"
    HUNTER = "hunter"
    IDIOT = "idiot"
    GUARDIAN = "guardian"
    KNIGHT = "knight"
    WEREWOLF = "werewolf"
    WOLF_KING = "wolf_king"
    WHITE_WOLF_KING = "white_wolf_king"
    WOLF_BEAUTY = "wolf_beauty"
    EVIL_KNIGHT = "evil_knight"
    CUPID = "cupid"
    WILD_CHILD = "wild_child"
    FLUTIST = "flutist"
    BOMBER = "bomber"


class Phase(str, Enum):
    SETUP = "setup"
    CUPID_LINK = "cupid_link"
    WILD_CHILD_IDOL = "wild_child_idol"
    WOLF_CHAT = "wolf_chat"
    WOLF_BEAUTY = "wolf_beauty"
    SEER_CHECK = "seer_check"
    WITCH_HEAL = "witch_heal"
    WITCH_POISON = "witch_poison"
    GUARDIAN_PROTECT = "guardian_protect"
    FLUTIST_CHARM = "flutist_charm"
    HUNTER_CHOICE = "hunter_choice"
    NIGHT_SETTLE = "night_settle"
    DEATH_SHOT = "death_shot"
    SHERIFF_ELECTION = "sheriff_election"
    SHERIFF_SPEECH = "sheriff_speech"
    SHERIFF_VOTE = "sheriff_vote"
    DAY_SPEECH = "day_speech"
    DAY_VOTE = "day_vote"
    LAST_WORDS = "last_words"
    BADGE_TRANSFER = "badge_transfer"
    GAME_OVER = "game_over"


class DeathCause(str, Enum):
    WOLF_KILL = "wolf_kill"
    WITCH_POISON = "witch_poison"
    VOTE = "vote"
    HUNTER_SHOT = "hunter_shot"
    BOMB = "bomb"
    LOVERS = "lovers"
    WOLF_BEAUTY = "wolf_beauty"
    SELF_DESTRUCT = "self_destruct"
    EVIL_KNIGHT_RETALIATE = "evil_knight_retaliate"


@dataclass(frozen=True, slots=True)
class RoleMeta:
    role_type: RoleType
    display_name: str
    base_camp: Camp
    is_god: bool = False
    is_villager: bool = False
    is_wolf: bool = False
    can_self_destruct: bool = False
    night_immune: bool = False
    can_shoot_on_death: bool = False


ROLE_META: dict[RoleType, RoleMeta] = {
    RoleType.VILLAGER: RoleMeta(RoleType.VILLAGER, "平民", Camp.GOOD, is_villager=True),
    RoleType.PROPHET: RoleMeta(RoleType.PROPHET, "预言家", Camp.GOOD, is_god=True),
    RoleType.WITCH: RoleMeta(RoleType.WITCH, "女巫", Camp.GOOD, is_god=True),
    RoleType.HUNTER: RoleMeta(RoleType.HUNTER, "猎人", Camp.GOOD, is_god=True, can_shoot_on_death=True),
    RoleType.IDIOT: RoleMeta(RoleType.IDIOT, "白痴", Camp.GOOD, is_god=True),
    RoleType.GUARDIAN: RoleMeta(RoleType.GUARDIAN, "守卫", Camp.GOOD, is_god=True),
    RoleType.KNIGHT: RoleMeta(RoleType.KNIGHT, "骑士", Camp.GOOD, is_god=True),
    RoleType.WEREWOLF: RoleMeta(RoleType.WEREWOLF, "狼人", Camp.WOLF, is_wolf=True, can_self_destruct=True),
    RoleType.WOLF_KING: RoleMeta(RoleType.WOLF_KING, "狼王", Camp.WOLF, is_wolf=True, can_self_destruct=True, can_shoot_on_death=True),
    RoleType.WHITE_WOLF_KING: RoleMeta(RoleType.WHITE_WOLF_KING, "白狼王", Camp.WOLF, is_wolf=True, can_self_destruct=True),
    RoleType.WOLF_BEAUTY: RoleMeta(RoleType.WOLF_BEAUTY, "狼美人", Camp.WOLF, is_wolf=True, can_self_destruct=True),
    RoleType.EVIL_KNIGHT: RoleMeta(RoleType.EVIL_KNIGHT, "恶灵骑士", Camp.WOLF, is_wolf=True, night_immune=True),
    RoleType.CUPID: RoleMeta(RoleType.CUPID, "丘比特", Camp.NEUTRAL),
    RoleType.WILD_CHILD: RoleMeta(RoleType.WILD_CHILD, "野孩子", Camp.NEUTRAL),
    RoleType.FLUTIST: RoleMeta(RoleType.FLUTIST, "吹笛人", Camp.NEUTRAL),
    RoleType.BOMBER: RoleMeta(RoleType.BOMBER, "炸弹人", Camp.NEUTRAL),
}


WOLF_ROLES = {role for role, meta in ROLE_META.items() if meta.is_wolf}
GOD_ROLES = {role for role, meta in ROLE_META.items() if meta.is_god}


@dataclass(slots=True)
class Player:
    id: int
    name: str
    role: RoleType
    alive: bool = True
    can_vote: bool = True
    is_sheriff: bool = False
    idiot_revealed: bool = False
    last_words: str = ""

    @property
    def meta(self) -> RoleMeta:
        return ROLE_META[self.role]


@dataclass(slots=True)
class GameAction:
    actor_id: Optional[int]
    action_type: str
    target_id: Optional[int] = None
    target_ids: list[int] = field(default_factory=list)
    content: str = ""
    votes: dict[int, int] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    idempotency_key: Optional[str] = None
    client_seq: Optional[int] = None


@dataclass(slots=True)
class GameEvent:
    day: int
    phase: str
    message: str
    public: bool = True


@dataclass(slots=True)
class SpeechRecord:
    day: int
    player_id: int
    content: str
    speech_type: Literal["sheriff", "day", "last_words"] = "day"


@dataclass(slots=True)
class VoteRecord:
    day: int
    voter_id: int
    target_id: int
    weight: float
    vote_type: Literal["sheriff", "exile"] = "exile"


@dataclass(slots=True)
class WolfChatRecord:
    day: int
    player_id: int
    content: str
    proposed_target_id: Optional[int] = None


@dataclass(slots=True)
class NightState:
    wolf_target_id: Optional[int] = None
    wolf_actor_ids: list[int] = field(default_factory=list)
    wolf_cursor: int = 0
    wolf_beauty_target_id: Optional[int] = None
    seer_target_id: Optional[int] = None
    seer_result: Optional[str] = None
    witch_saved: bool = False
    witch_poison_target_id: Optional[int] = None
    guardian_target_id: Optional[int] = None
    flutist_target_ids: list[int] = field(default_factory=list)
    hunter_shot_target_id: Optional[int] = None
    deaths: list[int] = field(default_factory=list)
    wolf_cached_actions: dict[tuple[int, str, int], GameAction] = field(default_factory=dict)
    death_shot_target_ids: dict[int, int] = field(default_factory=dict)


@dataclass(slots=True)
class NightSummary:
    day: int
    wolf_target_id: Optional[int] = None
    wolf_beauty_target_id: Optional[int] = None
    seer_target_id: Optional[int] = None
    seer_result: Optional[str] = None
    witch_saved: bool = False
    witch_poison_target_id: Optional[int] = None
    guardian_target_id: Optional[int] = None
    flutist_target_ids: list[int] = field(default_factory=list)
    deaths: list[int] = field(default_factory=list)


@dataclass(slots=True)
class PlayerView:
    id: int
    name: str
    alive: bool
    can_vote: bool
    is_sheriff: bool
    role: Optional[str] = None
    camp: Optional[str] = None


@dataclass(slots=True)
class PublicActionStatus:
    phase: Phase
    day: int
    required_actor_ids: list[int] = field(default_factory=list)
    submitted_actor_ids: list[int] = field(default_factory=list)
    pending_actor_ids: list[int] = field(default_factory=list)
    choices: dict[int, Any] = field(default_factory=dict)
    ready: bool = False


@dataclass(slots=True)
class GameSnapshot:
    game_id: str
    state_seq: int
    phase: Phase
    day: int
    winner: Optional[str]
    winner_reason: str
    pending_actor_id: Optional[int]
    pending_action: Optional[str]
    available_actions: list[str]
    target_candidates: list[int]
    players: list[PlayerView]
    events: list[GameEvent]
    wolf_chat_records: list[WolfChatRecord]
    speeches: list[SpeechRecord]
    votes: list[VoteRecord]
    night_summaries: list[NightSummary]
    public_action_status: Optional[PublicActionStatus] = None
    private_message: str = ""


@dataclass(slots=True)
class StepResult:
    accepted: bool
    error: Optional[str]
    server_seq: int
    effects: list[str]
    snapshot: GameSnapshot


@dataclass(slots=True)
class GameResources:
    witch_antidote_available: bool = True
    witch_poison_available: bool = True
    guardian_last_target_id: Optional[int] = None
    flutist_charmed_ids: set[int] = field(default_factory=set)
    flutist_muted_vote_ids: set[int] = field(default_factory=set)
    knight_used_ids: set[int] = field(default_factory=set)
    seer_results: dict[int, str] = field(default_factory=dict)
    death_shot_used_ids: set[int] = field(default_factory=set)


@dataclass(slots=True)
class GameRelations:
    cupid_id: Optional[int] = None
    lovers: dict[int, int] = field(default_factory=dict)
    love_chain_type: Optional[str] = None
    wild_child_id: Optional[int] = None
    wild_child_idol_id: Optional[int] = None

