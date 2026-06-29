"""Single-step deterministic Werewolf game engine."""
from __future__ import annotations

import random
import uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Optional

from .config import BoardConfig, RoleConfig, load_role_config
from .models import (
    Camp,
    DeathCause,
    GameAction,
    GameEvent,
    GameRelations,
    GameResources,
    GameSnapshot,
    StepResult,
    NightState,
    NightSummary,
    Phase,
    Player,
    PlayerView,
    PublicActionStatus,
    RoleType,
    SpeechRecord,
    VoteRecord,
    WolfChatRecord,
)
from .resolvers import AbilityResolver, CampResolver, WinConditionResolver


PUBLIC_ACTION_PHASES = {Phase.SHERIFF_ELECTION, Phase.SHERIFF_VOTE, Phase.DAY_VOTE}


@dataclass
class WerewolfGame:
    """A rule-first game state machine.

    The engine advances one public/actionable phase at a time.  Agents and UI
    layers submit a ``GameAction`` and receive a fresh ``GameSnapshot``.
    """

    player_count: int
    players: dict[int, Player]
    game_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    day: int = 1
    phase: Phase = Phase.SETUP
    winner: Optional[str] = None
    winner_reason: str = ""
    events: list[GameEvent] = field(default_factory=list)
    speeches: list[SpeechRecord] = field(default_factory=list)
    votes: list[VoteRecord] = field(default_factory=list)
    wolf_chat_records: list[WolfChatRecord] = field(default_factory=list)
    night_summaries: list[NightSummary] = field(default_factory=list)
    resources: GameResources = field(default_factory=GameResources)
    relations: GameRelations = field(default_factory=GameRelations)
    night: NightState = field(default_factory=NightState)
    speech_order: list[int] = field(default_factory=list)
    speech_cursor: int = 0
    sheriff_candidate_ids: list[int] = field(default_factory=list)
    sheriff_on_stage_ids: list[int] = field(default_factory=list)
    sheriff_withdrawn_ids: set[int] = field(default_factory=set)
    sheriff_id: Optional[int] = None
    sheriff_done: bool = False
    public_action_phase: Optional[Phase] = None
    public_action_day: int = 0
    public_action_required_ids: list[int] = field(default_factory=list)
    public_action_choices: dict[int, object] = field(default_factory=dict)
    cupid_done: bool = False
    wild_child_done: bool = False
    current_subject_id: Optional[int] = None
    death_shot_queue: list[int] = field(default_factory=list)
    death_shot_resume: str = "night"
    death_shot_resume_subject_id: Optional[int] = None
    badge_transfer_resume: str = "night"
    death_causes: dict[int, DeathCause] = field(default_factory=dict)
    bomber_win_pending: bool = False
    rng_seed: Optional[int] = None
    state_seq: int = 0
    _step_cache: dict[str, StepResult] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.camps = CampResolver(self)
        self.abilities = AbilityResolver(self)
        self.win_conditions = WinConditionResolver(self)

    @property
    def _agent_cached_actions(self) -> dict[tuple[int, str, int], GameAction]:
        return self.night.wolf_cached_actions

    @_agent_cached_actions.setter
    def _agent_cached_actions(self, value: dict[tuple[int, str, int], GameAction]) -> None:
        self.night.wolf_cached_actions = value

    @classmethod
    def create(
        cls,
        player_count: int,
        player_names: Optional[list[str]] = None,
        seed: Optional[int] = None,
        roles_override: Optional[list[RoleType]] = None,
        role_config: Optional[RoleConfig] = None,
    ) -> "WerewolfGame":
        rng = random.Random(seed)
        names = player_names or [f"玩家{i + 1}" for i in range(player_count)]
        if len(names) < player_count:
            raise ValueError("player_names length must be >= player_count")

        if roles_override is not None:
            roles = list(roles_override)
        else:
            config = role_config or load_role_config()
            board = cls._select_board(player_count, config, rng)
            roles = board.all_roles()
        if len(roles) != player_count:
            raise ValueError(f"角色数量({len(roles)})与玩家数量({player_count})不匹配")
        rng.shuffle(roles)

        players = {
            idx: Player(id=idx, name=names[idx], role=roles[idx])
            for idx in range(player_count)
        }
        game = cls(player_count=player_count, players=players, rng_seed=seed)
        game._index_special_roles()
        game.events.append(GameEvent(game.day, "setup", "游戏创建完成，角色已分配。"))
        game._enter_night(first=True)
        return game

    @staticmethod
    def _select_board(player_count: int, config: RoleConfig, rng: random.Random) -> BoardConfig:
        if player_count not in config.configs:
            raise ValueError("当前项目支持 5-15 人局。")
        source = config.configs[player_count]
        wolves = list(source.wolves)
        goods = list(source.goods)
        neutrals = list(source.neutrals)

        special_count = config.special_wolf_replace.get(player_count, 0)
        if special_count > 0 and config.special_wolf_pool:
            normal_indices = [i for i, role in enumerate(wolves) if role == RoleType.WEREWOLF]
            rng.shuffle(normal_indices)
            selected_specials = list(config.special_wolf_pool)
            rng.shuffle(selected_specials)
            for idx, special in zip(normal_indices[:special_count], selected_specials):
                wolves[idx] = special

        if neutrals and config.neutral_role_pool:
            pool = list(config.neutral_role_pool)
            rng.shuffle(pool)
            neutrals = pool[: len(neutrals)]

        return BoardConfig(wolves=wolves, goods=goods, neutrals=neutrals)

    def _index_special_roles(self) -> None:
        for player in self.players.values():
            if player.role == RoleType.CUPID:
                self.relations.cupid_id = player.id
            elif player.role == RoleType.WILD_CHILD:
                self.relations.wild_child_id = player.id

    def alive_players(self) -> list[Player]:
        return [player for player in self.players.values() if player.alive]

    def current_speaker_id(self) -> Optional[int]:
        if 0 <= self.speech_cursor < len(self.speech_order):
            return self.speech_order[self.speech_cursor]
        return None

    def step(self, action: Optional[GameAction] = None, viewer_id: Optional[int] = None) -> StepResult:
        action = action or GameAction(actor_id=self.abilities.action_actor(), action_type="skip")
        if action.idempotency_key and action.idempotency_key in self._step_cache:
            return self._step_cache[action.idempotency_key]

        snapshot_viewer = viewer_id if viewer_id is not None else action.actor_id
        action = self._normalize_public_viewer_action(action, viewer_id)
        error = self._validate_action(action)
        if error is not None:
            result = StepResult(
                accepted=False,
                error=error,
                server_seq=self.state_seq,
                effects=[],
                snapshot=self.to_snapshot(snapshot_viewer),
            )
        else:
            before_phase = self.phase
            before_winner = self.winner
            before_seq = self.state_seq
            snapshot = self.apply_action(action)
            if snapshot_viewer != action.actor_id:
                snapshot = self.to_snapshot(snapshot_viewer)
            result = StepResult(
                accepted=True,
                error=None,
                server_seq=self.state_seq,
                effects=self._describe_effects(before_seq, before_phase, before_winner),
                snapshot=snapshot,
            )

        if action.idempotency_key:
            self._step_cache[action.idempotency_key] = result
        return result

    def _normalize_public_viewer_action(self, action: GameAction, viewer_id: Optional[int]) -> GameAction:
        if viewer_id is None or action.actor_id is not None or self.phase not in PUBLIC_ACTION_PHASES:
            return action
        if action.extra.get("force_resolve") or action.extra.get("auto_fill"):
            return action
        required = set(self._public_required_actor_ids())
        if viewer_id not in required:
            return action
        if self.phase == Phase.SHERIFF_ELECTION:
            if len(action.target_ids) > 1:
                return action
            wants_badge = viewer_id in action.target_ids or action.target_id == viewer_id
            return replace(action, actor_id=viewer_id, target_id=viewer_id if wants_badge else None, target_ids=[viewer_id] if wants_badge else [])
        if self.phase in {Phase.SHERIFF_VOTE, Phase.DAY_VOTE}:
            vote_keys = set(action.votes)
            if vote_keys and vote_keys.issuperset(required):
                return action
            if len(vote_keys) <= 1 or self.public_action_choices:
                votes = {viewer_id: action.votes[viewer_id]} if viewer_id in action.votes else {}
                return replace(action, actor_id=viewer_id, votes=votes)
        return action

    def _validate_action(self, action: GameAction) -> Optional[str]:
        if self.phase == Phase.GAME_OVER:
            return "game is already over"
        if action.client_seq is not None and action.client_seq != self.state_seq:
            return f"client_seq mismatch: client={action.client_seq}, server={self.state_seq}"
        if action.action_type not in {"submit", "skip", "self_destruct", "withdraw", "challenge"}:
            return f"unsupported action_type: {action.action_type}"
        if action.action_type == "self_destruct":
            if action.actor_id is None or not self.abilities.can_self_destruct(action.actor_id):
                return "self_destruct is not allowed for this player and phase"
            if action.target_id is not None and action.target_id not in [p.id for p in self.alive_players() if p.id != action.actor_id]:
                return f"invalid self_destruct target: {action.target_id}"
            return None
        if action.action_type == "challenge":
            if action.actor_id is None or action.actor_id not in self.players:
                return "challenge requires a valid actor"
            actor = self.players[action.actor_id]
            if not actor.alive or actor.role != RoleType.KNIGHT:
                return "only an alive knight can challenge"
            if action.actor_id in self.resources.knight_used_ids:
                return "knight challenge has already been used"
            if self.phase not in {Phase.SHERIFF_SPEECH, Phase.DAY_SPEECH, Phase.DAY_VOTE}:
                return "knight challenge is only allowed during day discussion or vote"
            if action.target_id not in [p.id for p in self.alive_players() if p.id != action.actor_id]:
                return f"invalid challenge target: {action.target_id}"
            return None
        expected_actor = self.abilities.action_actor()

        if action.action_type == "withdraw":
            if self.phase != Phase.SHERIFF_SPEECH:
                return "withdraw is only allowed during sheriff speech"
            if action.actor_id != expected_actor:
                return f"actor {action.actor_id} cannot withdraw now; expected {expected_actor}"
            if action.actor_id not in self.sheriff_on_stage_ids:
                return "only sheriff candidates can withdraw"
            return None

        if self.phase not in PUBLIC_ACTION_PHASES:
            if expected_actor is not None:
                if action.actor_id != expected_actor:
                    return f"actor {action.actor_id} cannot act in phase {self.phase.value}; expected {expected_actor}"
                if self.phase not in {Phase.LAST_WORDS, Phase.BADGE_TRANSFER, Phase.DEATH_SHOT} and not self.players[expected_actor].alive:
                    return "actor is dead"
            elif action.actor_id is not None and action.actor_id not in self.players:
                return f"unknown actor: {action.actor_id}"
        elif action.actor_id is not None and action.actor_id not in self.players:
            return f"unknown actor: {action.actor_id}"

        if action.action_type == "skip" and self.phase not in PUBLIC_ACTION_PHASES:
            return None

        if self.phase == Phase.SHERIFF_ELECTION:
            required = set(self._public_required_actor_ids())
            alive_ids = {player.id for player in self.alive_players()}
            self._ensure_public_action_state()
            allow_public_duplicates = bool(action.extra.get("force_resolve") or action.extra.get("auto_fill"))
            if action.actor_id is not None:
                if action.actor_id in self.public_action_choices and not allow_public_duplicates:
                    return f"public action already submitted by actor {action.actor_id}"
                if action.actor_id not in required:
                    return f"invalid sheriff election actor: {action.actor_id}"
                selected = set(action.target_ids)
                if action.target_id is not None:
                    selected.add(action.target_id)
                invalid = [pid for pid in selected if pid != action.actor_id]
                if invalid:
                    return f"invalid sheriff candidates: {invalid}"
                return None
            invalid = [pid for pid in action.target_ids if pid not in alive_ids]
            if invalid:
                return f"invalid sheriff candidates: {invalid}"
            return None

        if self.phase == Phase.SHERIFF_VOTE:
            voters = set(self._public_required_actor_ids())
            candidates = set(self.sheriff_candidate_ids)
            self._ensure_public_action_state()
            allow_public_duplicates = bool(action.extra.get("force_resolve") or action.extra.get("auto_fill"))
            if action.actor_id is not None:
                if action.actor_id in self.public_action_choices and not allow_public_duplicates:
                    return f"public action already submitted by actor {action.actor_id}"
                if action.actor_id not in voters:
                    return f"invalid sheriff voter: {action.actor_id}"
                target_id = action.votes.get(action.actor_id, action.target_id)
                if target_id is not None and target_id not in candidates:
                    return f"invalid sheriff vote target: {target_id}"
                return None
            duplicate_voters = sorted(voter_id for voter_id in action.votes if voter_id in self.public_action_choices)
            if duplicate_voters and not allow_public_duplicates:
                return f"public action already submitted by actor {duplicate_voters[0]}"
            return self._validate_votes(action.votes, voters, candidates, "sheriff")

        if self.phase == Phase.DAY_VOTE:
            alive_ids = {p.id for p in self.alive_players()}
            voters = set(self._public_required_actor_ids())
            self._ensure_public_action_state()
            allow_public_duplicates = bool(action.extra.get("force_resolve") or action.extra.get("auto_fill"))
            if action.actor_id is not None:
                if action.actor_id in self.public_action_choices and not allow_public_duplicates:
                    return f"public action already submitted by actor {action.actor_id}"
                if action.actor_id not in voters:
                    return f"invalid exile voter: {action.actor_id}"
                target_id = action.votes.get(action.actor_id, action.target_id)
                if target_id is not None and (target_id not in alive_ids or target_id == action.actor_id):
                    return f"invalid exile target: {target_id}"
                return None
            for voter_id, target_id in action.votes.items():
                if voter_id in self.public_action_choices and not allow_public_duplicates:
                    return f"public action already submitted by actor {voter_id}"
                if voter_id not in voters:
                    return f"invalid exile voter: {voter_id}"
                if target_id not in alive_ids or target_id == voter_id:
                    return f"invalid exile target: {target_id}"
            return None

        candidates = set(self.abilities.target_candidates(action.actor_id))
        if action.target_id is not None and action.target_id not in candidates:
            return f"invalid target_id {action.target_id} for phase {self.phase.value}"
        invalid_targets = [pid for pid in action.target_ids if pid not in candidates]
        if invalid_targets:
            return f"invalid target_ids {invalid_targets} for phase {self.phase.value}"
        return None

    def _validate_votes(self, votes: dict[int, int], voters: set[int], candidates: set[int], label: str) -> Optional[str]:
        for voter_id, target_id in votes.items():
            if voter_id not in voters:
                return f"invalid {label} voter: {voter_id}"
            if target_id not in candidates:
                return f"invalid {label} vote target: {target_id}"
        return None

    def _describe_effects(self, before_seq: int, before_phase: Phase, before_winner: Optional[str]) -> list[str]:
        effects = [f"state_seq:{before_seq}->{self.state_seq}"]
        if before_phase != self.phase:
            effects.append(f"phase:{before_phase.value}->{self.phase.value}")
        if before_winner != self.winner and self.winner is not None:
            effects.append(f"winner:{self.winner}")
        return effects

    def apply_action(self, action: Optional[GameAction] = None) -> GameSnapshot:
        if self.phase == Phase.GAME_OVER:
            return self.to_snapshot(action.actor_id if action else None)
        action = action or GameAction(actor_id=self.abilities.action_actor(), action_type="skip")
        if action.action_type == "self_destruct":
            changed = self.self_destruct(action.actor_id, action.target_id)
            if changed:
                self.state_seq += 1
            return self.to_snapshot(action.actor_id)
        if action.action_type == "challenge":
            self.knight_challenge(action.actor_id, action.target_id)
            self._check_winner()
            self.state_seq += 1
            return self.to_snapshot(action.actor_id)

        handlers = {
            Phase.CUPID_LINK: self._handle_cupid_link,
            Phase.WILD_CHILD_IDOL: self._handle_wild_child_idol,
            Phase.WOLF_CHAT: self._handle_wolf_chat,
            Phase.WOLF_BEAUTY: self._handle_wolf_beauty,
            Phase.SEER_CHECK: self._handle_seer_check,
            Phase.WITCH_HEAL: self._handle_witch_heal,
            Phase.WITCH_POISON: self._handle_witch_poison,
            Phase.GUARDIAN_PROTECT: self._handle_guardian_protect,
            Phase.FLUTIST_CHARM: self._handle_flutist_charm,
            Phase.HUNTER_CHOICE: self._handle_hunter_choice,
            Phase.NIGHT_SETTLE: self._handle_night_settle,
            Phase.DEATH_SHOT: self._handle_death_shot,
            Phase.SHERIFF_ELECTION: self._handle_sheriff_election,
            Phase.SHERIFF_SPEECH: self._handle_sheriff_speech,
            Phase.SHERIFF_VOTE: self._handle_sheriff_vote,
            Phase.DAY_SPEECH: self._handle_day_speech,
            Phase.DAY_VOTE: self._handle_day_vote,
            Phase.LAST_WORDS: self._handle_last_words,
            Phase.BADGE_TRANSFER: self._handle_badge_transfer,
        }
        handler = handlers.get(self.phase)
        if handler:
            handler(action)
            self._check_winner()
            self.state_seq += 1
        return self.to_snapshot(action.actor_id)

    def to_snapshot(self, viewer_id: Optional[int] = None, reveal: bool = False) -> GameSnapshot:
        actor_id = self.abilities.action_actor()
        show_roles = reveal or self.phase == Phase.GAME_OVER
        viewer_is_wolf = viewer_id is not None and viewer_id in self.players and self.players[viewer_id].meta.is_wolf
        player_views: list[PlayerView] = []
        for player in self.players.values():
            can_see_role = show_roles or player.id == viewer_id or (viewer_is_wolf and player.meta.is_wolf)
            player_views.append(
                PlayerView(
                    id=player.id,
                    name=player.name,
                    alive=player.alive,
                    can_vote=player.can_vote,
                    is_sheriff=player.is_sheriff,
                    role=player.meta.display_name if can_see_role else None,
                    camp=self.camps.effective_camp(player.id).value if can_see_role else None,
                )
            )
        wolf_chat = self.wolf_chat_records if (show_roles or viewer_is_wolf) else []
        public_action_phases = {Phase.SHERIFF_ELECTION, Phase.SHERIFF_VOTE, Phase.DAY_VOTE}
        target_actor_id = actor_id
        if target_actor_id is None and viewer_id is not None and self.phase in public_action_phases:
            target_actor_id = viewer_id
        can_see_pending_targets = (
            show_roles
            or viewer_id == actor_id
            or (viewer_id is not None and self.phase in public_action_phases)
            or (self.phase == Phase.WOLF_CHAT and viewer_is_wolf)
        )
        visible_events = self.events[-50:] if show_roles else [event for event in self.events[-50:] if event.public]
        return GameSnapshot(
            game_id=self.game_id,
            state_seq=self.state_seq,
            phase=self.phase,
            day=self.day,
            winner=self.winner,
            winner_reason=self.winner_reason,
            pending_actor_id=actor_id,
            pending_action=self.phase.value if self.phase != Phase.GAME_OVER else None,
            available_actions=self._available_actions(actor_id, viewer_id),
            target_candidates=self.abilities.target_candidates(target_actor_id) if can_see_pending_targets else [],
            players=player_views,
            events=visible_events,
            wolf_chat_records=wolf_chat,
            speeches=self.speeches,
            votes=self.votes,
            night_summaries=self.night_summaries if show_roles else self._public_night_summaries(),
            public_action_status=self._public_action_status(),
            private_message=self.abilities.private_message(viewer_id),
        )

    def _public_night_summaries(self) -> list[NightSummary]:
        return [NightSummary(day=s.day, deaths=list(s.deaths)) for s in self.night_summaries]

    def _available_actions(self, actor_id: Optional[int], viewer_id: Optional[int] = None) -> list[str]:
        if self.phase == Phase.GAME_OVER:
            return []
        actions: list[str] = []
        public_actor = viewer_id if viewer_id in self.players else None
        if actor_id is not None or (self.phase in PUBLIC_ACTION_PHASES and public_actor is not None and self.players[public_actor].alive):
            actions.extend(["submit", "skip"])
        elif self.phase in PUBLIC_ACTION_PHASES:
            actions.extend(["submit", "skip"])
        if self.phase == Phase.SHERIFF_SPEECH and actor_id is not None and actor_id in self.sheriff_on_stage_ids:
            actions.append("withdraw")
        if (
            actor_id is not None
            and actor_id in self.players
            and self.players[actor_id].alive
            and self.players[actor_id].role == RoleType.KNIGHT
            and actor_id not in self.resources.knight_used_ids
            and self.phase in {Phase.SHERIFF_SPEECH, Phase.DAY_SPEECH, Phase.DAY_VOTE}
            and self.abilities.target_candidates(actor_id)
        ):
            actions.append("challenge")
        boom_actor = actor_id if actor_id is not None else public_actor
        if boom_actor is not None and self.abilities.can_self_destruct(boom_actor):
            actions.append("self_destruct")
        return list(dict.fromkeys(actions))

    def _public_required_actor_ids(self) -> list[int]:
        if self.phase == Phase.SHERIFF_ELECTION:
            return [p.id for p in self.alive_players()]
        if self.phase == Phase.SHERIFF_VOTE:
            on_stage = set(self.sheriff_on_stage_ids)
            return [p.id for p in self.alive_players() if p.id not in on_stage]
        if self.phase == Phase.DAY_VOTE:
            return [p.id for p in self.alive_players() if p.can_vote]
        return []

    def _ensure_public_action_state(self) -> None:
        if self.phase not in PUBLIC_ACTION_PHASES:
            return
        required = self._public_required_actor_ids()
        if self.public_action_phase != self.phase or self.public_action_day != self.day:
            self.public_action_phase = self.phase
            self.public_action_day = self.day
            self.public_action_required_ids = required
            self.public_action_choices = {}
            return
        self.public_action_required_ids = required
        self.public_action_choices = {pid: choice for pid, choice in self.public_action_choices.items() if pid in required}

    def _clear_public_action_state(self) -> None:
        self.public_action_phase = None
        self.public_action_day = 0
        self.public_action_required_ids = []
        self.public_action_choices = {}

    def _public_action_status(self) -> Optional[PublicActionStatus]:
        if self.phase not in PUBLIC_ACTION_PHASES:
            return None
        self._ensure_public_action_state()
        required = list(self.public_action_required_ids)
        submitted = [pid for pid in required if pid in self.public_action_choices]
        pending = [pid for pid in required if pid not in self.public_action_choices]
        return PublicActionStatus(
            phase=self.phase,
            day=self.day,
            required_actor_ids=required,
            submitted_actor_ids=submitted,
            pending_actor_ids=pending,
            choices=dict(self.public_action_choices),
            ready=not pending,
        )

    def _public_actions_ready(self) -> bool:
        return all(pid in self.public_action_choices for pid in self.public_action_required_ids)

    def _record_public_choice(self, actor_id: int, choice: object) -> bool:
        if actor_id not in self.public_action_required_ids or actor_id in self.public_action_choices:
            return False
        self.public_action_choices[actor_id] = choice
        return True

    def _record_public_vote_choice(self, voter_id: int, target_id: Optional[int], vote_type: str) -> bool:
        if not self._record_public_choice(voter_id, target_id):
            return False
        if target_id is not None:
            weight = 1.5 if vote_type == "exile" and self.players[voter_id].is_sheriff else 1.0
            self.votes.append(VoteRecord(self.day, voter_id, target_id, weight, vote_type))
        return True

    def _auto_fill_public_choices(self, action: GameAction) -> None:
        if not (action.extra.get("force_resolve") or action.extra.get("auto_fill")):
            return
        for actor_id in list(self.public_action_required_ids):
            if actor_id in self.public_action_choices:
                continue
            if self.phase == Phase.SHERIFF_ELECTION:
                self._record_public_choice(actor_id, False)
            elif self.phase == Phase.SHERIFF_VOTE:
                target_id = self._preferred_public_vote_fill_target(actor_id, list(self.sheriff_candidate_ids))
                self._record_public_vote_choice(actor_id, target_id, "sheriff")
            elif self.phase == Phase.DAY_VOTE:
                candidates = [p.id for p in self.alive_players() if p.id != actor_id]
                target_id = self._preferred_public_vote_fill_target(actor_id, candidates)
                self._record_public_vote_choice(actor_id, target_id, "exile")

    def _public_vote_target(self, action: GameAction, voter_id: int, candidates: list[int]) -> Optional[int]:
        target_id = action.votes.get(voter_id, action.target_id)
        return target_id if target_id in candidates else None

    def _preferred_public_vote_fill_target(self, actor_id: int, candidates: list[int]) -> Optional[int]:
        if not candidates:
            return None
        existing = [target_id for target_id in self.public_action_choices.values() if target_id in candidates]
        if existing:
            return Counter(existing).most_common(1)[0][0]
        return candidates[0]

    def _enter_night(self, first: bool = False) -> None:
        self._restore_flutist_vote_rights()
        self._clear_public_action_state()
        self.night = NightState()
        self.wolf_chat_records = []
        if first and self.relations.cupid_id is not None and not self.cupid_done and self.players[self.relations.cupid_id].alive:
            self.phase = Phase.CUPID_LINK
            return
        if first and self.relations.wild_child_id is not None and not self.wild_child_done and self.players[self.relations.wild_child_id].alive:
            self.phase = Phase.WILD_CHILD_IDOL
            return
        self._start_wolf_chat()

    def _start_wolf_chat(self) -> None:
        self.night.wolf_actor_ids = self.abilities.wolf_actor_ids()
        self.night.wolf_cursor = 0
        self.phase = Phase.WOLF_CHAT
        if not self.night.wolf_actor_ids:
            self._advance_night_phase()

    def _advance_night_phase(self) -> None:
        order = [
            Phase.WOLF_BEAUTY,
            Phase.SEER_CHECK,
            Phase.WITCH_HEAL,
            Phase.WITCH_POISON,
            Phase.GUARDIAN_PROTECT,
            Phase.FLUTIST_CHARM,
            Phase.HUNTER_CHOICE,
            Phase.NIGHT_SETTLE,
        ]
        if self.phase == Phase.WOLF_CHAT:
            self.phase = order[0]
        else:
            idx = order.index(self.phase)
            self.phase = order[idx + 1] if idx + 1 < len(order) else Phase.NIGHT_SETTLE
        self._skip_empty_night_phase()

    def _skip_empty_night_phase(self) -> None:
        while self.phase not in {Phase.NIGHT_SETTLE, Phase.WOLF_CHAT}:
            actor = self.abilities.action_actor()
            if actor is not None and self.players[actor].alive:
                return
            self._advance_night_phase()

    def _handle_cupid_link(self, action: GameAction) -> None:
        candidates = self.abilities.target_candidates(self.relations.cupid_id)
        targets = [pid for pid in action.target_ids if pid in candidates]
        if len(targets) < 2 and len(candidates) >= 2:
            targets = candidates[:2]
        if len(targets) >= 2:
            self.relations.lovers = {targets[0]: targets[1], targets[1]: targets[0]}
            self.relations.love_chain_type = self.camps.classify_lovers()
            self.events.append(GameEvent(self.day, self.phase.value, f"丘比特连接了 {targets[0]} 与 {targets[1]}。", public=False))
        self.cupid_done = True
        if self.relations.wild_child_id is not None and not self.wild_child_done and self.players[self.relations.wild_child_id].alive:
            self.phase = Phase.WILD_CHILD_IDOL
        else:
            self._start_wolf_chat()

    def _handle_wild_child_idol(self, action: GameAction) -> None:
        candidates = self.abilities.target_candidates(self.relations.wild_child_id)
        target = action.target_id if action.target_id in candidates else (candidates[0] if candidates else None)
        if target is not None:
            self.relations.wild_child_idol_id = target
            self.events.append(GameEvent(self.day, self.phase.value, f"野孩子选择了 {target} 作为偶像。", public=False))
        self.wild_child_done = True
        self._start_wolf_chat()

    def _handle_wolf_chat(self, action: GameAction) -> None:
        actor = self.abilities.action_actor()
        candidates = self.abilities.wolf_target_candidates()
        if actor is None:
            self._finalize_wolf_chat()
            return
        target = action.target_id if action.target_id in candidates else (candidates[0] if candidates else None)
        self.wolf_chat_records.append(
            WolfChatRecord(self.day, actor, action.content or "今晚先按公开高威胁位置处理。", target)
        )
        self.night.wolf_cursor += 1
        if self.night.wolf_cursor >= len(self.night.wolf_actor_ids):
            self._finalize_wolf_chat()

    def _finalize_wolf_chat(self) -> None:
        proposals = [r.proposed_target_id for r in self.wolf_chat_records if r.proposed_target_id is not None]
        if proposals:
            self.night.wolf_target_id = Counter(proposals).most_common(1)[0][0]
        else:
            candidates = self.abilities.wolf_target_candidates()
            self.night.wolf_target_id = candidates[0] if candidates else None
        self.events.append(GameEvent(self.day, "wolf_chat", "狼人夜聊完成。", public=False))
        self._advance_night_phase()

    def _handle_wolf_beauty(self, action: GameAction) -> None:
        candidates = self.abilities.target_candidates(action.actor_id)
        if action.target_id in candidates:
            self.night.wolf_beauty_target_id = action.target_id
        self._advance_night_phase()

    def _handle_seer_check(self, action: GameAction) -> None:
        candidates = self.abilities.target_candidates(action.actor_id)
        target = action.target_id if action.target_id in candidates else None
        if target is not None:
            self.night.seer_target_id = target
            self.night.seer_result = "狼人" if self.camps.effective_camp(target) == Camp.WOLF else "好人"
            self.resources.seer_results[target] = self.night.seer_result
            if self.players[target].role == RoleType.EVIL_KNIGHT and action.actor_id is not None:
                self.events.append(GameEvent(self.day, "seer", "预言家查验恶灵骑士，反伤将在夜间结算。", public=False))
        self._advance_night_phase()

    def _handle_witch_heal(self, action: GameAction) -> None:
        candidates = self.abilities.target_candidates(action.actor_id)
        if action.target_id in candidates and self.resources.witch_antidote_available:
            self.night.witch_saved = True
            self.resources.witch_antidote_available = False
        self._advance_night_phase()

    def _handle_witch_poison(self, action: GameAction) -> None:
        candidates = self.abilities.target_candidates(action.actor_id)
        if action.target_id in candidates and self.resources.witch_poison_available and not self.night.witch_saved:
            self.night.witch_poison_target_id = action.target_id
            self.resources.witch_poison_available = False
        self._advance_night_phase()

    def _handle_guardian_protect(self, action: GameAction) -> None:
        candidates = self.abilities.target_candidates(action.actor_id)
        if action.target_id in candidates:
            self.night.guardian_target_id = action.target_id
            self.resources.guardian_last_target_id = action.target_id
        self._advance_night_phase()

    def _handle_flutist_charm(self, action: GameAction) -> None:
        candidates = set(self.abilities.target_candidates(action.actor_id))
        targets = [pid for pid in action.target_ids if pid in candidates][:2]
        self.night.flutist_target_ids = targets
        self.resources.flutist_charmed_ids.update(targets)
        self._advance_night_phase()

    def _handle_hunter_choice(self, action: GameAction) -> None:
        if action.actor_id is not None and action.target_id in [p.id for p in self.alive_players() if p.id != action.actor_id]:
            self.night.hunter_shot_target_id = action.target_id
            self.night.death_shot_target_ids[action.actor_id] = action.target_id
        self._advance_night_phase()

    def _handle_night_settle(self, action: GameAction) -> None:
        death_causes: dict[int, DeathCause] = {}
        wolf_target = self.night.wolf_target_id
        if wolf_target is not None and self.players[wolf_target].alive:
            blocked = (
                self.night.witch_saved
                or self.night.guardian_target_id == wolf_target
            )
            if not blocked and not self.abilities.night_damage_immune(wolf_target):
                death_causes[wolf_target] = DeathCause.WOLF_KILL
        poison_target = self.night.witch_poison_target_id
        if poison_target is not None:
            if self.players[poison_target].role == RoleType.EVIL_KNIGHT:
                witches = [p.id for p in self.alive_players() if p.role == RoleType.WITCH]
                for witch_id in witches[:1]:
                    death_causes[witch_id] = DeathCause.EVIL_KNIGHT_RETALIATE
            elif not self.abilities.night_damage_immune(poison_target):
                death_causes[poison_target] = DeathCause.WITCH_POISON

        # Evil knight retaliates against seer, while remaining immune to night damage.
        if self.night.seer_target_id is not None and self.players[self.night.seer_target_id].role == RoleType.EVIL_KNIGHT:
            seers = [p.id for p in self.alive_players() if p.role == RoleType.PROPHET]
            for seer_id in seers[:1]:
                death_causes[seer_id] = DeathCause.EVIL_KNIGHT_RETALIATE

        deaths = self._apply_deaths_with_causes(death_causes)
        self.night.deaths = sorted(deaths)
        self._apply_flutist_vote_penalty()
        self.night_summaries.append(
            NightSummary(
                day=self.day,
                wolf_target_id=self.night.wolf_target_id,
                wolf_beauty_target_id=self.night.wolf_beauty_target_id,
                seer_target_id=self.night.seer_target_id,
                seer_result=self.night.seer_result,
                witch_saved=self.night.witch_saved,
                witch_poison_target_id=self.night.witch_poison_target_id,
                guardian_target_id=self.night.guardian_target_id,
                flutist_target_ids=list(self.night.flutist_target_ids),
                deaths=sorted(deaths),
            )
        )
        if deaths:
            self.events.append(GameEvent(self.day, "night", "昨夜死亡：" + "、".join(str(pid) for pid in sorted(deaths))))
        else:
            self.events.append(GameEvent(self.day, "night", "昨夜是平安夜。"))
        if self._enter_death_shot_if_pending("night"):
            return
        self._resume_after_night_settle()

    def _resume_after_night_settle(self) -> None:
        if self.sheriff_id is not None and not self.players[self.sheriff_id].alive:
            self.current_subject_id = self.sheriff_id
            self.badge_transfer_resume = "day"
            self.phase = Phase.BADGE_TRANSFER
        elif self.day == 1 and not self.sheriff_done:
            self.phase = Phase.SHERIFF_ELECTION
        else:
            self._prepare_day_speech()

    def _apply_deaths(self, deaths: set[int], cause: DeathCause) -> set[int]:
        return self._apply_deaths_with_causes({pid: cause for pid in deaths})

    def _apply_deaths_with_causes(self, death_causes: dict[int, DeathCause]) -> set[int]:
        pending = list(death_causes)
        processed: set[int] = set()
        applied: set[int] = set()
        while pending:
            pid = pending.pop(0)
            if pid in processed:
                continue
            processed.add(pid)
            player = self.players[pid]
            if not player.alive:
                continue
            cause = death_causes[pid]
            player.alive = False
            applied.add(pid)
            self.death_causes[pid] = cause
            self.events.append(GameEvent(self.day, cause.value, f"{pid} 死亡，原因：{cause.value}。", public=False))
            lover_id = self.relations.lovers.get(pid)
            if lover_id is not None and self.players[lover_id].alive:
                death_causes.setdefault(lover_id, DeathCause.LOVERS)
                pending.append(lover_id)
            if player.role == RoleType.WOLF_BEAUTY and self.night.wolf_beauty_target_id is not None:
                target_id = self.night.wolf_beauty_target_id
                if self.players[target_id].alive:
                    death_causes.setdefault(target_id, DeathCause.WOLF_BEAUTY)
                    pending.append(target_id)
            if player.role == RoleType.BOMBER:
                self._queue_bomber_explosion(pid, cause, death_causes, pending)
            self._queue_death_shot_if_allowed(player, cause)
        if any(self.players[pid].role == RoleType.BOMBER for pid in applied) and not any(p.alive for p in self.players.values()):
            self.bomber_win_pending = True
        return applied

    def _queue_death_shot_if_allowed(self, player: Player, cause: DeathCause) -> None:
        if not player.meta.can_shoot_on_death:
            return
        if cause == DeathCause.WITCH_POISON:
            return
        if player.role == RoleType.WOLF_KING and cause == DeathCause.SELF_DESTRUCT:
            return
        if player.id in self.resources.death_shot_used_ids or player.id in self.death_shot_queue:
            return
        self.death_shot_queue.append(player.id)
        self.events.append(GameEvent(self.day, "death_shot", f"{player.id} 可发动死亡开枪。", public=False))

    def _enter_death_shot_if_pending(self, resume: str, subject_id: Optional[int] = None) -> bool:
        self.death_shot_queue = [
            pid for pid in self.death_shot_queue
            if pid in self.players
            and pid not in self.resources.death_shot_used_ids
            and any(player.alive and player.id != pid for player in self.players.values())
        ]
        if not self.death_shot_queue:
            return False
        if self.phase != Phase.DEATH_SHOT:
            self.death_shot_resume = resume
            self.death_shot_resume_subject_id = subject_id
        self.current_subject_id = self.death_shot_queue[0]
        self.phase = Phase.DEATH_SHOT
        return True

    def _handle_death_shot(self, action: GameAction) -> None:
        shooter_id = self.current_subject_id
        if shooter_id is None:
            self._resume_after_death_shot()
            return
        if shooter_id in self.death_shot_queue:
            self.death_shot_queue.remove(shooter_id)
        self.resources.death_shot_used_ids.add(shooter_id)
        candidates = self.abilities.target_candidates(shooter_id)
        target_id = action.target_id if action.target_id in candidates and action.action_type != "skip" else None
        if target_id is None:
            preferred_target_id = self.night.death_shot_target_ids.get(shooter_id)
            if action.action_type != "skip" and preferred_target_id in candidates:
                target_id = preferred_target_id
        if target_id is not None:
            self._apply_deaths({target_id}, DeathCause.HUNTER_SHOT)
            self.events.append(GameEvent(self.day, "death_shot", f"{shooter_id} 死亡开枪带走 {target_id}。"))
        else:
            self.events.append(GameEvent(self.day, "death_shot", f"{shooter_id} 放弃死亡开枪。"))
        if self._enter_death_shot_if_pending(self.death_shot_resume, self.death_shot_resume_subject_id):
            return
        self._resume_after_death_shot()

    def _resume_after_death_shot(self) -> None:
        resume = self.death_shot_resume
        subject_id = self.death_shot_resume_subject_id
        self.death_shot_resume = "night"
        self.death_shot_resume_subject_id = None
        self.current_subject_id = None
        if resume == "night":
            self._resume_after_night_settle()
        elif resume == "last_words":
            self.current_subject_id = subject_id
            self.phase = Phase.LAST_WORDS
        else:
            self._advance_to_next_night()

    def _queue_bomber_explosion(
        self,
        bomber_id: int,
        cause: DeathCause,
        death_causes: dict[int, DeathCause],
        pending: list[int],
    ) -> None:
        if cause == DeathCause.WOLF_KILL:
            wolf_ids = sorted(
                player.id
                for player in self.alive_players()
                if player.meta.is_wolf or self.camps.effective_camp(player.id) == Camp.WOLF
            )
            if not wolf_ids:
                return
            rng = random.Random(f"{self.rng_seed}:{self.day}:{bomber_id}:bomber")
            target_id = rng.choice(wolf_ids)
            if target_id not in death_causes and self.players[target_id].alive:
                death_causes[target_id] = DeathCause.BOMB
                pending.append(target_id)
                self.events.append(GameEvent(self.day, "bomb", f"炸弹人 {bomber_id} 被狼人杀害，引爆带走 {target_id}。"))
            return

        if cause == DeathCause.VOTE:
            voter_ids = sorted({
                vote.voter_id
                for vote in self.votes
                if vote.day == self.day and vote.vote_type == "exile" and vote.target_id == bomber_id
            })
            exploded = []
            for voter_id in voter_ids:
                if voter_id in death_causes or voter_id not in self.players or not self.players[voter_id].alive:
                    continue
                death_causes[voter_id] = DeathCause.BOMB
                pending.append(voter_id)
                exploded.append(voter_id)
            if exploded:
                self.events.append(GameEvent(self.day, "bomb", f"炸弹人 {bomber_id} 被放逐，引爆投票者：" + "、".join(str(pid) for pid in exploded) + "。"))

    def _restore_flutist_vote_rights(self) -> None:
        if not self.resources.flutist_muted_vote_ids:
            return
        for player_id in list(self.resources.flutist_muted_vote_ids):
            player = self.players.get(player_id)
            if player is not None and player.alive and not player.idiot_revealed:
                player.can_vote = True
        self.resources.flutist_muted_vote_ids.clear()

    def _apply_flutist_vote_penalty(self) -> None:
        muted = []
        for player_id in list(dict.fromkeys(self.night.flutist_target_ids)):
            player = self.players.get(player_id)
            if player is None or not player.alive:
                continue
            player.can_vote = False
            self.resources.flutist_muted_vote_ids.add(player_id)
            muted.append(player_id)
        if muted:
            self.events.append(GameEvent(self.day, "flutist", "被吹笛人迷惑，次日失去投票权：" + "、".join(str(pid) for pid in muted) + "。"))

    def _handle_sheriff_election(self, action: GameAction) -> None:
        self._ensure_public_action_state()
        if action.actor_id is not None:
            selected = set(action.target_ids)
            if action.target_id is not None:
                selected.add(action.target_id)
            self._record_public_choice(action.actor_id, action.actor_id in selected and action.action_type != "skip")
        else:
            selected = set(action.target_ids)
            fill_missing_as_skip = not (action.extra.get("force_resolve") or action.extra.get("auto_fill"))
            for actor_id in self.public_action_required_ids:
                if actor_id in selected:
                    self._record_public_choice(actor_id, True)
                elif fill_missing_as_skip:
                    self._record_public_choice(actor_id, False)
        self._auto_fill_public_choices(action)
        if not self._public_actions_ready():
            return
        candidates = [pid for pid in self.public_action_required_ids if self.public_action_choices.get(pid) is True and self.players[pid].alive]
        self.sheriff_on_stage_ids = list(dict.fromkeys(candidates))
        self.sheriff_candidate_ids = self.sheriff_on_stage_ids[:]
        self.sheriff_withdrawn_ids = set()
        self._clear_public_action_state()
        if not self.sheriff_candidate_ids:
            self._assign_sheriff(None)
            self.sheriff_done = True
            self._prepare_day_speech()
            return
        self.speech_order = self.sheriff_on_stage_ids[:]
        self.speech_cursor = 0
        self.phase = Phase.SHERIFF_SPEECH

    def _handle_sheriff_speech(self, action: GameAction) -> None:
        speaker = self.current_speaker_id()
        if speaker is None:
            self.phase = Phase.SHERIFF_VOTE
            return
        if action.action_type == "withdraw":
            self.sheriff_withdrawn_ids.add(speaker)
            if speaker in self.sheriff_candidate_ids:
                self.sheriff_candidate_ids.remove(speaker)
            self.speeches.append(SpeechRecord(self.day, speaker, action.content or "退水。", "sheriff"))
        else:
            self.speeches.append(SpeechRecord(self.day, speaker, action.content or "竞选警长。", "sheriff"))
        self.speech_cursor += 1
        if self.current_speaker_id() is None:
            self.phase = Phase.SHERIFF_VOTE

    def _handle_sheriff_vote(self, action: GameAction) -> None:
        self._ensure_public_action_state()
        if action.actor_id is not None:
            target_id = self._public_vote_target(action, action.actor_id, list(self.sheriff_candidate_ids))
            self._record_public_vote_choice(action.actor_id, target_id, "sheriff")
        else:
            fill_missing_as_skip = not (action.extra.get("force_resolve") or action.extra.get("auto_fill"))
            for voter_id in self.public_action_required_ids:
                if voter_id in action.votes:
                    target_id = action.votes[voter_id] if action.votes[voter_id] in self.sheriff_candidate_ids else None
                    self._record_public_vote_choice(voter_id, target_id, "sheriff")
                elif fill_missing_as_skip:
                    self._record_public_vote_choice(voter_id, None, "sheriff")
        self._auto_fill_public_choices(action)
        if not self._public_actions_ready():
            return
        tally = {pid: 0.0 for pid in self.sheriff_candidate_ids}
        for voter_id, target_id in self.public_action_choices.items():
            if target_id in tally:
                tally[target_id] += 1.0
        self._clear_public_action_state()
        if not tally:
            self._assign_sheriff(None)
            self.sheriff_done = True
            self._prepare_day_speech()
            return
        max_vote = max(tally.values())
        winners = [pid for pid, score in tally.items() if score == max_vote]
        self.sheriff_done = True
        if len(winners) == 1:
            self._assign_sheriff(winners[0])
            self.events.append(GameEvent(self.day, "sheriff", f"{winners[0]} 当选警长。"))
        else:
            self._assign_sheriff(None)
            self.events.append(GameEvent(self.day, "sheriff", "警长投票平票，警徽流失。"))
        self._prepare_day_speech()

    def _assign_sheriff(self, player_id: Optional[int]) -> None:
        for player in self.players.values():
            player.is_sheriff = False
        self.sheriff_id = player_id
        if player_id is not None:
            self.players[player_id].is_sheriff = True

    def _prepare_day_speech(self) -> None:
        alive_ids = [p.id for p in self.alive_players()]
        if self.sheriff_id is not None and self.players[self.sheriff_id].alive and self.sheriff_id in alive_ids:
            idx = alive_ids.index(self.sheriff_id)
            self.speech_order = alive_ids[idx + 1 :] + alive_ids[: idx + 1]
        else:
            self.speech_order = alive_ids
        self.speech_cursor = 0
        self.phase = Phase.DAY_SPEECH

    def _handle_day_speech(self, action: GameAction) -> None:
        speaker = self.current_speaker_id()
        if speaker is None:
            self.phase = Phase.DAY_VOTE
            return
        self.speeches.append(SpeechRecord(self.day, speaker, action.content or "过。", "day"))
        self.speech_cursor += 1
        if self.current_speaker_id() is None:
            self.phase = Phase.DAY_VOTE

    def _handle_day_vote(self, action: GameAction) -> None:
        self._ensure_public_action_state()
        alive_ids = [p.id for p in self.alive_players()]
        if action.actor_id is not None:
            candidates = [pid for pid in alive_ids if pid != action.actor_id]
            target_id = self._public_vote_target(action, action.actor_id, candidates)
            self._record_public_vote_choice(action.actor_id, target_id, "exile")
        else:
            fill_missing_as_skip = not (action.extra.get("force_resolve") or action.extra.get("auto_fill"))
            for voter_id in self.public_action_required_ids:
                candidates = [pid for pid in alive_ids if pid != voter_id]
                if voter_id in action.votes:
                    target_id = action.votes[voter_id] if action.votes[voter_id] in candidates else None
                    self._record_public_vote_choice(voter_id, target_id, "exile")
                elif fill_missing_as_skip:
                    self._record_public_vote_choice(voter_id, None, "exile")
        self._auto_fill_public_choices(action)
        if not self._public_actions_ready():
            return
        tally: dict[int, float] = {}
        for voter_id, target_id in self.public_action_choices.items():
            if target_id is None:
                continue
            weight = 1.5 if self.players[voter_id].is_sheriff else 1.0
            tally[target_id] = tally.get(target_id, 0.0) + weight
        self._clear_public_action_state()
        if not tally:
            self._advance_to_next_night()
            return
        max_vote = max(tally.values())
        top = [pid for pid, score in tally.items() if score == max_vote]
        if len(top) != 1:
            self.events.append(GameEvent(self.day, "vote", "放逐投票平票，无人出局。"))
            self._advance_to_next_night()
            return
        self._execute_exile(top[0])

    def _execute_exile(self, player_id: int) -> None:
        player = self.players[player_id]
        if player.role == RoleType.IDIOT and not player.idiot_revealed:
            player.idiot_revealed = True
            player.can_vote = False
            self.events.append(GameEvent(self.day, "vote", f"{player_id} 翻牌白痴，免死但失去投票权。"))
            self._advance_to_next_night()
            return
        self._apply_deaths({player_id}, DeathCause.VOTE)
        self.current_subject_id = player_id
        self.events.append(GameEvent(self.day, "vote", f"{player_id} 被放逐出局。"))
        if self._enter_death_shot_if_pending("last_words", player_id):
            return
        self.phase = Phase.LAST_WORDS

    def _handle_last_words(self, action: GameAction) -> None:
        subject = self.current_subject_id
        if subject is not None:
            self.players[subject].last_words = action.content or "遗言结束。"
            self.speeches.append(SpeechRecord(self.day, subject, self.players[subject].last_words, "last_words"))
            if self.players[subject].is_sheriff:
                self.badge_transfer_resume = "night"
                self.phase = Phase.BADGE_TRANSFER
                return
        self._advance_to_next_night()

    def _handle_badge_transfer(self, action: GameAction) -> None:
        subject = self.current_subject_id
        if subject is not None:
            self.players[subject].is_sheriff = False
        if action.extra.get("tear_badge"):
            self._assign_sheriff(None)
        elif action.target_id is not None and action.target_id in [p.id for p in self.alive_players()]:
            self._assign_sheriff(action.target_id)
        else:
            self._assign_sheriff(None)
        resume = self.badge_transfer_resume
        self.badge_transfer_resume = "night"
        self.current_subject_id = None
        if resume == "day":
            if self.day == 1 and not self.sheriff_done:
                self.phase = Phase.SHERIFF_ELECTION
            else:
                self._prepare_day_speech()
        else:
            self._advance_to_next_night()

    def self_destruct(self, player_id: Optional[int], target_id: Optional[int] = None) -> bool:
        if player_id is None or not self.abilities.can_self_destruct(player_id):
            return False
        player = self.players[player_id]
        self._apply_deaths({player_id}, DeathCause.SELF_DESTRUCT)
        if player.role == RoleType.WHITE_WOLF_KING and target_id is not None and self.players[target_id].alive:
            self._apply_deaths({target_id}, DeathCause.SELF_DESTRUCT)
            self.events.append(GameEvent(self.day, "explode", f"白狼王 {player_id} 自爆带走 {target_id}。"))
        else:
            self.events.append(GameEvent(self.day, "explode", f"{player_id} 自爆，白天流程打断进入黑夜。"))
        if self.phase in {Phase.SHERIFF_ELECTION, Phase.SHERIFF_SPEECH, Phase.SHERIFF_VOTE}:
            self._clear_public_action_state()
            self.sheriff_candidate_ids = []
            self.sheriff_on_stage_ids = []
            self.sheriff_withdrawn_ids = set()
            self._assign_sheriff(None)
            self.sheriff_done = True
            self.events.append(GameEvent(self.day, "sheriff", "狼人警长阶段自爆，警徽流失。"))
        if self._enter_death_shot_if_pending("next_night"):
            return True
        self._check_winner()
        if self.phase != Phase.GAME_OVER:
            self._advance_to_next_night()
        return True

    def knight_challenge(self, player_id: Optional[int], target_id: Optional[int]) -> bool:
        if player_id is None or target_id is None:
            return False
        if player_id in self.resources.knight_used_ids:
            return False
        self.resources.knight_used_ids.add(player_id)
        if self.camps.effective_camp(target_id) == Camp.WOLF:
            dead_id = target_id
            self._apply_deaths({target_id}, DeathCause.VOTE)
            self.events.append(GameEvent(self.day, "knight", f"骑士 {player_id} 决斗命中，{target_id} 出局。"))
        else:
            dead_id = player_id
            self._apply_deaths({player_id}, DeathCause.VOTE)
            self.events.append(GameEvent(self.day, "knight", f"骑士 {player_id} 决斗失败，自己出局。"))
        self.current_subject_id = dead_id
        if self._enter_death_shot_if_pending("last_words", dead_id):
            return True
        self.phase = Phase.LAST_WORDS
        return True

    def _first_alive_except(self, player_id: int) -> Optional[int]:
        for player in self.alive_players():
            if player.id != player_id:
                return player.id
        return None

    def _advance_to_next_night(self) -> None:
        self.current_subject_id = None
        self.speech_order = []
        self.speech_cursor = 0
        self.day += 1
        self._enter_night(first=False)

    def _check_winner(self) -> None:
        if self.phase in {Phase.GAME_OVER, Phase.DEATH_SHOT}:
            return
        result = self.win_conditions.check()
        if result.winner:
            self.winner = result.winner
            self.winner_reason = result.reason
            self.phase = Phase.GAME_OVER
            self.events.append(GameEvent(self.day, "result", f"游戏结束：{result.winner} 获胜。{result.reason}"))

    def is_human_wolf_love_chain_active(self) -> bool:
        return self.relations.love_chain_type == "人狼链" and bool(self.relations.lovers)

    def non_chain_wolves_dead(self) -> bool:
        lover_ids = set(self.relations.lovers)
        for player in self.players.values():
            if player.id in lover_ids:
                continue
            if player.meta.is_wolf and player.alive:
                return False
        return True


class GameManager:
    def __init__(self) -> None:
        self._games: dict[str, WerewolfGame] = {}

    def create_game(
        self,
        player_count: int,
        seed: Optional[int] = None,
        player_names: Optional[list[str]] = None,
        roles_override: Optional[list[RoleType]] = None,
    ) -> WerewolfGame:
        game = WerewolfGame.create(
            player_count,
            player_names=player_names,
            seed=seed,
            roles_override=roles_override,
        )
        self._games[game.game_id] = game
        return game

    def get_game(self, game_id: str) -> WerewolfGame:
        return self._games[game_id]
