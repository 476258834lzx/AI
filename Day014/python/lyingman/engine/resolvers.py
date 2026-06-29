"""Rule resolvers for camps, abilities, information and win conditions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from .models import Camp, Phase, Player, ROLE_META, RoleType

if TYPE_CHECKING:
    from .game import WerewolfGame


DAY_INTERRUPT_PHASES = {
    Phase.SHERIFF_ELECTION,
    Phase.SHERIFF_SPEECH,
    Phase.SHERIFF_VOTE,
    Phase.DAY_SPEECH,
    Phase.DAY_VOTE,
}


class CampResolver:
    """Resolves dynamic camps caused by Cupid and Wild Child."""

    def __init__(self, game: "WerewolfGame") -> None:
        self.game = game

    def effective_camp(self, player_id: int, seen: Optional[set[int]] = None) -> Camp:
        seen = seen or set()
        if player_id in seen:
            return self.game.players[player_id].meta.base_camp
        seen.add(player_id)

        player = self.game.players[player_id]
        relations = self.game.relations

        if player.role == RoleType.WILD_CHILD:
            idol_id = relations.wild_child_idol_id
            if idol_id is None:
                return Camp.NEUTRAL
            idol = self.game.players[idol_id]
            if not idol.alive:
                return Camp.WOLF
            return self.effective_camp(idol_id, seen)

        if relations.love_chain_type:
            lover_ids = set(relations.lovers)
            cupid_id = relations.cupid_id
            if relations.love_chain_type == "人人链":
                if player_id in lover_ids or player_id == cupid_id:
                    return Camp.GOOD
            elif relations.love_chain_type == "人狼链":
                if player_id in lover_ids or player_id == cupid_id:
                    return Camp.THIRD_PARTY
            elif relations.love_chain_type == "狼狼链":
                if player_id in lover_ids:
                    return Camp.WOLF
                if player_id == cupid_id:
                    return Camp.GOOD

        return player.meta.base_camp

    def alive_by_camp(self, camp: Camp) -> list[Player]:
        return [player for player in self.game.alive_players() if self.effective_camp(player.id) == camp]

    def alive_wolves(self) -> list[Player]:
        return self.alive_by_camp(Camp.WOLF)

    def alive_goods(self) -> list[Player]:
        return self.alive_by_camp(Camp.GOOD)

    def alive_third_party(self) -> list[Player]:
        return self.alive_by_camp(Camp.THIRD_PARTY)

    def classify_lovers(self) -> Optional[str]:
        lovers = list(dict.fromkeys(self.game.relations.lovers.keys()))
        if len(lovers) < 2:
            return None
        p1, p2 = self.game.players[lovers[0]], self.game.players[lovers[1]]
        p1_wolf = ROLE_META[p1.role].is_wolf
        p2_wolf = ROLE_META[p2.role].is_wolf
        if p1_wolf and p2_wolf:
            return "狼狼链"
        if p1_wolf != p2_wolf:
            return "人狼链"
        return "人人链"


class AbilityResolver:
    """Resolves legal actions and private information permissions."""

    def __init__(self, game: "WerewolfGame") -> None:
        self.game = game

    def can_self_destruct(self, player_id: int) -> bool:
        player = self.game.players[player_id]
        return (
            player.alive
            and self.game.phase in DAY_INTERRUPT_PHASES
            and player.meta.can_self_destruct
            and player.role != RoleType.EVIL_KNIGHT
        )

    def night_damage_immune(self, player_id: int) -> bool:
        return self.game.players[player_id].role == RoleType.EVIL_KNIGHT

    def wolf_actor_ids(self) -> list[int]:
        alive_wolf_roles = [player for player in self.game.alive_players() if player.meta.is_wolf]
        if self.game.is_human_wolf_love_chain_active() and self.game.non_chain_wolves_dead():
            lover_ids = set(self.game.relations.lovers)
            return [player.id for player in alive_wolf_roles if player.id in lover_ids]
        dynamic_wolves = self.game.camps.alive_wolves()
        ids = {player.id for player in alive_wolf_roles}
        ids.update(player.id for player in dynamic_wolves)
        return [player.id for player in self.game.alive_players() if player.id in ids]

    def wolf_target_candidates(self) -> list[int]:
        wolf_ids = set(self.wolf_actor_ids())
        protected_lover_ids = set(self.game.relations.lovers) if self.game.is_human_wolf_love_chain_active() else set()
        candidates = []
        for player in self.game.alive_players():
            if player.id in wolf_ids or player.id in protected_lover_ids:
                continue
            if player.meta.is_wolf or self.game.camps.effective_camp(player.id) == Camp.WOLF:
                continue
            if player.role == RoleType.EVIL_KNIGHT:
                continue
            candidates.append(player.id)
        return candidates

    def action_actor(self) -> Optional[int]:
        phase = self.game.phase
        if phase == Phase.CUPID_LINK:
            return self.game.relations.cupid_id
        if phase == Phase.WILD_CHILD_IDOL:
            return self.game.relations.wild_child_id
        if phase == Phase.WOLF_CHAT:
            actors = self.game.night.wolf_actor_ids
            if 0 <= self.game.night.wolf_cursor < len(actors):
                return actors[self.game.night.wolf_cursor]
            return None
        if phase == Phase.DEATH_SHOT:
            return self.game.current_subject_id
        role_phase = {
            Phase.WOLF_BEAUTY: RoleType.WOLF_BEAUTY,
            Phase.SEER_CHECK: RoleType.PROPHET,
            Phase.WITCH_HEAL: RoleType.WITCH,
            Phase.WITCH_POISON: RoleType.WITCH,
            Phase.GUARDIAN_PROTECT: RoleType.GUARDIAN,
            Phase.FLUTIST_CHARM: RoleType.FLUTIST,
            Phase.HUNTER_CHOICE: RoleType.HUNTER,
        }
        role = role_phase.get(phase)
        if role:
            for player in self.game.alive_players():
                if player.role == role:
                    return player.id
        if phase in {Phase.DAY_SPEECH, Phase.SHERIFF_SPEECH}:
            return self.game.current_speaker_id()
        if phase in {Phase.LAST_WORDS, Phase.BADGE_TRANSFER}:
            return self.game.current_subject_id
        return None

    def target_candidates(self, player_id: Optional[int] = None) -> list[int]:
        actor_id = self.action_actor() if player_id is None else player_id
        phase = self.game.phase
        alive_ids = [player.id for player in self.game.alive_players()]
        if phase == Phase.SHERIFF_ELECTION:
            if actor_id is not None and actor_id in alive_ids:
                return [actor_id]
            return alive_ids
        if phase == Phase.SHERIFF_VOTE:
            return list(self.game.sheriff_candidate_ids)
        if phase == Phase.DAY_VOTE and actor_id is not None:
            return [pid for pid in alive_ids if pid != actor_id]
        if actor_id is None:
            return []
        if phase == Phase.CUPID_LINK:
            return [pid for pid in alive_ids if pid != actor_id]
        if phase == Phase.WILD_CHILD_IDOL:
            return [pid for pid in alive_ids if pid != actor_id]
        if phase == Phase.WOLF_CHAT:
            return self.wolf_target_candidates()
        if phase == Phase.WOLF_BEAUTY:
            return [pid for pid in alive_ids if pid != actor_id]
        if phase in {Phase.SEER_CHECK, Phase.FLUTIST_CHARM}:
            return [pid for pid in alive_ids if pid != actor_id]
        if phase == Phase.WITCH_POISON:
            if self.game.night.witch_saved:
                return []
            return [pid for pid in alive_ids if pid != actor_id]
        if phase == Phase.WITCH_HEAL:
            wolf_target_id = self.game.night.wolf_target_id
            if self.game.resources.witch_antidote_available and wolf_target_id is not None:
                if wolf_target_id == actor_id and self.game.day == 1 and self.game.player_count >= 9:
                    return []
                return [wolf_target_id]
            return []
        if phase == Phase.GUARDIAN_PROTECT:
            return [pid for pid in alive_ids if pid != self.game.resources.guardian_last_target_id]
        if phase == Phase.BADGE_TRANSFER:
            return [pid for pid in alive_ids if pid != actor_id]
        if phase == Phase.DEATH_SHOT:
            return [pid for pid in alive_ids if pid != actor_id]
        return []

    def private_message(self, player_id: Optional[int]) -> str:
        if player_id is None or player_id not in self.game.players:
            return ""
        player = self.game.players[player_id]
        parts = [f"你的身份是：{player.meta.display_name}。"]
        camp = self.game.camps.effective_camp(player_id)
        parts.append(f"你的当前有效阵营是：{camp.value}。")
        if player.meta.is_wolf:
            wolves = [p.id for p in self.game.camps.alive_wolves() if p.id != player_id]
            parts.append(f"狼人队友：{wolves or '无'}。")
        lover_id = self.game.relations.lovers.get(player_id)
        if lover_id is not None:
            lover_role = self.game.players[lover_id].meta.display_name
            parts.append(f"你的恋人是：{lover_id}，身份是：{lover_role}。")
        if player.role == RoleType.CUPID and self.game.relations.lovers:
            parts.append(f"丘比特链子：{sorted(self.game.relations.lovers)}。")
        if player.role == RoleType.WILD_CHILD:
            idol_id = self.game.relations.wild_child_idol_id
            parts.append(f"野孩子偶像：{idol_id if idol_id is not None else '未选择'}。")
        if player.role == RoleType.PROPHET and self.game.resources.seer_results:
            parts.append(f"预言家查验记录：{self.game.resources.seer_results}。")
        if player.role == RoleType.WITCH:
            parts.append(f"解药可用：{self.game.resources.witch_antidote_available}。")
            parts.append(f"毒药可用：{self.game.resources.witch_poison_available}。")
            if self.game.night.witch_saved:
                parts.append("本夜已使用解药，不能再使用毒药。")
            if self.game.resources.witch_antidote_available and self.game.night.wolf_target_id is not None:
                parts.append(f"今晚刀口：{self.game.night.wolf_target_id}。")
        if player.role == RoleType.GUARDIAN:
            parts.append("守卫全程不知道刀口。")
            parts.append(f"上次守护：{self.game.resources.guardian_last_target_id if self.game.resources.guardian_last_target_id is not None else '无'}。")
        if player.role == RoleType.KNIGHT:
            used = player_id in self.game.resources.knight_used_ids
            parts.append(f"骑士技能已使用：{used}。")
        if player.meta.can_shoot_on_death:
            used = player_id in self.game.resources.death_shot_used_ids
            parts.append(f"死亡开枪已使用：{used}。")
        return "\n".join(parts)


@dataclass(slots=True)
class WinResult:
    winner: Optional[str] = None
    reason: str = ""


class WinConditionResolver:
    def __init__(self, game: "WerewolfGame") -> None:
        self.game = game

    def check(self) -> WinResult:
        if getattr(self.game, "bomber_win_pending", False):
            return WinResult("neutral", "炸弹人引爆造成全场死亡，炸弹人获胜。")

        third = self._check_human_wolf_lovers()
        if third.winner:
            return third

        flutist = self._check_flutist()
        if flutist.winner:
            return flutist

        wolves = self.game.camps.alive_wolves()
        goods = self.game.camps.alive_goods()
        alive = self.game.alive_players()

        if not wolves:
            return WinResult("good", "所有狼人均已出局。")

        if self.game.player_count < 9:
            if not goods:
                return WinResult("wolf", "屠城达成：好人阵营全部死亡。")
        else:
            gods = [p for p in goods if p.meta.is_god]
            villagers = [p for p in goods if p.meta.is_villager]
            if not gods:
                return WinResult("wolf", "屠边达成：好人神职全部死亡。")
            if not villagers:
                return WinResult("wolf", "屠边达成：好人村民全部死亡。")

        if len(wolves) * 2 >= len(alive):
            mode = "屠城" if self.game.player_count < 9 else "屠边"
            return WinResult("wolf", f"控票快捷判定：狼人已达半数，按{mode}必然结果提前判定。")

        return WinResult()

    def _check_human_wolf_lovers(self) -> WinResult:
        if not self.game.is_human_wolf_love_chain_active():
            return WinResult()
        lover_ids = set(self.game.relations.lovers)
        cupid_id = self.game.relations.cupid_id
        if cupid_id is None:
            return WinResult()
        required = lover_ids | {cupid_id}
        if not all(self.game.players[pid].alive for pid in required):
            return WinResult()
        if not self.game.non_chain_wolves_dead():
            return WinResult()
        if len(self.game.alive_players()) <= 6:
            return WinResult("third_party", "人狼恋与丘比特三人控场，第三方获胜。")
        return WinResult()

    def _check_flutist(self) -> WinResult:
        flutists = [p for p in self.game.alive_players() if p.role == RoleType.FLUTIST]
        if not flutists:
            return WinResult()
        charmed = self.game.resources.flutist_charmed_ids
        alive_non_flutists = [p.id for p in self.game.alive_players() if p.role != RoleType.FLUTIST]
        if alive_non_flutists and all(pid in charmed for pid in alive_non_flutists):
            return WinResult("neutral", "吹笛人迷惑了所有其他存活玩家。")
        return WinResult()

