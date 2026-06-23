"""上帝 - 负责回合管理和信息记录"""
import logging
from typing import Optional, TYPE_CHECKING
from .game_state import GameState, Round, RoundPhase, NightPhase, NightAction, PlayerStatus
if TYPE_CHECKING:
    from .player_agent import PlayerAgent

logger = logging.getLogger(__name__)


class God:
    """上帝类"""

    def __init__(self, game_state: GameState):
        self.game_state = game_state
        self.current_round: Optional[Round] = None

    def start_new_round(self, phase: RoundPhase) -> Round:
        """开启新回合"""
        self.current_round = Round(
            day=self.game_state.current_day,
            phase=phase,
            actions=[],
            deaths=[],
            healed_players=[],  # 与 Round 字段名一致
        )
        self.game_state.current_phase = phase
        return self.current_round

    def start_day(self) -> RoundPhase:
        """开启白天（不递增天数）"""
        # 白天不递增天数
        return self.start_new_round(RoundPhase.DAY_START)

    def start_night(self) -> RoundPhase:
        """开启夜晚

        逻辑：
        - 初始化时 current_day=0，night_count=0
        - 第一天白天结束后进入第一晚，night_count=1，day=1
        - 第二天白天结束后进入第二晚，night_count=2，day=2
        - 第三天白天结束后进入第三晚，night_count=3，day=3
        """
        self.game_state.night_count += 1
        self.game_state.current_day += 1
        return self.start_new_round(RoundPhase.NIGHT_START)

    def record_action(
        self,
        phase: NightPhase,
        actor_id: int,
        target_id: Optional[int] = None,
        result: Optional[str] = None,
        success: bool = False,
    ):
        """记录夜间动作"""
        if self.current_round:
            action = NightAction(
                phase=phase,
                actor_id=actor_id,
                target_id=target_id,
                result=result,
                success=success,
            )
            self.current_round.actions.append(action)
            self.game_state.night_actions.append(action)

    def record_day_action(self, speaker_id: int, content: str, players: dict = None):
        """记录白天发言并广播给所有玩家"""
        # 发言内容需要过滤think标签，防止暴露身份
        from .player_agent import PlayerAgent
        clean_content = PlayerAgent._filter_think_tags(content)

        if self.current_round:
            from .game_state import DayAction
            action = DayAction(
                phase=self.current_round.phase,
                speaker_id=speaker_id,
                content=clean_content,
            )
            self.current_round.actions.append(action)
            self.game_state.day_actions.append(action)

        # 广播发言给所有玩家的对话历史（已过滤think标签）
        if players:
            speech_record = {"player_id": speaker_id, "speech": clean_content}
            for pid, agent in players.items():
                if pid != speaker_id:
                    agent.conversation_history.append(speech_record)

    def get_night_action_result(self, phase: NightPhase) -> Optional[dict]:
        """获取某夜间阶段的动作结果"""
        for action in self.game_state.night_actions:
            if action.phase == phase:
                return {
                    "actor_id": action.actor_id,
                    "target_id": action.target_id,
                    "result": action.result,
                }
        return None

    def night_settle(self, hunter_callback=None):
        """夜晚结算

        Args:
            hunter_callback: 猎人死亡时的回调函数(hunter_id, candidates) -> target_id or None
                             用于让猎人的agent立即选择开枪目标
        """
        deaths = []

        # ===== 1. 处理预言家查验恶灵骑士反伤 =====
        seer_result = self.game_state.seer_check_result
        if seer_result:
            target_id = seer_result.get("target_id")
            target = self.game_state.players.get(target_id) if target_id else None
            if target and target.role and target.role.name == "恶灵骑士":
                # 恶灵骑士被查验，次日反伤预言家
                seer_id = seer_result.get("seer_id")
                if seer_id:
                    self.game_state.evil_knight_checked_by = seer_id
                    logger.info(f"【{target.name}】是恶灵骑士，预兆家查验后触发反伤！")

        # ===== 2. 处理女巫毒杀恶灵骑士反伤 =====
        for player in self.game_state.players.values():
            if player.is_poisoned and player.role and player.role.name == "恶灵骑士":
                # 恶灵骑士被毒，女巫死亡
                witch_id = self._find_witch_id()
                if witch_id:
                    self.game_state.evil_knight_poisoned_by = witch_id
                    logger.info(f"【{player.name}】是恶灵骑士，女巫毒杀触发反伤！")
                    if witch_id not in deaths:
                        deaths.append(witch_id)

        # ===== 3. 处理狼刀 =====
        wolf_target = self.game_state.wolf_kill_target
        if wolf_target is not None:
            target = self.game_state.players.get(wolf_target)
            if target and target.is_alive():
                # 恶灵骑士免疫狼刀
                if target.role and target.role.name == "恶灵骑士":
                    logger.info(f"【{target.name}】是恶灵骑士，免疫狼刀！")
                elif not target.is_protected:
                    deaths.append(wolf_target)

        # ===== 4. 处理女巫救人 =====
        if wolf_target in self.game_state.revives:
            if wolf_target in deaths:
                deaths.remove(wolf_target)

        # ===== 5. 处理女巫毒人 =====
        for player in self.game_state.players.values():
            if player.is_poisoned:
                # 恶灵骑士被毒已经在上一步处理
                if player.role and player.role.name == "恶灵骑士":
                    continue
                if player.id not in deaths:
                    deaths.append(player.id)

        # ===== 6. 处理恶灵骑士反伤死亡 =====
        # 如果预言家查验了恶灵骑士，预言家次日死亡
        if self.game_state.evil_knight_checked_by:
            prophet_id = self.game_state.evil_knight_checked_by
            prophet = self.game_state.players.get(prophet_id)
            if prophet and prophet.is_alive() and prophet_id not in deaths:
                deaths.append(prophet_id)
                logger.info(f"【{prophet.name}】被恶灵骑士反伤死亡！")

        # ===== 7. 处理需要立即开枪的猎人 =====
        for player_id in deaths[:]:  # 使用切片避免修改列表时出问题
            player = self.game_state.players.get(player_id)
            if player and player.role and player.role.can_shoot_on_death:
                # 猎人被女巫毒死不能开枪
                if player.is_poisoned:
                    logger.info(f"【{player.name}】被女巫毒死，无法开枪")
                else:
                    # 立即调用LLM让猎人选择开枪目标
                    logger.info(f"【{player.name}】死亡，正在决定是否开枪...")
                    if hunter_callback:
                        # 获取可开枪目标（排除自己和已死亡玩家）
                        candidates = [pid for pid, p in self.game_state.players.items()
                                    if p.is_alive() and pid != player_id]
                        target_id = hunter_callback(player_id, candidates)
                        if target_id is not None:
                            if target_id not in deaths:
                                deaths.append(target_id)
                                target = self.game_state.players.get(target_id)
                                if target:
                                    logger.info(f"【{player.name}】开枪带走了【{target.name}】")
                        else:
                            logger.info(f"【{player.name}】选择不开枪")

        # ===== 8. 执行死亡 =====
        for player_id in deaths:
            player = self.game_state.players.get(player_id)
            if player:
                player.status = PlayerStatus.DEAD_NIGHT
                self.current_round.deaths.append(player_id)

        # ===== 9. 处理情侣殉情 =====
        self._handle_couple_death(deaths)

        # ===== 10. 重置夜间状态 =====
        self.game_state.wolf_kill_target = None
        self.game_state.seer_check_result = None
        self.game_state.wolf_beauty_charm_target = None  # 重置狼美人魅惑目标
        self.game_state.hunter_shoot_target = None  # 重置猎人开枪目标
        # 注意：witch_heal_used 和 witch_poison_used 是永久消耗标志，不能重置
        self.game_state.evil_knight_checked_by = None
        self.game_state.evil_knight_poisoned_by = None
        # 清理狼人商讨状态
        self.game_state.wolf_discuss_proposals.clear()
        self.game_state.wolf_awaiting_confirm.clear()
        self.game_state.wolf_consensus_target = None
        for player in self.game_state.players.values():
            player.is_protected = False
            player.is_poisoned = False
            player.vote_count = 0

        return deaths

    def _find_witch_id(self) -> Optional[int]:
        """查找女巫ID"""
        for pid, player in self.game_state.players.items():
            if player.is_alive() and player.role and player.role.name == "女巫":
                return pid
        return None

    def get_round_summary(self) -> str:
        """获取回合摘要"""
        if not self.current_round:
            return "无回合信息"

        summary_parts = [f"第{self.game_state.current_day}天 {self.current_round.phase.value}"]

        if self.current_round.deaths:
            death_names = [
                self.game_state.players[pid].name
                for pid in self.current_round.deaths
                if pid in self.game_state.players
            ]
            summary_parts.append(f"死亡: {', '.join(death_names)}")

        if self.current_round.healed_players:
            revive_names = [
                self.game_state.players[pid].name
                for pid in self.current_round.healed_players
                if pid in self.game_state.players
            ]
            summary_parts.append(f"救人: {', '.join(revive_names)}")

        return "\n".join(summary_parts)

    def get_full_history(self) -> list[dict]:
        """获取完整历史"""
        return [
            {
                "day": r.day,
                "phase": r.phase.value,
                "deaths": r.deaths,
                "healed_players": r.healed_players,
            }
            for r in self.game_state.round_history
        ]

    def add_to_history(self):
        """将当前回合添加到历史"""
        if self.current_round:
            self.game_state.round_history.append(self.current_round)
            self.current_round = None

    def generate_speech_summary(self, llm_pool=None) -> dict:
        """生成白天发言摘要

        Args:
            llm_pool: LLM连接池，用于调用LLM生成摘要

        Returns:
            包含摘要信息的字典
        """
        if not self.current_round:
            return {}

        # 收集所有白天发言
        speeches = []
        for action in self.current_round.actions:
            if hasattr(action, 'content') and action.content:
                speaker = self.game_state.players.get(action.speaker_id)
                speaker_name = speaker.name if speaker else f"ID:{action.speaker_id}"
                speeches.append(f"【{speaker_name}】: {action.content}")

        if not speeches:
            return {}

        summary = {
            "day": self.game_state.current_day,
            "speaker_count": len(speeches),
            "key_points": [],
            "suspicions": [],
            "alliances": [],
        }

        # 如果有LLM池，调用LLM生成结构化摘要
        if llm_pool:
            prompt = f"""你是狼人杀游戏的分析师。请总结以下发言，提取关键信息：

=== 发言内容 ===
{chr(10).join(speeches)}

请按以下JSON格式返回摘要：
{{
    "key_points": ["要点1", "要点2", ...],  // 关键论点
    "suspicions": ["玩家X被质疑原因", ...],  // 疑似狼人标记
    "alliances": ["玩家X和玩家Y站边", ...],  // 站边关系
    "summary": "一句话总结本轮发言"  // 整体概述
}}

只返回JSON，不要其他内容。"""

            try:
                messages = [("system", "你是一个狼人杀游戏的分析师，擅长总结发言要点。"), ("human", prompt)]
                response = llm_pool.invoke(messages)
                if response.success and response.content:
                    import json
                    import re
                    # 提取JSON
                    json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
                    if json_match:
                        llm_summary = json.loads(json_match.group())
                        summary.update(llm_summary)
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(f"LLM生成摘要失败: {e}")

        # 存储到当前回合
        self.current_round.speech_summary = summary
        return summary

    def get_speech_order(self, clockwise: Optional[bool] = None) -> list[int]:
        """获取发言顺序（按座标顺时针/逆时针发言）

        狼人杀规则：
        - 无警长：从1号位开始发言
        - 有警长：警长决定发言方向，警长最后发言（归票总结）

        Args:
            clockwise: True=顺时针, False=逆时针, None=随机决定

        Returns:
            玩家ID列表，按发言顺序排列（警长在最后）
        """
        alive_players = self.game_state.get_alive_players()

        if not alive_players:
            return []

        # 按ID排序获取所有存活玩家（模拟座标顺序）
        sorted_players = sorted(alive_players, key=lambda p: p.id)

        # 如果没有指定方向，随机决定
        if clockwise is None:
            import random
            clockwise = random.choice([True, False])

        sheriff = self.game_state.sheriff_id
        if sheriff is not None and any(p.id == sheriff for p in alive_players):
            # 有警长：警长最后发言（归票总结）
            # 找到警长在座标中的位置
            sheriff_index = next(i for i, p in enumerate(sorted_players) if p.id == sheriff)

            # 计算发言顺序：警长后第一个人开始，警长最后
            n = len(sorted_players)
            order = []

            # 先收集所有人的ID（按发言顺序）
            for i in range(1, n):  # 从1开始，跳过警长自己
                if clockwise:
                    idx = (sheriff_index + i) % n
                else:
                    idx = (sheriff_index - i) % n
                order.append(sorted_players[idx].id)

            # 警长最后发言
            order.append(sheriff)
        else:
            # 无警长：从1号位开始发言
            sorted_ids = [p.id for p in sorted_players]
            if clockwise:
                order = sorted_ids
            else:
                order = list(reversed(sorted_ids))

        return order

    def _handle_couple_death(self, deaths: list[int]):
        """处理情侣殉情（只有存在情侣时才执行）"""
        if not self.game_state.lovers:
            return

        new_deaths = []
        for dead_id in deaths:
            lover_id = self.game_state.get_lover(dead_id)
            if lover_id is not None:
                lover = self.game_state.players.get(lover_id)
                if lover and lover.is_alive() and lover_id not in deaths and lover_id not in new_deaths:
                    new_deaths.append(lover_id)
                    lover.status = PlayerStatus.DEAD_NIGHT
                    if self.current_round:
                        self.current_round.deaths.append(lover_id)
                    logger.info(f"【{lover.name}】因情侣殉情死亡")

        deaths.extend(new_deaths)

    def get_night_action_order(self) -> list[tuple[NightPhase, Optional[str]]]:
        """获取夜间动作顺序和对应角色"""
        return [
            (NightPhase.WOLF_DISCUSS, "狼人"),      # 狼人先商讨
            (NightPhase.WOLF_KILL, "狼人"),          # 达成共识后刀人
            (NightPhase.SEER_CHECK, "预言家"),
            (NightPhase.WITCH_HEAL, "女巫"),
            (NightPhase.WITCH_POISON, "女巫"),
            (NightPhase.GUARDIAN_PROTECT, "守卫"),
            (NightPhase.HUNTER_CHOICE, "猎人"),
        ]

    def notify_player(self, player_id: int, message: str):
        """通知玩家信息（由外部消息系统实现）"""
        # 实际实现需要消息队列或事件系统
        pass

    def get_player_info(self, player_id: int, hide_role: bool = True) -> dict:
        """获取玩家可见信息"""
        player = self.game_state.players.get(player_id)
        if not player:
            return {}

        info = player.to_dict(hide_role=hide_role)
        return info