"""LangGraph游戏流程图"""
import logging
from typing import TypedDict, Optional
from collections import Counter
import random
from langgraph.graph import StateGraph, END

from .game_state import GameState, RoundPhase, NightPhase, PlayerStatus
from .referee import Referee
from .god import God
from .player_agent import PlayerAgent, HumanPlayerAgent
from .roles import RoleType, WOLF_ROLE_TYPES
from .event_system import EventType, emit
from .async_speech import AsyncSpeechManager, get_async_speech_manager
from .wolf_listener import WolfListener, WolfListenerPool, get_wolf_listener_pool
from .wolf_strategy import assign_wolf_strategy, get_day_task_prompt, get_night_role_prompt
from .emotion_skills import get_player_emotion_system

logger = logging.getLogger("game.graph")


class GameGraphState(TypedDict):
    """游戏图状态"""
    game_state: GameState
    referee: Referee
    god: God
    players: dict[int, PlayerAgent]
    current_phase: str
    current_day: int
    winner: Optional[str]
    messages: list


class WerewolfGraph:
    """狼人杀游戏LangGraph"""

    def __init__(self, player_count: int = 8):
        self.player_count = player_count
        self.graph = None

    def build(self) -> StateGraph:
        """构建游戏图"""
        workflow = StateGraph(GameGraphState)

        # 注册节点
        workflow.add_node("init_game", self.node_init_game)
        workflow.add_node("referee_judge", self.node_referee_judge)
        workflow.add_node("god_start_day", self.node_god_start_day)
        workflow.add_node("sheriff_election_check", self.node_sheriff_election_check)
        workflow.add_node("sheriff_election", self.node_sheriff_election)
        workflow.add_node("announce_deaths", self.node_announce_deaths)
        workflow.add_node("day_speech", self.node_day_speech)
        workflow.add_node("day_vote", self.node_day_vote)
        workflow.add_node("wolf_day_explode", self.node_wolf_day_explode)
        workflow.add_node("god_start_night", self.node_god_start_night)
        workflow.add_node("wolf_kill", self.node_wolf_kill)
        workflow.add_node("wolf_beauty_charm", self.node_wolf_beauty_charm)
        workflow.add_node("cupid_link", self.node_cupid_link)
        workflow.add_node("wild_child_idol", self.node_wild_child_idol)
        workflow.add_node("seer_check", self.node_seer_check)
        workflow.add_node("fox_check", self.node_fox_check)
        workflow.add_node("witch_heal", self.node_witch_heal)
        workflow.add_node("witch_poison", self.node_witch_poison)
        workflow.add_node("guardian_protect", self.node_guardian_protect)
        workflow.add_node("flutist_charm", self.node_flutist_charm)
        workflow.add_node("hunter_choice", self.node_hunter_choice)
        workflow.add_node("night_settle", self.node_night_settle)
        workflow.add_node("bear_roar_check", self.node_bear_roar_check)
        workflow.add_node("game_end", self.node_game_end)

        # 设置入口
        workflow.set_entry_point("init_game")

        # 设置边
        workflow.add_edge("init_game", "referee_judge")

        # 裁判判定后根据状态决定下一步
        workflow.add_conditional_edges(
            "referee_judge",
            self.should_continue,
            {
                "end": "game_end",
                "day": "god_start_day",
                "night": "god_start_night",
            }
        )

        # ===== 白天流程 =====
        workflow.add_edge("god_start_day", "sheriff_election_check")

        # 警长竞选条件边（只在第一天）
        workflow.add_conditional_edges(
            "sheriff_election_check",
            self.check_sheriff_election,
            {
                "election": "sheriff_election",
                "skip": "announce_deaths",
            }
        )

        # 警长竞选后宣布死亡信息
        workflow.add_edge("sheriff_election", "announce_deaths")
        workflow.add_edge("announce_deaths", "day_speech")

        # 发言后狼人自爆检查
        workflow.add_conditional_edges(
            "day_speech",
            self.check_wolf_explode_during_speech,
            {
                "explode": "wolf_day_explode",
                "continue": "day_vote",
            }
        )

        # 投票后狼人自爆检查
        workflow.add_conditional_edges(
            "day_vote",
            self.check_wolf_explode_during_vote,
            {
                "explode": "wolf_day_explode",
                "continue": "referee_judge",
            }
        )

        # ===== 夜晚流程 - 使用条件边处理所有分支 =====
        workflow.add_conditional_edges(
            "god_start_night",
            self.check_first_night_phase,
            {
                "cupid": "cupid_link",
                "wild_child": "wild_child_idol",
                "continue": "wolf_kill",
            }
        )

        # 第一晚特殊流程的条件边
        workflow.add_conditional_edges(
            "cupid_link",
            self.check_cupid_after,
            {
                "wild_child": "wild_child_idol",
                "wolf_kill": "wolf_kill",
            }
        )

        workflow.add_conditional_edges(
            "wild_child_idol",
            self.check_wild_child_after,
            {
                "wolf_kill": "wolf_kill",
            }
        )

        # 常规夜晚流程
        workflow.add_edge("wolf_kill", "wolf_beauty_charm")
        workflow.add_edge("wolf_beauty_charm", "seer_check")
        workflow.add_edge("seer_check", "fox_check")
        workflow.add_edge("fox_check", "witch_heal")
        workflow.add_edge("witch_heal", "witch_poison")
        workflow.add_edge("witch_poison", "guardian_protect")
        workflow.add_edge("guardian_protect", "flutist_charm")
        workflow.add_edge("flutist_charm", "hunter_choice")
        workflow.add_edge("hunter_choice", "night_settle")
        workflow.add_edge("night_settle", "bear_roar_check")
        workflow.add_edge("bear_roar_check", "referee_judge")

        # 狼人白天自爆后进入黑夜
        workflow.add_edge("wolf_day_explode", "god_start_night")

        workflow.add_edge("game_end", END)

        self.graph = workflow.compile()
        return self.graph

    def should_continue(self, state: GameGraphState) -> str:
        """裁判判定后决定下一步"""
        current_phase = state["current_phase"]

        # 游戏结束判定
        winner = state["referee"].check_win_condition()
        if winner:
            state["winner"] = winner
            return "end"

        # 流程控制：根据当前阶段决定下一步
        if current_phase == "night_end":
            return "day"   # 夜晚结束后进入白天
        elif current_phase == "vote_end":
            return "night"  # 投票结束后进入夜晚
        elif current_phase == "init":
            return "night"  # 初始化后进入第一晚

        # 其他情况进入白天（防止卡死）
        return "day"

    def check_first_night_phase(self, state: GameGraphState) -> str:
        """检查第一晚特殊流程"""
        if state["current_day"] == 1:
            cupid_id = self._get_neutral_role_player(state, RoleType.CUPID)
            if cupid_id is not None:
                return "cupid"
            wild_child_id = self._get_neutral_role_player(state, RoleType.WILD_CHILD)
            if wild_child_id is not None:
                return "wild_child"
        return "continue"

    def check_sheriff_election(self, state: GameGraphState) -> str:
        """检查是否进行警长竞选（仅第一天）"""
        # 使用标志位判断，避免 current_day 递增带来的混乱
        if not state["game_state"].sheriff_election_done:
            return "election"
        return "skip"

    def check_wolf_explode_during_speech(self, state: GameGraphState) -> str:
        """检查发言期间是否有狼人决定自爆（所有狼人类型都可能自爆）"""
        # 所有狼人类型都可能自爆
        for pid, player in state["game_state"].players.items():
            if player.is_alive() and player.role and player.role.role_type in WOLF_ROLE_TYPES:
                # 排除恶灵骑士（不能自爆）
                if player.role.role_type == RoleType.EVIL_KNIGHT:
                    continue
                return "explode"
        return "continue"

    def check_wolf_explode_during_vote(self, state: GameGraphState) -> str:
        """检查投票期间是否有狼人决定自爆（所有狼人类型都可能自爆）"""
        # 所有狼人类型都可能自爆
        for pid, player in state["game_state"].players.items():
            if player.is_alive() and player.role and player.role.role_type in WOLF_ROLE_TYPES:
                # 排除恶灵骑士（不能自爆）
                if player.role.role_type == RoleType.EVIL_KNIGHT:
                    continue
                return "explode"
        return "continue"

    def check_cupid_after(self, state: GameGraphState) -> str:
        """丘比特连线后检查是否需要野孩子环节（仅第一晚）"""
        # 只有第一晚才需要处理野孩子
        if not state["game_state"].sheriff_election_done:
            wild_child_id = self._get_neutral_role_player(state, RoleType.WILD_CHILD)
            if wild_child_id is not None:
                return "wild_child"
        return "wolf_kill"

    def check_wild_child_after(self, state: GameGraphState) -> str:
        """野孩子选择偶像后进入狼人刀人"""
        return "wolf_kill"

    def node_init_game(self, state: GameGraphState) -> GameGraphState:
        """初始化游戏"""
        # 如果 game_state 已经存在（main.py 已初始化），跳过初始化
        if state["game_state"] is not None:
            state["current_phase"] = "init"
            state["messages"] = ["游戏初始化完成"]
            return state

        player_names = [f"玩家{i+1}" for i in range(self.player_count)]
        game_state = state["referee"].init_game(player_names)
        state["game_state"] = game_state
        state["god"] = God(game_state)

        state["players"] = {
            i: PlayerAgent(player_id=i, player_name=player_names[i])
            for i in range(self.player_count)
        }

        for agent in state["players"].values():
            agent.set_game_state(game_state)

        state["current_day"] = 1
        state["current_phase"] = "init"
        state["messages"] = ["游戏初始化完成"]

        # 发布游戏开始事件

        return state

    def node_referee_judge(self, state: GameGraphState) -> GameGraphState:
        """裁判判定"""
        game_state = state["game_state"]

        # ===== 第三方获胜判定 =====
        # 1. 人狼链存活到最后
        if game_state.cupid_id is not None and game_state.lovers:
            if game_state.is_couple_wolf_human() and game_state.is_love_chain_alone():
                state["winner"] = "neutral"
                state["current_phase"] = "game_end"
                state["messages"].append("===== 游戏结束：第三方(人狼链)获胜 =====")
                return state

        # 2. 吹笛人迷惑所有人
        if game_state.flutist_id is not None:
            flutist = game_state.players.get(game_state.flutist_id)
            if flutist and flutist.is_alive():
                alive = game_state.get_alive_players()
                total_alive = len(alive)
                cursed_alive = [p for p in alive if game_state.is_cursed(p.id)]
                if len(cursed_alive) == total_alive and total_alive > 0:
                    state["winner"] = "neutral"
                    state["current_phase"] = "game_end"
                    state["messages"].append("===== 游戏结束：第三方(吹笛人)获胜 =====")
                    return state

        # ===== 常规胜负判定 =====
        winner = state["referee"].check_win_condition()
        if winner:
            state["winner"] = winner
            state["current_phase"] = "game_end"
            return state

        # ===== 流程控制：决定进入白天还是夜晚 =====
        # 初始化后保持init状态，让should_continue决定进入夜晚
        if state["current_phase"] == "init":
            # 不改变current_phase，保持"init"让should_continue处理
            return state

        # 夜晚结算后进入白天
        if state["current_phase"] == "night_end":
            state["current_phase"] = "day_start"
            return state

        # 白天投票后进入夜晚
        if state["current_phase"] == "vote_end":
            state["current_phase"] = "night"
            return state

        state["current_phase"] = "judge"
        return state

    def node_god_start_day(self, state: GameGraphState) -> GameGraphState:
        """上帝开启白天"""
        god = state["god"]
        game_state = state["game_state"]

        god.start_day()

        state["current_phase"] = "day_start"
        state["current_day"] = game_state.current_day
        state["messages"].append(f"第{game_state.current_day}天白天开始")

        # 发布白天开始事件

        return state

    def node_sheriff_election_check(self, state: GameGraphState) -> GameGraphState:
        """警长竞选检查节点（只是标记，实际竞选在node_sheriff_election中）"""
        state["current_phase"] = "sheriff_check"
        return state

    def node_announce_deaths(self, state: GameGraphState) -> GameGraphState:
        """宣布昨夜死亡信息（在警长竞选环节之后）"""
        game_state = state["game_state"]

        # 从上一轮（夜晚）获取死亡信息
        if game_state.round_history:
            last_round = game_state.round_history[-1]
            if last_round.deaths:
                death_names = []
                for pid in last_round.deaths:
                    player = game_state.players.get(pid)
                    if player:
                        death_names.append(player.name)
                if death_names:
                    state["messages"].append(f"昨夜死亡: {', '.join(death_names)}")
            else:
                state["messages"].append("昨夜是平安夜")
        else:
            state["messages"].append("昨夜是平安夜")

        state["current_phase"] = "announce_deaths_end"
        return state

    def node_sheriff_election(self, state: GameGraphState) -> GameGraphState:
        """警长竞选"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        god.start_new_round(RoundPhase.SHERIFF_ELECTION)

        candidates = []
        for pid, agent in players.items():
            player = game_state.players.get(pid)
            if player and player.is_alive():
                if agent.decide_sheriff_run():
                    candidates.append(pid)
                    game_state.sheriff_candidate_ids.append(pid)

        state["messages"].append(f"警长竞选: {len(candidates)}人上警")

        if candidates:
            for pid in candidates:
                agent = players[pid]
                result = agent.speak("请发表竞选发言")
                god.record_day_action(pid, result["speech"], players)

            votes = {pid: 0 for pid in candidates}
            for pid, agent in players.items():
                player = game_state.players.get(pid)
                if player and player.is_alive():
                    # 上警玩家不能参与投票
                    if pid in candidates:
                        continue
                    vote_target = agent.vote(candidates)
                    if vote_target in votes:
                        votes[vote_target] += 1

            max_votes = max(votes.values())
            winners = [pid for pid, v in votes.items() if v == max_votes]

            if len(winners) == 1:
                game_state.sheriff_id = winners[0]
                player = game_state.players[winners[0]]
                player.is_sheriff = True  # 设置警长属性，使1.5票生效
                game_state.badge_holder_id = winners[0]  # 设置警徽持有者
                state["messages"].append(f"{player.name}当选警长")

                # 警长决定发言方向
                agent = players.get(winners[0])
                if agent:
                    clockwise = agent.decide_speech_direction()
                    game_state.day_state.speech_clockwise = clockwise
                    direction = "顺时针" if clockwise else "逆时针"
                    state["messages"].append(f"警长{player.name}选择{direction}发言")

                    # 警长决定警徽流
                    badge_stream = agent.decide_badge_stream()
                    if badge_stream:
                        game_state.day_state.badge_stream_ids = badge_stream
                        stream_names = [game_state.players[pid].name for pid in badge_stream if pid in game_state.players]
                        state["messages"].append(f"警长{player.name}留下警徽流: {stream_names}")
            else:
                state["messages"].append("警长竞选平票")

        # 标记警长竞选已完成
        game_state.sheriff_election_done = True
        state["current_phase"] = "sheriff_end"
        return state

    def node_day_speech(self, state: GameGraphState) -> GameGraphState:
        """白天发言"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        god.start_new_round(RoundPhase.DAY_SPEECH)

        # 使用警长决定的发言方向
        speech_order = god.get_speech_order(clockwise=game_state.day_state.speech_clockwise)

        if not speech_order:
            state["messages"].append("【发言环节】无存活玩家发言")
            state["current_phase"] = "speech_end"
            return state

        state["messages"].append(f"【发言环节】{len(speech_order)}名存活玩家开始发言")

        # 初始化异步发言管理器
        speech_manager = get_async_speech_manager()

        # 获取狼人监听器池
        wolf_pool = get_wolf_listener_pool()
        alive_wolves = [pid for pid, p in game_state.players.items()
                       if p.is_alive() and p.role and p.role.role_type in WOLF_ROLE_TYPES]

        for idx, pid in enumerate(speech_order):
            agent = players.get(pid)
            if not agent:
                logger.warning(f"[SPEECH] 玩家 {pid} 无Agent，跳过")
                continue

            player = game_state.players.get(pid)
            if not player or not player.is_alive():
                logger.warning(f"[SPEECH] 玩家 {pid} 不存在或已死亡，跳过")
                continue

            # 为狼人启动监听器
            for wolf_id in alive_wolves:
                listener = wolf_pool.create_listener(wolf_id)
                # 同步启动监听（同步版本供graph.py使用）
                listener.start_listening_sync(pid)

            # 发言序号使用实际索引 + 1
            prompt = f"你是第{idx + 1}个发言（共{len(speech_order)}人）"

            # 人类玩家需要交互，AI玩家直接发言
            if isinstance(agent, HumanPlayerAgent):
                result = agent.speak(prompt)
            else:
                # AI玩家直接调用speak方法
                result = agent.speak(prompt)
                # 更新对话历史
                if "speech" in result:
                    agent._add_to_history("ai", result["speech"])

            # 发布发言事件
            emit(EventType.SPEECH_COMPLETE, source_id=pid, data={"content": result["speech"], "phase": "day_speech"})

            # 检查是否有狼人自爆指令
            explode_cmd = speech_manager.get_latest_explode_command()
            if explode_cmd:
                state["messages"].append(f"【紧急】狼人 {explode_cmd.wolf_id} 自爆！")
                # 停止所有狼人监听
                wolf_pool.stop_all_listeners()
                state["current_phase"] = "explode_triggered"
                return state

            # 停止监听
            for wolf_id in alive_wolves:
                listener = wolf_pool.get_listener(wolf_id)
                if listener:
                    listener.stop_listening()

            god.record_day_action(pid, result["speech"], players)
            state["messages"].append(f"【{player.name}】: {result['speech']}")

            # 发布发言事件

        state["current_phase"] = "speech_end"

        # 生成发言摘要，防止上下文过长
        llm_pool = PlayerAgent.get_llm_pool()
        summary = god.generate_speech_summary(llm_pool)
        if summary:
            state["messages"].append(f"【发言摘要】{summary.get('summary', '已生成摘要')}")

        return state

    def node_day_vote(self, state: GameGraphState) -> GameGraphState:
        """白天投票"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        god.start_new_round(RoundPhase.DAY_VOTE)

        alive = game_state.get_alive_players()
        candidates = [p.id for p in alive]

        for p in game_state.players.values():
            p.vote_count = 0

        for pid in candidates:
            agent = players.get(pid)
            if not agent:
                continue

            player = game_state.players.get(pid)
            if not player or not player.can_vote():
                continue

            vote_target = agent.vote(candidates)
            if vote_target in candidates:
                vote_count = 1.5 if player.is_sheriff else 1
                game_state.players[vote_target].vote_count += vote_count
                # 发布投票事件

        max_votes = 0
        candidates_to_eliminate = []

        for pid in candidates:
            player = game_state.players.get(pid)
            if player and player.vote_count > max_votes:
                max_votes = player.vote_count
                candidates_to_eliminate = [pid]
            elif player and player.vote_count == max_votes:
                candidates_to_eliminate.append(pid)

        if len(candidates_to_eliminate) == 1:
            eliminated = candidates_to_eliminate[0]
            player = game_state.players[eliminated]
            player.status = PlayerStatus.DEAD_DAY
            state["messages"].append(f"{player.name}被投票出局")
            god.current_round.deaths.append(eliminated)
            # 发布死亡事件
        else:
            state["messages"].append("投票平票，无人出局")

        god.add_to_history()
        state["current_phase"] = "vote_end"
        return state

    def node_wolf_day_explode(self, state: GameGraphState) -> GameGraphState:
        """狼人白天自爆（打断发言或投票环节）"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        # 检查是否有狼人决定自爆
        # 狼人自爆优先级：白狼王 > 狼王 > 狼美人 > 普通狼人
        explode_candidates = []

        for pid, player in game_state.players.items():
            if not player.is_alive():
                continue
            if not player.role:
                continue
            role_type = player.role.role_type
            # 排除恶灵骑士（不能自爆）
            if role_type == RoleType.EVIL_KNIGHT:
                continue
            # 狼人角色可以自爆
            if role_type in WOLF_ROLE_TYPES:
                explode_candidates.append((pid, player, role_type))

        if not explode_candidates:
            state["current_phase"] = "explode_end"
            return state

        # 选择自爆的狼人（白狼王优先）
        explode_candidates.sort(key=lambda x: {
            RoleType.WHITE_WOLF_KING: 0,
            RoleType.WOLF_KING: 1,
            RoleType.WOLF_BEAUTY: 2,
            RoleType.WEREWOLF: 3
        }.get(x[2], 99))

        explode_id, explode_player, explode_role = explode_candidates[0]
        agent = players.get(explode_id)

        # AI决定是否自爆
        should_explode = False
        if agent:
            try:
                decision = agent.decide_wolf_explode()
                should_explode = decision.get("explode", False)
            except Exception:
                # 默认50%概率自爆
                import random
                should_explode = random.random() < 0.3

        if not should_explode:
            state["current_phase"] = "explode_end"
            return state

        # 狼人自爆死亡
        explode_player.status = PlayerStatus.DEAD_DAY
        god.current_round.deaths.append(explode_id)
        from .roles import ROLE_DISPLAY_NAMES
        role_display_name = ROLE_DISPLAY_NAMES.get(explode_role, str(explode_role))
        state["messages"].append(f"{explode_player.name}({role_display_name})自爆死亡！")

        # 发布自爆死亡事件

        # 白狼王自爆可以带走一人
        if explode_role == RoleType.WHITE_WOLF_KING:
            alive_targets = [
                pid for pid, p in game_state.players.items()
                if p.is_alive() and pid != explode_id
            ]
            if alive_targets:
                # 让AI选择带走目标
                target_id = None
                if agent:
                    try:
                        decision = agent.decide_white_wolf_kill_target(alive_targets)
                        target_id = decision.get("target_id")
                    except Exception:
                        pass

                if target_id is None or target_id not in alive_targets:
                    import random
                    target_id = random.choice(alive_targets)

                target_player = game_state.players.get(target_id)
                if target_player:
                    target_player.status = PlayerStatus.DEAD_DAY
                    god.current_round.deaths.append(target_id)
                    state["messages"].append(f"白狼王自爆带走了{target_player.name}！")

        # 狼人自爆后直接进入夜晚
        game_state.current_day += 1  # 进入下一天
        state["current_day"] = game_state.current_day
        state["current_phase"] = "explode_to_night"

        return state

    def node_god_start_night(self, state: GameGraphState) -> GameGraphState:
        """上帝开启夜晚"""
        god = state["god"]
        game_state = state["game_state"]
        god.start_night()

        state["current_phase"] = "night"
        state["messages"].append("夜晚降临")

        # 发布夜晚开始事件

        # 狼人战术分工分配
        wolves = self._get_wolf_players(state)
        if wolves:
            self._assign_wolf_strategies(state, wolves)

        return state

    def _assign_wolf_strategies(self, state: GameGraphState, wolves: list[int]):
        """
        为狼人分配战术策略

        基于emotion_skills定义的发言风格和角色类型进行分工
        """
        game_state = state["game_state"]

        existing_assignments = {}
        strategy_log = []

        for pid in wolves:
            player = game_state.players.get(pid)
            if not player or not player.is_alive():
                continue

            # 获取玩家的发言风格（从emotion_skills）
            emotion_system = get_player_emotion_system(pid)
            speech_style = emotion_system.primary_style if emotion_system else None

            # 分配策略
            assignment = assign_wolf_strategy(
                player_id=pid,
                role_type=player.role.role_type if player.role else None,
                speech_style=speech_style,
                current_day=game_state.current_day,
                existing_assignments=existing_assignments
            )

            # 更新Player状态
            player.speech_style = speech_style
            player.speech_assignment = assignment["day_task"]
            player.night_role = assignment["night_role"]

            # 记录已分配的任务
            existing_assignments[pid] = assignment["day_task"]

            strategy_log.append(f"{player.name}({player.role.name if player.role else '?'}): {assignment['description']}")

        if strategy_log:
            state["messages"].append(f"【狼队战术分配】{'; '.join(strategy_log)}")
            logger.info(f"[WOLF_STRATEGY] 狼队分工: {strategy_log}")

    def _get_role_players(self, state: GameGraphState, role_type: RoleType) -> list[int]:
        """获取特定角色的存活玩家ID"""
        game_state = state["game_state"]
        role_players = []

        for pid, player in game_state.players.items():
            if player.is_alive() and player.role and player.role.role_type == role_type:
                role_players.append(pid)

        return role_players

    def _get_wolf_players(self, state: GameGraphState) -> list[int]:
        """获取狼人玩家ID"""
        game_state = state["game_state"]
        wolves = []

        for pid, player in game_state.players.items():
            if player.is_alive() and player.role and player.role.role_type in WOLF_ROLE_TYPES:
                wolves.append(pid)

        return wolves

    def _get_neutral_role_player(self, state: GameGraphState, role_type: RoleType) -> Optional[int]:
        """获取特定中立角色的存活玩家ID"""
        game_state = state["game_state"]
        for pid, player in game_state.players.items():
            if player.is_alive() and player.role and player.role.role_type == role_type:
                return pid
        return None

    def node_wolf_beauty_charm(self, state: GameGraphState) -> GameGraphState:
        """狼美人魅惑"""
        logger.info(f"[NODE] wolf_beauty_charm - day:{state['current_day']}")
        game_state = state["game_state"]
        players = state["players"]

        # 查找狼美人
        wolf_beauty_ids = self._get_role_players(state, RoleType.WOLF_BEAUTY)

        if not wolf_beauty_ids:
            logger.info(f"[NODE] wolf_beauty_charm - 无存活狼美人，跳过")
            state["messages"].append("无存活狼美人")
            state["current_phase"] = "wolf_beauty_end"
            return state

        wolf_beauty_id = wolf_beauty_ids[0]
        agent = players.get(wolf_beauty_id)

        if not agent:
            logger.info(f"[NODE] wolf_beauty_charm - 无AI代理，跳过")
            state["current_phase"] = "wolf_beauty_end"
            return state

        # 狼美人选择魅惑目标
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive() if pid != wolf_beauty_id]

        if alive_ids:
            import random
            charm_target = random.choice(alive_ids)
            game_state.wolf_beauty_charm_target = charm_target

            target = game_state.players.get(charm_target)
            target_name = target.name if target else f"ID:{charm_target}"
            state["messages"].append(f"狼美人魅惑了{target_name}")
            logger.info(f"[NODE] wolf_beauty_charm - 狼美人魅惑了 {target_name}")

        state["current_phase"] = "wolf_beauty_end"
        logger.info(f"[NODE] wolf_beauty_charm 完成，下一步应进入 seer_check")
        return state

    def node_cupid_link(self, state: GameGraphState) -> GameGraphState:
        """丘比特连线"""
        game_state = state["game_state"]
        players = state["players"]

        cupid_id = self._get_neutral_role_player(state, RoleType.CUPID)

        if cupid_id is None:
            state["messages"].append("无存活丘比特")
            state["current_phase"] = "cupid_end"
            return state

        # 检查是否已经连线
        if game_state.lovers:
            state["messages"].append("丘比特已连线")
            state["current_phase"] = "cupid_end"
            return state

        agent = players.get(cupid_id)
        if not agent:
            state["current_phase"] = "cupid_end"
            return state

        # 记录丘比特ID
        game_state.cupid_id = cupid_id

        # 丘比特选择情侣（排除自己）
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive() and pid != cupid_id]

        if len(alive_ids) < 2:
            state["messages"].append("存活玩家不足，丘比特无法指定情侣")
            state["current_phase"] = "cupid_end"
            return state

        result = agent.decide_cupid_link(alive_ids)
        lover1 = result.get("lover1")
        lover2 = result.get("lover2")

        if lover1 and lover2 and lover1 in alive_ids and lover2 in alive_ids:
            game_state.set_lovers(lover1, lover2)
            game_state.love_chain_type = game_state.get_love_type(lover1)

            lover1_name = game_state.players[lover1].name
            lover2_name = game_state.players[lover2].name
            state["messages"].append(f"丘比特指定{lover1_name}和{lover2_name}为情侣（{game_state.love_chain_type}）")

            # 发布情侣连线事件

        state["current_phase"] = "cupid_end"
        return state

    def node_wild_child_idol(self, state: GameGraphState) -> GameGraphState:
        """野孩子选择偶像"""
        game_state = state["game_state"]
        players = state["players"]

        wild_child_id = self._get_neutral_role_player(state, RoleType.WILD_CHILD)

        if wild_child_id is None:
            state["messages"].append("无存活野孩子")
            state["current_phase"] = "wild_child_end"
            return state

        # 记录野孩子ID
        game_state.wild_child_id = wild_child_id

        # 检查是否已经选择偶像
        if game_state.wild_child_idol is not None:
            state["messages"].append("野孩子已选择偶像")
            state["current_phase"] = "wild_child_end"
            return state

        agent = players.get(wild_child_id)
        if not agent:
            state["current_phase"] = "wild_child_end"
            return state

        # 野孩子选择偶像（排除自己）
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive() and pid != wild_child_id]

        if not alive_ids:
            state["messages"].append("存活玩家不足")
            state["current_phase"] = "wild_child_end"
            return state

        result = agent.decide_wild_child_idol(alive_ids)
        idol_id = result.get("idol")

        if idol_id and idol_id in alive_ids:
            game_state.set_wild_child_idol(idol_id)
            idol_name = game_state.players[idol_id].name
            state["messages"].append(f"野孩子选择了{idol_name}作为偶像")

            # 发布野孩子选择事件

            # 检查偶像是否已死亡（立即转换）
            if game_state.is_wild_child_converted():
                state["messages"].append(f"偶像已死亡，野孩子立即转换为狼人阵营！")

        state["current_phase"] = "wild_child_end"
        return state

    def node_fox_check(self, state: GameGraphState) -> GameGraphState:
        """狐狸查验"""
        game_state = state["game_state"]
        players = state["players"]

        fox_id = self._get_neutral_role_player(state, RoleType.FOX)

        if fox_id is None:
            state["messages"].append("无存活狐狸")
            state["current_phase"] = "fox_check_end"
            return state

        # 狐狸失去技能后不能再查验
        if game_state.fox_lost_skill:
            state["messages"].append("狐狸已失去技能")
            state["current_phase"] = "fox_check_end"
            return state

        agent = players.get(fox_id)
        if not agent:
            state["current_phase"] = "fox_check_end"
            return state

        # 狐狸查验3个相邻位置
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive()]

        result = agent.decide_fox_check(alive_ids)
        target1 = result.get("target1")
        target2 = result.get("target2")
        target3 = result.get("target3")

        # 检查是否有狼人
        has_wolf = False
        targets = [t for t in [target1, target2, target3] if t is not None]

        for tid in targets:
            target = game_state.players.get(tid)
            if target and target.role:
                if target.role.is_wolf():
                    has_wolf = True
                    break

        if has_wolf:
            game_state.fox_lost_skill = True
            game_state.fox_last_check_has_wolf = True
            state["messages"].append("狐狸查验范围内有狼人，技能失效")
        else:
            game_state.fox_lost_skill = False
            game_state.fox_last_check_has_wolf = False
            state["messages"].append("狐狸查验范围内无狼人，技能生效")

        state["current_phase"] = "fox_check_end"
        return state

    def node_flutist_charm(self, state: GameGraphState) -> GameGraphState:
        """吹笛人迷惑"""
        game_state = state["game_state"]
        players = state["players"]

        flutist_id = self._get_neutral_role_player(state, RoleType.FLUTIST)

        if flutist_id is None:
            state["messages"].append("无存活吹笛人")
            state["current_phase"] = "flutist_charm_end"
            return state

        agent = players.get(flutist_id)
        if not agent:
            state["current_phase"] = "flutist_charm_end"
            return state

        # 吹笛人选择迷惑目标
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive() if pid != flutist_id]

        result = agent.decide_flutist_charm(alive_ids)
        target1 = result.get("target1")
        target2 = result.get("target2")

        if target1:
            game_state.flutist_charmed_ids.append(target1)
        if target2:
            game_state.flutist_charmed_ids.append(target2)

        charmed_names = []
        for tid in [t for t in [target1, target2] if t]:
            if tid in game_state.players:
                charmed_names.append(game_state.players[tid].name)

        if charmed_names:
            state["messages"].append(f"吹笛人迷惑了{'和'.join(charmed_names)}")

        state["current_phase"] = "flutist_charm_end"
        return state

    def node_bear_roar_check(self, state: GameGraphState) -> GameGraphState:
        """熊咆哮检查"""
        game_state = state["game_state"]

        bear_id = self._get_neutral_role_player(state, RoleType.BEAR)

        if bear_id is None:
            state["messages"].append("无存活熊")
            state["current_phase"] = "bear_roar_end"
            return state

        # 获取熊相邻位置的玩家
        player_ids = list(game_state.players.keys())
        player_ids.sort()

        bear_index = player_ids.index(bear_id)
        n = len(player_ids)

        # 相邻位置（左右各一个）
        left_id = player_ids[(bear_index - 1) % n]
        right_id = player_ids[(bear_index + 1) % n]

        # 检查相邻位置是否有狼人存活
        has_wolf_nearby = False
        for adjacent_id in [left_id, right_id]:
            adjacent = game_state.players.get(adjacent_id)
            if adjacent and adjacent.is_alive() and adjacent.role:
                if adjacent.role.is_wolf():
                    has_wolf_nearby = True
                    break

        if has_wolf_nearby:
            game_state.bear_roared_today = True
            state["messages"].append("熊咆哮了！")
        else:
            game_state.bear_roared_today = False
            state["messages"].append("今晚平安无事")

        state["current_phase"] = "bear_roar_end"
        return state

    def node_wolf_kill(self, state: GameGraphState) -> GameGraphState:
        """狼人刀人 - 共识机制"""
        logger.info(f"[NODE] wolf_kill - day:{state['current_day']}")
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        wolves = self._get_wolf_players(state)

        if not wolves:
            state["messages"].append("无存活狼人")
            state["current_phase"] = "wolf_kill_end"
            return state

        alive = game_state.get_alive_players()
        non_wolf_targets = [p for p in alive if p.id not in wolves]

        if not non_wolf_targets:
            state["messages"].append("没有可刀的目标")
            state["current_phase"] = "wolf_kill_end"
            return state

        # 1. 狼人商讨阶段：每个狼人发言讨论
        wolf_discussions = {}
        for pid in wolves:
            agent = players.get(pid)
            player = game_state.players.get(pid)
            if not agent:
                continue
            result = agent.wolf_discuss(
                wolf_ids=wolves,
                non_wolf_targets=[p.id for p in non_wolf_targets],
                other_wolf_suggestions=game_state.wolf_discuss_proposals
            )
            wolf_discussions[pid] = result
            target_id = result.get('target_id')
            target_name = game_state.players.get(target_id).name if target_id is not None else "未选择"
            state["messages"].append(f"狼人{player.name}提议刀{target_name}")

        # 2. 统计提议，尝试达成共识
        proposals = [d['target_id'] for d in wolf_discussions.values() if d.get('target_id') is not None]

        if not proposals:
            state["messages"].append("狼人无法达成刀人共识")
            state["current_phase"] = "wolf_kill_end"
            return state

        proposal_counts = Counter(proposals)
        max_count = max(proposal_counts.values())
        top_targets = [tid for tid, cnt in proposal_counts.items() if cnt == max_count]

        # 如果有唯一最高票，达成共识
        if len(top_targets) == 1:
            game_state.wolf_consensus_target = top_targets[0]
            game_state.wolf_kill_target = top_targets[0]
            state["messages"].append(f"狼人达成共识，刀{game_state.players[top_targets[0]].name}")
        else:
            # 平票/多方案：使用多数投票结果
            game_state.wolf_kill_target = random.choice(top_targets)
            state["messages"].append(f"狼人意见不一，按多数决定刀{game_state.players[game_state.wolf_kill_target].name}")

        # 发布狼人刀人事件

        # 3. 狼人确认刀人
        for pid in wolves:
            agent = players.get(pid)
            if agent:
                agent.wolf_confirm_kill(game_state.wolf_kill_target)

        # 清理状态
        game_state.wolf_discuss_proposals.clear()
        game_state.wolf_awaiting_confirm.clear()
        game_state.wolf_consensus_target = None

        god.record_action(
            NightPhase.WOLF_KILL,
            actor_id=wolves[0] if wolves else -1,
            target_id=game_state.wolf_kill_target,
            result=f"刀了{game_state.wolf_kill_target}",
            success=True,
        )

        state["current_phase"] = "wolf_kill_end"
        return state

    def node_seer_check(self, state: GameGraphState) -> GameGraphState:
        """预言家查验"""
        logger.info(f"[NODE] seer_check - day:{state['current_day']}, phase:{state.get('current_phase')}")
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        seers = self._get_role_players(state, RoleType.PROPHET)

        if not seers:
            state["messages"].append("无存活预言家")
            state["current_phase"] = "seer_check_end"
            return state

        seer_id = seers[0]
        agent = players.get(seer_id)

        if not agent:
            state["current_phase"] = "seer_check_end"
            return state

        target = agent.decide_night_action("seer_check")

        if target:
            target_player = game_state.players.get(target)
            if target_player and target_player.role:
                if target_player.role.role_type == RoleType.EVIL_KNIGHT:
                    # 恶灵骑士：查验显示狼人，但次日反伤预言家
                    result = "狼人"
                    game_state.evil_knight_checked_by = seer_id
                    state["messages"].append(f"预言家查验了{target_player.name}: 狼人（实际为恶灵骑士，将触发反伤）")
                elif target_player.role.is_wolf():
                    result = "狼人"
                    state["messages"].append(f"预言家查验了{target_player.name}: 狼人")
                else:
                    result = "好人"
                    state["messages"].append(f"预言家查验了{target_player.name}: 好人")
            else:
                result = "好人"
                state["messages"].append(f"预言家查验了未知玩家: 好人")

            game_state.seer_check_result = {
                "target_id": target,
                "result": result,
                "seer_id": seer_id,
            }

            # 发布预言家查验事件

            god.record_action(
                NightPhase.SEER_CHECK,
                actor_id=seer_id,
                target_id=target,
                result=result,
                success=True,
            )

        state["current_phase"] = "seer_check_end"
        return state

    def node_witch_heal(self, state: GameGraphState) -> GameGraphState:
        """女巫救人"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        witches = self._get_role_players(state, RoleType.WITCH)

        if not witches:
            state["messages"].append("无存活女巫")
            return state

        witch_id = witches[0]
        agent = players.get(witch_id)

        if not agent:
            return state

        if game_state.wolf_kill_target is None:
            return state

        target = agent.decide_night_action("witch_heal")

        if target and not game_state.witch_heal_used:
            game_state.witch_heal_used = True
            game_state.revives.append(target)

            target_name = game_state.players[target].name
            state["messages"].append(f"女巫救了{target_name}")

            # 发布女巫救人事件

            god.record_action(
                NightPhase.WITCH_HEAL,
                actor_id=witch_id,
                target_id=target,
                result="救人",
                success=True,
            )

        state["current_phase"] = "witch_heal_end"
        return state

    def node_witch_poison(self, state: GameGraphState) -> GameGraphState:
        """女巫毒人"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        witches = self._get_role_players(state, RoleType.WITCH)

        if not witches:
            state["messages"].append("无存活女巫")
            state["current_phase"] = "witch_poison_end"
            return state

        witch_id = witches[0]
        agent = players.get(witch_id)

        if not agent:
            state["current_phase"] = "witch_poison_end"
            return state

        # 检查毒药是否已用
        if game_state.witch_poison_used:
            state["messages"].append("女巫毒药已用")
            state["current_phase"] = "witch_poison_end"
            return state

        # 女巫决定是否毒人
        target = agent.decide_night_action("witch_poison")

        if target:
            target_player = game_state.players.get(target)
            if target_player and target_player.role:
                if target_player.role.role_type == RoleType.EVIL_KNIGHT:
                    # 恶灵骑士反伤：女巫毒恶灵骑士，女巫自己死
                    game_state.evil_knight_poisoned_by = witch_id
                    state["messages"].append(f"女巫试图毒{target_player.name}，但被恶灵骑士反伤！")
                else:
                    game_state.witch_poison_used = True
                    target_player.is_poisoned = True
                    state["messages"].append(f"女巫毒了{target_player.name}")

                    # 发布女巫毒人事件

                    god.record_action(
                        NightPhase.WITCH_POISON,
                        actor_id=witch_id,
                        target_id=target,
                        result="毒杀",
                        success=True,
                    )

        state["current_phase"] = "witch_poison_end"
        return state

    def node_guardian_protect(self, state: GameGraphState) -> GameGraphState:
        """守卫守护"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        guardians = self._get_role_players(state, RoleType.GUARDIAN)

        if not guardians:
            state["messages"].append("无存活守卫")
            return state

        guardian_id = guardians[0]
        agent = players.get(guardian_id)

        if not agent:
            return state

        target = agent.decide_night_action("guardian_protect")

        if target:
            if game_state.guardian_last_protect != target:
                game_state.guardian_last_protect = target
                game_state.players[target].is_protected = True

                target_name = game_state.players[target].name
                state["messages"].append(f"守卫守护了{target_name}")

                # 发布守卫守护事件

                god.record_action(
                    NightPhase.GUARDIAN_PROTECT,
                    actor_id=guardian_id,
                    target_id=target,
                    result="守护",
                    success=True,
                )

        state["current_phase"] = "guardian_protect_end"
        return state

    def node_hunter_choice(self, state: GameGraphState) -> GameGraphState:
        """猎人选择标记节点

        注意：猎人实际开枪逻辑在 node_night_settle 中通过 hunter_callback 处理
        这里只标记阶段，因为猎人死亡时需要在夜晚结算时立即决定是否开枪
        """
        state["messages"].append("猎人待命")
        state["current_phase"] = "hunter_choice_end"
        return state

    def node_night_settle(self, state: GameGraphState) -> GameGraphState:
        """夜晚结算"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        def hunter_shoot_callback(hunter_id: int, candidates: list) -> Optional[int]:
            """猎人开枪回调"""
            agent = players.get(hunter_id)
            if agent:
                return agent.decide_hunter_shoot(candidates)
            return None

        # ===== 1. 处理女巫毒杀恶灵骑士反伤 =====
        if game_state.evil_knight_poisoned_by is not None:
            witch = game_state.players.get(game_state.evil_knight_poisoned_by)
            if witch and witch.is_alive():
                state["messages"].append(f"{witch.name}因毒杀恶灵骑士被反伤死亡！")

        deaths = god.night_settle(hunter_callback=hunter_shoot_callback)

        # ===== 2. 处理狼美人死亡带走魅惑目标 =====
        wolf_beauty_charm = game_state.wolf_beauty_charm_target
        if wolf_beauty_charm is not None:
            charm_target_player = game_state.players.get(wolf_beauty_charm)
            if charm_target_player and charm_target_player.is_alive():
                # 检查狼美人是否在死亡列表中
                for pid in deaths:
                    player = game_state.players.get(pid)
                    if player and player.role and player.role.role_type == RoleType.WOLF_BEAUTY:
                        deaths.append(wolf_beauty_charm)
                        state["messages"].append(f"狼美人死亡，带走了{charm_target_player.name}！")
                        break

        # ===== 3. 处理预言家查验恶灵骑士反伤（次日结算）=====
        if game_state.evil_knight_checked_by is not None:
            seer = game_state.players.get(game_state.evil_knight_checked_by)
            if seer and seer.is_alive():
                state["messages"].append(f"{seer.name}因查验恶灵骑士被反伤死亡！")
                if game_state.evil_knight_checked_by not in deaths:
                    deaths.append(game_state.evil_knight_checked_by)

        # ===== 4. 处理野孩子偶像死亡转换 =====
        if game_state.wild_child_id is not None and game_state.wild_child_idol is not None:
            if game_state.is_wild_child_converted():
                wild_child = game_state.players.get(game_state.wild_child_id)
                if wild_child and wild_child.is_alive():
                    state["messages"].append(f"野孩子的偶像死亡，野孩子转换为狼人阵营！")

        # ===== 4. 合并反伤死亡并记录 =====
        for pid in deaths:
            player = game_state.players.get(pid)
            if player:
                state["messages"].append(f"{player.name}夜间死亡")

        # ===== 5. 清理夜间状态 =====
        game_state.evil_knight_checked_by = None
        game_state.evil_knight_poisoned_by = None
        game_state.wolf_beauty_charm_target = None

        # 发布夜晚结束事件

        god.add_to_history()
        state["current_phase"] = "night_end"
        return state

    def node_game_end(self, state: GameGraphState) -> GameGraphState:
        """游戏结束"""
        winner = state.get("winner")

        if winner == "good":
            state["messages"].append("===== 游戏结束：好人胜利 =====")
        elif winner == "wolf":
            state["messages"].append("===== 游戏结束：狼人胜利 =====")
        elif winner == "neutral":
            state["messages"].append("===== 游戏结束：第三方胜利 =====")
        else:
            state["messages"].append("===== 游戏结束 =====")

        # 发布游戏结束事件

        state["current_phase"] = "game_end"
        return state

    def run(self, initial_state: GameGraphState = None) -> dict:
        """运行游戏

        Args:
            initial_state: 初始状态，如果为None则创建默认状态
        """
        if not self.graph:
            self.build()

        if initial_state is None:
            initial_state = GameGraphState(
                game_state=None,
                referee=Referee(self.player_count),
                god=None,
                players={},
                current_phase="init",
                current_day=1,
                winner=None,
                messages=[],
            )

        result = self.graph.invoke(initial_state)
        return result
