"""LangGraph游戏流程图"""
import logging
from typing import TypedDict, Optional
from collections import Counter
import random
from langgraph.graph import StateGraph, END

from .game_state import GameState, RoundPhase, NightPhase, PlayerStatus, GraphPhase
from .referee import Referee
from .god import God
from .player_agent import PlayerAgent, HumanPlayerAgent
from .roles import RoleType, WOLF_ROLE_TYPES
from .event_system import EventType, emit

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

        # ===== 夜间流程顺序 =====
        # 正确的夜间顺序（根据狼人杀规则）：
        # 1. 狼美人魅惑 - 魅惑目标在狼美人死亡时带走
        # 2. 预言家查验
        # 3. 狐狸查验
        # 4. 女巫救人
        # 5. 女巫毒人
        # 6. 守卫守护
        # 7. 吹笛人迷惑
        # 8. 猎人选择 - 猎人死亡时选择带走目标
        # 9. 狼人刀人 - 刀人需要等猎人选择后，因为猎人在死亡时才能开枪
        # 10. 夜晚结算 - 结算所有夜晚动作的结果
        # 11. 熊咆哮查验 - 白天宣布
        workflow.add_edge("wolf_beauty_charm", "seer_check")
        workflow.add_edge("seer_check", "fox_check")
        workflow.add_edge("fox_check", "witch_heal")
        workflow.add_edge("witch_heal", "witch_poison")
        workflow.add_edge("witch_poison", "guardian_protect")
        workflow.add_edge("guardian_protect", "flutist_charm")
        workflow.add_edge("flutist_charm", "hunter_choice")
        workflow.add_edge("hunter_choice", "wolf_kill")  # 狼人刀人移到猎人之后
        workflow.add_edge("wolf_kill", "night_settle")
        workflow.add_edge("night_settle", "bear_roar_check")
        workflow.add_edge("bear_roar_check", "referee_judge")

        # 狼人白天自爆后进入黑夜
        workflow.add_edge("wolf_day_explode", "god_start_night")

        workflow.add_edge("game_end", END)

        self.graph = workflow.compile()
        return self.graph

    def should_continue(self, state: GameGraphState) -> str:
        """裁判判定后决定下一步"""
        # 游戏结束判定（优先检查）
        winner = state["referee"].check_win_condition()
        if winner:
            state["winner"] = winner
            return "end"

        # 流程控制：基于 current_phase 决定下一步
        current_phase = state["current_phase"]

        # 夜晚结算后进入白天
        if current_phase == GraphPhase.NIGHT_END.value:
            state["current_phase"] = GraphPhase.DAY_START.value
            return "day"

        # 投票后进入夜晚
        if current_phase == GraphPhase.VOTE_END.value:
            state["current_phase"] = GraphPhase.NIGHT.value
            return "night"

        # 初始化后进入第一晚
        if current_phase == GraphPhase.INIT.value:
            state["current_phase"] = GraphPhase.NIGHT.value
            return "night"

        # 默认进入白天（防止卡死）
        state["current_phase"] = GraphPhase.DAY_START.value
        return "day"

    def check_first_night_phase(self, state: GameGraphState) -> str:
        """检查第一晚特殊流程（仅在第一晚执行）

        第一晚特殊角色（丘比特、野孩子）需要在狼人刀人之前选择他们的目标。
        使用 current_day == 1 判断是否是第一晚（刚递增完night_count后进入第一个夜晚）
        """
        # current_day=1 表示第一晚（night_count=1，刚递增完）
        # 需要特殊流程：先让丘比特/野孩子选择目标，然后进入狼人刀人
        if state["game_state"].current_day == 1:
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
        """检查发言期间是否有狼人决定自爆（所有狼人类型都可能自爆）

        Bug修复：需要询问狼人是否决定自爆，而不是无条件返回explode
        """
        game_state = state["game_state"]
        players = state["players"]

        # 遍历所有狼人，询问是否决定自爆
        for pid, player in game_state.players.items():
            if not player.is_alive():
                continue
            if not player.role:
                continue
            role_type = player.role.role_type

            # 排除恶灵骑士（不能自爆）
            if role_type == RoleType.EVIL_KNIGHT:
                continue

            # 只有狼人类型才可能自爆
            if role_type in WOLF_ROLE_TYPES:
                # 询问狼人是否决定自爆
                agent = players.get(pid)
                if agent:
                    try:
                        decision = agent.decide_wolf_explode()
                        if decision.get("explode", False):
                            return "explode"
                    except Exception as e:
                        logger.warning(f"[EXPLODE] 狼人{pid}自爆决策LLM调用失败，默认不自爆: {e}")
                        continue

        return "continue"

    def check_wolf_explode_during_vote(self, state: GameGraphState) -> str:
        """检查投票期间是否有狼人决定自爆（所有狼人类型都可能自爆）

        Bug修复：需要询问狼人是否决定自爆，而不是无条件返回explode
        """
        game_state = state["game_state"]
        players = state["players"]

        # 遍历所有狼人，询问是否决定自爆
        for pid, player in game_state.players.items():
            if not player.is_alive():
                continue
            if not player.role:
                continue
            role_type = player.role.role_type

            # 排除恶灵骑士（不能自爆）
            if role_type == RoleType.EVIL_KNIGHT:
                continue

            # 只有狼人类型才可能自爆
            if role_type in WOLF_ROLE_TYPES:
                # 询问狼人是否决定自爆
                agent = players.get(pid)
                if agent:
                    try:
                        decision = agent.decide_wolf_explode()
                        if decision.get("explode", False):
                            return "explode"
                    except Exception as e:
                        logger.warning(f"[EXPLODE] 狼人{pid}自爆决策LLM调用失败，默认不自爆: {e}")
                        continue

        return "continue"

    def check_cupid_after(self, state: GameGraphState) -> str:
        """丘比特连线后检查是否需要野孩子环节（仅第一晚）"""
        # night_count=0 表示还未进入任何夜晚
        if state["game_state"].night_count == 0:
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
            state["current_phase"] = GraphPhase.INIT.value
            state["messages"] = ["游戏初始化完成"]
            return state

        player_names = [f"玩家{i}" for i in range(self.player_count)]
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
        state["current_phase"] = GraphPhase.INIT.value
        state["messages"] = ["游戏初始化完成"]

        # 发布游戏开始事件
        emit(EventType.GAME_START, source_id=-1, data={"player_count": self.player_count})

        return state

    def node_referee_judge(self, state: GameGraphState) -> GameGraphState:
        """裁判判定"""
        game_state = state["game_state"]

        # ===== 第三方获胜判定 =====
        # 1. 人狼链存活到最后
        if game_state.cupid_id is not None and game_state.lovers:
            if game_state.is_couple_wolf_human() and game_state.is_love_chain_alone():
                state["winner"] = "neutral"
                state["current_phase"] = GraphPhase.GAME_END.value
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
                    state["current_phase"] = GraphPhase.GAME_END.value
                    state["messages"].append("===== 游戏结束：第三方(吹笛人)获胜 =====")
                    return state

        # ===== 常规胜负判定 =====
        winner = state["referee"].check_win_condition()
        if winner:
            state["winner"] = winner
            state["current_phase"] = GraphPhase.GAME_END.value
            return state

        # ===== 流程控制：决定进入白天还是夜晚 =====
        # 初始化后保持init状态，让should_continue决定进入夜晚
        if state["current_phase"] == GraphPhase.INIT.value:
            # 不改变current_phase，保持"init"让should_continue处理
            return state

        # 夜晚结算后进入白天
        if state["current_phase"] == GraphPhase.NIGHT_END.value:
            state["current_phase"] = GraphPhase.DAY_START.value
            return state

        # 白天投票后进入夜晚
        if state["current_phase"] == GraphPhase.VOTE_END.value:
            state["current_phase"] = GraphPhase.NIGHT.value
            return state

        state["current_phase"] = GraphPhase.JUDGE.value
        return state

    def node_god_start_day(self, state: GameGraphState) -> GameGraphState:
        """上帝开启白天"""
        god = state["god"]
        game_state = state["game_state"]

        god.start_day()

        state["current_phase"] = GraphPhase.DAY_START.value
        state["current_day"] = game_state.current_day
        state["messages"].append("")
        state["messages"].append("=" * 60)
        state["messages"].append(f"【第{game_state.current_day}天 - 白天开始】")
        state["messages"].append("=" * 60)

        # 发布白天开始事件
        emit(EventType.DAY_START, source_id=-1, data={"day": game_state.current_day, "alive_players": len(game_state.get_alive_players())})

        return state

    def node_sheriff_election_check(self, state: GameGraphState) -> GameGraphState:
        """警长竞选检查节点（只是标记，实际竞选在node_sheriff_election中）"""
        state["current_phase"] = GraphPhase.SHERIFF_CHECK.value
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

        state["current_phase"] = GraphPhase.ANNOUNCE_DEATHS_END.value
        return state

    def node_sheriff_election(self, state: GameGraphState) -> GameGraphState:
        """警长竞选"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        god.start_new_round(RoundPhase.SHERIFF_ELECTION)

        state["messages"].append("")
        state["messages"].append("=" * 60)
        state["messages"].append(f"【第{game_state.current_day}天 - 警长竞选环节】")
        state["messages"].append("=" * 60)

        candidates = []
        for pid, agent in players.items():
            player = game_state.players.get(pid)
            if player and player.is_alive():
                if agent.decide_sheriff_run():
                    candidates.append(pid)
                    game_state.sheriff_candidate_ids.append(pid)

        state["messages"].append(f"警长竞选: {len(candidates)}人上警")

        if candidates:
            # 竞选发言：按座号顺序发言
            candidate_names = [f"ID:{pid}" for pid in candidates]
            election_prompt = f"""【警长竞选环节】请发表竞选发言。
这是警长竞选演讲，你需要说明你想当选警长的理由和优势。
竞选玩家ID顺序: {', '.join(candidate_names)}
你是第{len(candidates)}位进行竞选发言的玩家。"""

            for idx, pid in enumerate(candidates):
                agent = players[pid]
                prompt = f"{election_prompt}\n你是第{idx + 1}位进行竞选发言的玩家。"
                result = agent.speak(prompt)
                # 清理think标签
                cleaned_speech = agent._clean_speech(result["speech"])
                god.record_day_action(pid, cleaned_speech, players)
                player = game_state.players.get(pid)
                role_name = player.role.name if player.role else "未知"
                state["messages"].append(f"【{player.name}({role_name})竞选发言】: {cleaned_speech}")

            votes = {pid: 0 for pid in candidates}

            # 警下玩家投票给上警玩家
            candidates_info = []
            for cid in candidates:
                player = game_state.players.get(cid)
                if player:
                    candidates_info.append(f"ID:{cid} {player.name}")

            sheriff_vote_prompt = f"""【警长竞选投票环节】请为上警的玩家投票。
上警玩家列表（候选人，你要投票给的人）：
{chr(10).join(candidates_info)}

重要提示：
- 以上都是上警参与警长竞选的玩家
- 请选择你认为最适合当警长的玩家
- 你的投票将决定谁当选警长
- 回复格式：请只回复数字ID，例如"3"

请选择你要投票的玩家ID："""

            for pid, agent in players.items():
                player = game_state.players.get(pid)
                if player and player.is_alive():
                    # 上警玩家不能参与投票
                    if pid in candidates:
                        continue

                    # 使用专门的警长竞选投票prompt
                    vote_target = agent.special_vote(candidates, sheriff_vote_prompt)
                    if vote_target in votes:
                        votes[vote_target] += 1
                        state["messages"].append(f"警下玩家{player.name}投给了ID:{vote_target}")

            max_votes = max(votes.values())
            winners = [pid for pid, v in votes.items() if v == max_votes]

            if len(winners) == 1:
                game_state.sheriff_id = winners[0]
                player = game_state.players[winners[0]]
                state["messages"].append(f"{player.name}当选警长")

                # 警长决定发言方向
                agent = players.get(winners[0])
                if agent:
                    clockwise = agent.decide_speech_direction()
                    game_state.day_state.speech_clockwise = clockwise
                    direction = "顺时针" if clockwise else "逆时针"
                    state["messages"].append(f"警长{player.name}选择{direction}发言")
            else:
                state["messages"].append("警长竞选平票")

        # 标记警长竞选已完成
        game_state.sheriff_election_done = True
        state["current_phase"] = GraphPhase.SHERIFF_END.value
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
            state["current_phase"] = GraphPhase.SPEECH_END.value
            return state

        state["messages"].append("")
        state["messages"].append("=" * 60)
        state["messages"].append(f"【第{game_state.current_day}天 - 白天发言环节】共{len(speech_order)}名存活玩家发言")
        state["messages"].append("=" * 60)

        # 日常发言prompt模板
        day_speech_prompt_template = """【白天自由发言环节】请分析当前局势，发表你的观点。
发言要点：
1. 分析场上玩家的发言和行为
2. 表明你的立场和怀疑对象
3. 说明你投票的理由

发言要求：
- 不要在发言开头说"我是XX"，用分析来代替
- 狼人要伪装成好人发言
- 简洁有力，分析到位"""

        for idx, pid in enumerate(speech_order):
            agent = players.get(pid)
            if not agent:
                logger.warning(f"[SPEECH] 玩家 {pid} 无Agent，跳过")
                continue

            player = game_state.players.get(pid)
            if not player or not player.is_alive():
                logger.warning(f"[SPEECH] 玩家 {pid} 不存在或已死亡，跳过")
                continue

            # 发言序号和prompt
            prompt = f"{day_speech_prompt_template}\n你是第{idx + 1}个发言（共{len(speech_order)}人）"

            # 人类玩家需要交互，AI玩家直接发言
            if isinstance(agent, HumanPlayerAgent):
                result = agent.speak(prompt)
            else:
                # AI玩家直接调用speak方法
                result = agent.speak(prompt)
                # 更新对话历史
                if "speech" in result:
                    agent._add_to_history("ai", result["speech"])

            # 清理发言中的think标签
            cleaned_speech = agent._clean_speech(result["speech"])
            god.record_day_action(pid, cleaned_speech, players)
            # 显示玩家名称和角色
            role_name = player.role.name if player.role else "未知"
            state["messages"].append(f"【{player.name}({role_name})】: {cleaned_speech}")

            # 发布发言事件
            emit(EventType.PLAYER_VOTE, source_id=pid, data={"action": "speak", "content": result["speech"], "phase": "day_speech"})

        state["current_phase"] = GraphPhase.SPEECH_END.value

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

        state["messages"].append("")
        state["messages"].append("=" * 60)
        state["messages"].append(f"【第{game_state.current_day}天 - 白天投票环节】")
        state["messages"].append("=" * 60)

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
                emit(EventType.PLAYER_VOTE, source_id=pid, target_id=vote_target, data={"action": "vote", "vote_count": vote_count})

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
            emit(EventType.PLAYER_DEATH, source_id=eliminated, data={"cause": "vote", "day": game_state.current_day})
        else:
            state["messages"].append("投票平票，无人出局")

        god.add_to_history()
        state["current_phase"] = GraphPhase.VOTE_END.value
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
            state["current_phase"] = GraphPhase.EXPLODE_END.value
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

        # AI决定是否自爆（默认不自爆，除非AI明确决策）
        should_explode = False
        if agent:
            try:
                decision = agent.decide_wolf_explode()
                should_explode = decision.get("explode", False)
            except Exception as e:
                logger.warning(f"[EXPLODE] 狼人{explode_id}自爆决策LLM调用失败，默认不自爆: {e}")

        if not should_explode:
            state["current_phase"] = GraphPhase.EXPLODE_END.value
            return state

        # 狼人自爆死亡
        explode_player.status = PlayerStatus.DEAD_DAY
        god.current_round.deaths.append(explode_id)
        from .roles import ROLE_DISPLAY_NAMES
        role_display_name = ROLE_DISPLAY_NAMES.get(explode_role, str(explode_role))
        state["messages"].append(f"【第{game_state.current_day}天-狼人自爆】{explode_player.name}({role_display_name})自爆死亡！")

        # 发布自爆死亡事件
        emit(EventType.PLAYER_DEATH, source_id=explode_id, data={"cause": "wolf_explode", "role": role_display_name})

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
                    except Exception as e:
                        logger.warning(f"[EXPLODE] 白狼王{explode_id}选择带走目标LLM调用失败，将随机选择: {e}")

                if target_id is None or target_id not in alive_targets:
                    import random
                    target_id = random.choice(alive_targets)

                target_player = game_state.players.get(target_id)
                if target_player:
                    target_player.status = PlayerStatus.DEAD_DAY
                    god.current_round.deaths.append(target_id)
                    state["messages"].append(f"【第{game_state.current_day}天-狼人自爆】白狼王自爆带走了{target_player.name}！")

        # 狼人自爆后直接进入夜晚
        game_state.current_day += 1  # 进入下一天
        state["current_day"] = game_state.current_day
        state["current_phase"] = GraphPhase.EXPLODE_TO_NIGHT.value

        return state

    def node_god_start_night(self, state: GameGraphState) -> GameGraphState:
        """上帝开启夜晚"""
        god = state["god"]
        game_state = state["game_state"]
        god.start_night()

        state["current_phase"] = GraphPhase.NIGHT.value
        state["messages"].append("")
        state["messages"].append("=" * 60)
        state["messages"].append(f"【第{game_state.current_day}天 - 夜晚降临】")
        state["messages"].append("=" * 60)

        # 发布夜晚开始事件
        emit(EventType.NIGHT_START, source_id=-1, data={"day": game_state.current_day})

        return state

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
            state["messages"].append(f"【第{game_state.current_day}晚-狼美人魅惑】无存活狼美人")
            state["current_phase"] = GraphPhase.WOLF_BEAUTY_END.value
            return state

        wolf_beauty_id = wolf_beauty_ids[0]
        agent = players.get(wolf_beauty_id)

        if not agent:
            logger.info(f"[NODE] wolf_beauty_charm - 无AI代理，跳过")
            state["current_phase"] = GraphPhase.WOLF_BEAUTY_END.value
            return state

        # 狼美人选择魅惑目标
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive() if pid != wolf_beauty_id]

        if alive_ids:
            import random
            charm_target = random.choice(alive_ids)
            game_state.wolf_beauty_charm_target = charm_target

            target = game_state.players.get(charm_target)
            target_name = target.name if target else f"ID:{charm_target}"
            state["messages"].append(f"【第{game_state.current_day}晚-狼美人魅惑】狼美人魅惑了{target_name}")
            logger.info(f"[NODE] wolf_beauty_charm - 狼美人魅惑了 {target_name}")

        state["current_phase"] = GraphPhase.WOLF_BEAUTY_END.value
        logger.info(f"[NODE] wolf_beauty_charm 完成，下一步应进入 seer_check")
        return state

    def node_cupid_link(self, state: GameGraphState) -> GameGraphState:
        """丘比特连线"""
        game_state = state["game_state"]
        players = state["players"]

        cupid_id = self._get_neutral_role_player(state, RoleType.CUPID)

        if cupid_id is None:
            state["messages"].append("无存活丘比特")
            state["current_phase"] = GraphPhase.CUPID_END.value
            return state

        # 检查是否已经连线
        if game_state.lovers:
            state["messages"].append("丘比特已连线")
            state["current_phase"] = GraphPhase.CUPID_END.value
            return state

        agent = players.get(cupid_id)
        if not agent:
            state["current_phase"] = GraphPhase.CUPID_END.value
            return state

        # 记录丘比特ID
        game_state.cupid_id = cupid_id

        # 丘比特选择情侣（排除自己）
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive() and pid != cupid_id]

        if len(alive_ids) < 2:
            state["messages"].append("存活玩家不足，丘比特无法指定情侣")
            state["current_phase"] = GraphPhase.CUPID_END.value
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
            emit(EventType.CUPID_LINK, source_id=cupid_id, target_id=lover1, data={"lover1": lover1, "lover2": lover2, "chain_type": game_state.love_chain_type})
            emit(EventType.SKILL_USED, source_id=cupid_id, data={"skill": "cupid_link"})

        state["current_phase"] = GraphPhase.CUPID_END.value
        return state

    def node_wild_child_idol(self, state: GameGraphState) -> GameGraphState:
        """野孩子选择偶像"""
        game_state = state["game_state"]
        players = state["players"]

        wild_child_id = self._get_neutral_role_player(state, RoleType.WILD_CHILD)

        if wild_child_id is None:
            state["messages"].append("无存活野孩子")
            state["current_phase"] = GraphPhase.WILD_CHILD_END.value
            return state

        # 记录野孩子ID
        game_state.wild_child_id = wild_child_id

        # 检查是否已经选择偶像
        if game_state.wild_child_idol is not None:
            state["messages"].append("野孩子已选择偶像")
            state["current_phase"] = GraphPhase.WILD_CHILD_END.value
            return state

        agent = players.get(wild_child_id)
        if not agent:
            state["current_phase"] = GraphPhase.WILD_CHILD_END.value
            return state

        # 野孩子选择偶像（排除自己）
        alive_ids = [pid for pid, p in game_state.players.items() if p.is_alive() and pid != wild_child_id]

        if not alive_ids:
            state["messages"].append("存活玩家不足")
            state["current_phase"] = GraphPhase.WILD_CHILD_END.value
            return state

        result = agent.decide_wild_child_idol(alive_ids)
        idol_id = result.get("idol")

        if idol_id and idol_id in alive_ids:
            game_state.set_wild_child_idol(idol_id)
            idol_name = game_state.players[idol_id].name
            state["messages"].append(f"野孩子选择了{idol_name}作为偶像")

            # 发布野孩子选择事件
            emit(EventType.SKILL_USED, source_id=wild_child_id, target_id=idol_id, data={"skill": "wild_child_idol"})

            # 检查偶像是否已死亡（立即转换）
            if game_state.is_wild_child_converted():
                state["messages"].append(f"偶像已死亡，野孩子立即转换为狼人阵营！")
                emit(EventType.WILD_CHILD_CONVERT, source_id=wild_child_id, data={"idol": idol_id, "immediate": True})

        state["current_phase"] = GraphPhase.WILD_CHILD_END.value
        return state

    def node_fox_check(self, state: GameGraphState) -> GameGraphState:
        """狐狸查验"""
        game_state = state["game_state"]
        players = state["players"]

        fox_id = self._get_neutral_role_player(state, RoleType.FOX)

        if fox_id is None:
            state["messages"].append(f"【第{game_state.current_day}晚-狐狸查验】无存活狐狸")
            state["current_phase"] = GraphPhase.FOX_CHECK_END.value
            return state

        # 狐狸失去技能后不能再查验
        if game_state.fox_lost_skill:
            state["messages"].append(f"【第{game_state.current_day}晚-狐狸查验】狐狸已失去技能")
            state["current_phase"] = GraphPhase.FOX_CHECK_END.value
            return state

        agent = players.get(fox_id)
        if not agent:
            state["current_phase"] = GraphPhase.FOX_CHECK_END.value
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
            state["messages"].append(f"【第{game_state.current_day}晚-狐狸查验】查验范围内有狼人，技能失效")
        else:
            game_state.fox_lost_skill = False
            game_state.fox_last_check_has_wolf = False
            state["messages"].append(f"【第{game_state.current_day}晚-狐狸查验】查验范围内无狼人，技能生效")

        state["current_phase"] = GraphPhase.FOX_CHECK_END.value
        return state

    def node_flutist_charm(self, state: GameGraphState) -> GameGraphState:
        """吹笛人迷惑"""
        game_state = state["game_state"]
        players = state["players"]

        flutist_id = self._get_neutral_role_player(state, RoleType.FLUTIST)

        if flutist_id is None:
            state["messages"].append(f"【第{game_state.current_day}晚-吹笛人迷惑】无存活吹笛人")
            state["current_phase"] = GraphPhase.FLUTIST_CHARM_END.value
            return state

        agent = players.get(flutist_id)
        if not agent:
            state["current_phase"] = GraphPhase.FLUTIST_CHARM_END.value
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
            state["messages"].append(f"【第{game_state.current_day}晚-吹笛人迷惑】迷惑了{'和'.join(charmed_names)}")

        state["current_phase"] = GraphPhase.FLUTIST_CHARM_END.value
        return state

    def node_bear_roar_check(self, state: GameGraphState) -> GameGraphState:
        """熊咆哮检查"""
        game_state = state["game_state"]

        bear_id = self._get_neutral_role_player(state, RoleType.BEAR)

        if bear_id is None:
            state["messages"].append("无存活熊")
            state["current_phase"] = GraphPhase.BEAR_ROAR_END.value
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

        state["current_phase"] = GraphPhase.BEAR_ROAR_END.value
        return state

    def node_wolf_kill(self, state: GameGraphState) -> GameGraphState:
        """狼人刀人 - 共识机制"""
        logger.info(f"[NODE] wolf_kill - day:{state['current_day']}")
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        wolves = self._get_wolf_players(state)

        if not wolves:
            state["messages"].append(f"【第{game_state.current_day}晚-狼人刀人】无存活狼人")
            state["current_phase"] = GraphPhase.WOLF_KILL_END.value
            return state

        alive = game_state.get_alive_players()
        non_wolf_targets = [p for p in alive if p.id not in wolves]

        if not non_wolf_targets:
            state["messages"].append(f"【第{game_state.current_day}晚-狼人刀人】没有可刀的目标")
            state["current_phase"] = GraphPhase.WOLF_KILL_END.value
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
            state["messages"].append(f"【第{game_state.current_day}晚-狼人刀人】狼人{player.name}提议刀{target_name}")

        # 2. 统计提议，尝试达成共识
        proposals = [d['target_id'] for d in wolf_discussions.values() if d.get('target_id') is not None]

        if not proposals:
            state["messages"].append(f"【第{game_state.current_day}晚-狼人刀人】狼人无法达成刀人共识")
            state["current_phase"] = GraphPhase.WOLF_KILL_END.value
            return state

        proposal_counts = Counter(proposals)
        max_count = max(proposal_counts.values())
        top_targets = [tid for tid, cnt in proposal_counts.items() if cnt == max_count]

        # 如果有唯一最高票，达成共识
        if len(top_targets) == 1:
            game_state.wolf_consensus_target = top_targets[0]
            game_state.wolf_kill_target = top_targets[0]
            state["messages"].append(f"【第{game_state.current_day}晚-狼人刀人】狼人达成共识，刀{game_state.players[top_targets[0]].name}")
        else:
            # 平票/多方案：使用多数投票结果
            game_state.wolf_kill_target = random.choice(top_targets)
            state["messages"].append(f"【第{game_state.current_day}晚-狼人刀人】狼人意见不一，按多数决定刀{game_state.players[game_state.wolf_kill_target].name}")

        # 发布狼人刀人事件
        emit(EventType.SKILL_USED, source_id=wolves[0], target_id=game_state.wolf_kill_target, data={"skill": "wolf_kill"})
        emit(EventType.SKILL_TARGET, source_id=-1, target_id=game_state.wolf_kill_target, data={"skill": "wolf_kill"})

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

        state["current_phase"] = GraphPhase.WOLF_KILL_END.value
        return state

    def node_seer_check(self, state: GameGraphState) -> GameGraphState:
        """预言家查验"""
        logger.info(f"[NODE] seer_check - day:{state['current_day']}, phase:{state.get('current_phase')}")
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        seers = self._get_role_players(state, RoleType.PROPHET)

        if not seers:
            state["messages"].append(f"【第{game_state.current_day}晚-预言家查验】无存活预言家")
            state["current_phase"] = GraphPhase.SEER_CHECK_END.value
            return state

        seer_id = seers[0]
        agent = players.get(seer_id)

        if not agent:
            state["current_phase"] = GraphPhase.SEER_CHECK_END.value
            return state

        target = agent.decide_night_action("seer_check")

        if target:
            target_player = game_state.players.get(target)
            if target_player and target_player.role:
                if target_player.role.role_type == RoleType.EVIL_KNIGHT:
                    # 恶灵骑士：查验显示狼人，但次日反伤预言家
                    result = "狼人"
                    game_state.evil_knight_checked_by = seer_id
                    state["messages"].append(f"【第{game_state.current_day}晚-预言家查验】查验{target_player.name}: 狼人（实际为恶灵骑士，将触发反伤）")
                elif target_player.role.is_wolf():
                    result = "狼人"
                    state["messages"].append(f"【第{game_state.current_day}晚-预言家查验】查验{target_player.name}: 狼人")
                else:
                    result = "好人"
                    state["messages"].append(f"【第{game_state.current_day}晚-预言家查验】查验{target_player.name}: 好人")
            else:
                result = "好人"
                state["messages"].append(f"【第{game_state.current_day}晚-预言家查验】查验未知玩家: 好人")

            game_state.seer_check_result = {
                "target_id": target,
                "result": result,
                "seer_id": seer_id,
            }

            # 发布预言家查验事件
            emit(EventType.SKILL_USED, source_id=seer_id, target_id=target, data={"skill": "seer_check", "result": result})

            god.record_action(
                NightPhase.SEER_CHECK,
                actor_id=seer_id,
                target_id=target,
                result=result,
                success=True,
            )

        state["current_phase"] = GraphPhase.SEER_CHECK_END.value
        return state

    def node_witch_heal(self, state: GameGraphState) -> GameGraphState:
        """女巫救人"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        witches = self._get_role_players(state, RoleType.WITCH)

        if not witches:
            state["messages"].append(f"【第{game_state.current_day}晚-女巫救人】无存活女巫")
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
            state["messages"].append(f"【第{game_state.current_day}晚-女巫救人】女巫救了{target_name}")

            # 发布女巫救人事件
            emit(EventType.SKILL_USED, source_id=witch_id, target_id=target, data={"skill": "witch_heal"})
            emit(EventType.PLAYER_REVIVE, source_id=target, data={"healer": witch_id})

            god.record_action(
                NightPhase.WITCH_HEAL,
                actor_id=witch_id,
                target_id=target,
                result="救人",
                success=True,
            )

        state["current_phase"] = GraphPhase.WITCH_HEAL_END.value
        return state

    def node_witch_poison(self, state: GameGraphState) -> GameGraphState:
        """女巫毒人"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        witches = self._get_role_players(state, RoleType.WITCH)

        if not witches:
            state["messages"].append(f"【第{game_state.current_day}晚-女巫毒人】无存活女巫")
            state["current_phase"] = GraphPhase.WITCH_POISON_END.value
            return state

        witch_id = witches[0]
        agent = players.get(witch_id)

        if not agent:
            state["current_phase"] = GraphPhase.WITCH_POISON_END.value
            return state

        # 检查毒药是否已用
        if game_state.witch_poison_used:
            state["messages"].append(f"【第{game_state.current_day}晚-女巫毒人】女巫毒药已用")
            state["current_phase"] = GraphPhase.WITCH_POISON_END.value
            return state

        # 女巫决定是否毒人
        target = agent.decide_night_action("witch_poison")

        if target:
            target_player = game_state.players.get(target)
            if target_player and target_player.role:
                if target_player.role.role_type == RoleType.EVIL_KNIGHT:
                    # 恶灵骑士反伤：女巫毒恶灵骑士，女巫自己死
                    game_state.evil_knight_poisoned_by = witch_id
                    state["messages"].append(f"【第{game_state.current_day}晚-女巫毒人】女巫试图毒{target_player.name}，但被恶灵骑士反伤！")
                else:
                    game_state.witch_poison_used = True
                    target_player.is_poisoned = True
                    state["messages"].append(f"【第{game_state.current_day}晚-女巫毒人】女巫毒了{target_player.name}")

                    # 发布女巫毒人事件
                    emit(EventType.SKILL_USED, source_id=witch_id, target_id=target, data={"skill": "witch_poison"})

                    god.record_action(
                        NightPhase.WITCH_POISON,
                        actor_id=witch_id,
                        target_id=target,
                        result="毒杀",
                        success=True,
                    )

        state["current_phase"] = GraphPhase.WITCH_POISON_END.value
        return state

    def node_guardian_protect(self, state: GameGraphState) -> GameGraphState:
        """守卫守护"""
        god = state["god"]
        game_state = state["game_state"]
        players = state["players"]

        guardians = self._get_role_players(state, RoleType.GUARDIAN)

        if not guardians:
            state["messages"].append(f"【第{game_state.current_day}晚-守卫守护】无存活守卫")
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
                state["messages"].append(f"【第{game_state.current_day}晚-守卫守护】守卫守护了{target_name}")

                # 发布守卫守护事件
                emit(EventType.SKILL_USED, source_id=guardian_id, target_id=target, data={"skill": "guardian_protect"})
                emit(EventType.SKILL_TARGET, source_id=-1, target_id=target, data={"skill": "guardian_protect", "nights": "unknown"})

                god.record_action(
                    NightPhase.GUARDIAN_PROTECT,
                    actor_id=guardian_id,
                    target_id=target,
                    result="守护",
                    success=True,
                )

        state["current_phase"] = GraphPhase.GUARDIAN_PROTECT_END.value
        return state

    def node_hunter_choice(self, state: GameGraphState) -> GameGraphState:
        """猎人选择标记节点

        注意：猎人实际开枪逻辑在 node_night_settle 中通过 hunter_callback 处理
        这里只标记阶段，因为猎人死亡时需要在夜晚结算时立即决定是否开枪
        """
        state["messages"].append(f"【第{state['game_state'].current_day}晚-猎人待命】猎人待命")
        state["current_phase"] = GraphPhase.HUNTER_CHOICE_END.value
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

        state["messages"].append("")
        state["messages"].append("=" * 60)
        state["messages"].append(f"【第{game_state.current_day}晚-夜晚结算】")
        state["messages"].append("=" * 60)

        # ===== 1. 处理女巫毒杀恶灵骑士反伤 =====
        if game_state.evil_knight_poisoned_by is not None:
            witch = game_state.players.get(game_state.evil_knight_poisoned_by)
            if witch and witch.is_alive():
                state["messages"].append(f"【夜晚结算】{witch.name}因毒杀恶灵骑士被反伤死亡！")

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
                        state["messages"].append(f"【夜晚结算】狼美人死亡，带走了{charm_target_player.name}！")
                        break

        # ===== 3. 处理预言家查验恶灵骑士反伤（次日结算）=====
        if game_state.evil_knight_checked_by is not None:
            seer = game_state.players.get(game_state.evil_knight_checked_by)
            if seer and seer.is_alive():
                state["messages"].append(f"【夜晚结算】{seer.name}因查验恶灵骑士被反伤死亡！")
                if game_state.evil_knight_checked_by not in deaths:
                    deaths.append(game_state.evil_knight_checked_by)
                    emit(EventType.EVIL_KNIGHT_RETALIATE, source_id=-1, target_id=game_state.evil_knight_checked_by, data={"cause": "seer_check"})

        # ===== 4. 处理野孩子偶像死亡转换 =====
        if game_state.wild_child_id is not None and game_state.wild_child_idol is not None:
            if game_state.is_wild_child_converted():
                wild_child = game_state.players.get(game_state.wild_child_id)
                if wild_child and wild_child.is_alive():
                    state["messages"].append(f"【夜晚结算】野孩子的偶像死亡，野孩子转换为狼人阵营！")
                    emit(EventType.WILD_CHILD_CONVERT, source_id=game_state.wild_child_id, data={"idol": game_state.wild_child_idol, "immediate": True})

        # ===== 5. 合并反伤死亡并记录 =====
        for pid in deaths:
            player = game_state.players.get(pid)
            if player:
                state["messages"].append(f"【夜晚结算】{player.name}夜间死亡")
                emit(EventType.PLAYER_DEATH, source_id=pid, data={"cause": "night", "day": game_state.current_day})

        # ===== 6. 清理夜间状态 =====
        game_state.evil_knight_checked_by = None
        game_state.evil_knight_poisoned_by = None
        game_state.wolf_beauty_charm_target = None

        # 发布夜晚结束事件
        emit(EventType.NIGHT_END, source_id=-1, data={"day": game_state.current_day, "deaths": deaths})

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
        emit(EventType.GAME_END, source_id=-1, data={"winner": winner, "total_days": state.get("current_day", 0)})

        state["current_phase"] = GraphPhase.GAME_END.value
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
