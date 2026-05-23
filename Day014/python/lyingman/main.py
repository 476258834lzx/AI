"""狼人杀游戏主入口 - 基于 LangGraph 实现"""
import os
import random
from typing import Optional

from .game_state import GameState, PlayerStatus
from .referee import Referee
from .god import God
from .graph import WerewolfGraph, GameGraphState
from .player_agent import PlayerAgent, HumanPlayerAgent
from .prompts import get_role_prompt, get_phase_prompt
from .emotion_skills import create_emotion_system, SPEECH_STYLES, STRATEGIES
from .wolf_strategy import assign_random_strategies, get_strategy_description
from .roles import RoleType, WOLF_ROLE_TYPES


class WerewolfGame:
    """狼人杀游戏主类"""

    def __init__(
        self,
        player_count: int = 8,
        mode: str = "watch",
        human_player_id: Optional[int] = None,
    ):
        self.player_count = player_count
        self.mode = mode
        self.human_player_id = human_player_id
        self.game_state: Optional[GameState] = None
        self.referee: Optional[Referee] = None
        self.god: Optional[God] = None
        self.players: dict[int, PlayerAgent] = {}
        self.human_player: Optional[HumanPlayerAgent] = None
        self.graph: Optional[WerewolfGraph] = None

    def setup_game(self):
        """设置游戏 - 使用 LangGraph"""
        self.referee = Referee(self.player_count)
        player_names = [f"玩家{i+1}" for i in range(self.player_count)]

        # 先创建所有PlayerAgent（包括人类玩家）
        for i in range(self.player_count):
            if self.mode == "play" and i == self.human_player_id:
                self.human_player = HumanPlayerAgent(player_id=i, player_name=player_names[i])
                self.players[i] = self.human_player
            else:
                styles = list(SPEECH_STYLES.keys())
                primary = random.choice(styles)
                secondary = random.choice([s for s in styles if s != primary])
                agent = PlayerAgent(player_id=i, player_name=player_names[i])
                create_emotion_system(i, primary_style=primary, secondary_style=secondary)
                self.players[i] = agent

        # 初始化游戏状态（此时才能知道角色分配）
        self.game_state = self.referee.init_game(player_names)
        self.god = God(self.game_state)

        # 检查人类玩家是否是狼人
        human_is_wolf = False
        if self.mode == "play" and self.human_player_id is not None:
            human_player = self.game_state.players.get(self.human_player_id)
            if human_player and human_player.role and human_player.role.role_type in WOLF_ROLE_TYPES:
                human_is_wolf = True

        # 如果人类玩家是狼人，为AI狼人队友分配随机策略
        wolf_strategies = {}
        if human_is_wolf:
            wolf_ids = [pid for pid, p in self.game_state.players.items()
                       if p.is_alive() and p.role and p.role.role_type in WOLF_ROLE_TYPES and pid != self.human_player_id]
            wolf_types = [self.game_state.players[pid].role.role_type if self.game_state.players[pid].role else None for pid in wolf_ids]
            wolf_strategies = assign_random_strategies(wolf_ids, wolf_types)

            # 将策略设置到Player对象
            for pid, strategy in wolf_strategies.items():
                if pid in self.game_state.players:
                    self.game_state.players[pid].speech_assignment = strategy["day_task"]
                    self.game_state.players[pid].night_role = strategy["night_role"]
                    self.game_state.players[pid].speech_style = strategy["speech_style"]

        # 设置游戏状态到所有Agent
        for agent in self.players.values():
            agent.set_game_state(self.game_state)

        # 构建 LangGraph
        self.graph = WerewolfGraph(self.player_count)
        self.graph.build()

        # 保存狼人策略信息用于显示
        self._wolf_strategies = wolf_strategies if human_is_wolf else {}
        self._human_is_wolf = human_is_wolf

    def print_welcome(self):
        """打印欢迎信息"""
        print("=" * 50)
        print("          狼人杀游戏 Werewolf")
        print("=" * 50)
        print(f"玩家数量: {self.player_count}")
        print(f"游戏模式: {'观战模式' if self.mode == 'watch' else '游玩模式'}")
        if self.mode == "play" and self.human_player:
            role = self.human_player.get_role()
            print(f"你的角色: {role}")
            # 如果是人类狼人，提示队友信息
            if role in ["狼人", "狼王", "白狼王", "狼美人", "恶灵骑士"]:
                print("\n【提示】你是狼人阵营！")
                print("你的AI队友有不同的战术分工：")
                print("  - 悍跳型：负责与神职对跳")
                print("  - 倒钩型：假装站边好人，暗中配合")
                print("  - 冲票型：负责带动投票节奏")
                print("  - 搅局型：互踩做身份，扰乱好人")
        print("=" * 50)
        print()

    def _print_wolf_team_info(self):
        """打印狼人队友分工信息"""
        if not self._wolf_strategies:
            return
        print("\n" + "=" * 50)
        print("【狼队战术分工】")
        print("=" * 50)
        for pid, strategy in self._wolf_strategies.items():
            player = self.game_state.players.get(pid)
            if player:
                desc = get_strategy_description(strategy["day_task"], strategy["night_role"])
                print(f"  {player.name}: {desc}")
        print("=" * 50)

    def print_winner(self, winner: str):
        """打印获胜方"""
        print("\n" + "=" * 50)
        if winner == "good":
            print("           游戏结束：好人胜利！")
        elif winner == "wolf":
            print("           游戏结束：狼人胜利！")
        elif winner == "neutral":
            print("           游戏结束：第三方胜利！")
        else:
            print("           游戏结束")
        print("=" * 50)

        print("\n存活玩家:")
        for p in self.game_state.players.values():
            if p.is_alive():
                print(f"  {p.name}: {p.role.name if p.role else '未知'}")

    def print_role_distribution(self):
        """打印角色分布"""
        print("\n=== 角色分配 ===")
        for p in self.game_state.players.values():
            print(f"{p.name}: {p.role.name if p.role else '未知'}")

    def run(self):
        """运行游戏 - 使用 LangGraph"""
        self.setup_game()
        self.print_welcome()

        if self.mode == "watch":
            print("\n观战模式启动...\n")
        else:
            print("\n游玩模式启动...\n")
            if self.human_player:
                role = self.human_player.get_role()
                print(f"\n你的角色是: 【{role}】")
                print(get_role_prompt(role))
                # 如果是人类狼人，显示队友分工
                if self._human_is_wolf:
                    self._print_wolf_team_info()

        # 观战模式显示所有角色，游玩模式不提前公布身份
        if self.mode == "watch":
            self.print_role_distribution()

        # 构建初始状态
        initial_state = GameGraphState(
            game_state=self.game_state,
            referee=self.referee,
            god=self.god,
            players=self.players,
            current_phase="init",
            current_day=1,
            winner=None,
            messages=[],
        )

        # 运行 LangGraph
        print("\n" + "=" * 50)
        print("游戏开始")
        print("=" * 50)

        result = self.graph.graph.invoke(initial_state)

        # 打印游戏结果
        print("\n" + "=" * 50)
        for msg in result.get("messages", []):
            print(msg)
        print("=" * 50)

        # 打印获胜方
        winner = result.get("winner")
        if winner:
            self.print_winner(winner)

        return result


def main():
    """主函数"""
    print("欢迎来到狼人杀游戏！\n")
    print("请选择游戏模式:")
    print("1. 观战模式 - 观看AI之间的对战")
    print("2. 游玩模式 - 亲自参与游戏")

    mode_choice = input("请输入选项 (1/2): ").strip()

    if mode_choice == "1":
        mode = "watch"
    elif mode_choice == "2":
        mode = "play"
    else:
        print("无效选择，默认观战模式")
        mode = "watch"

    print("\n请输入玩家数量（默认8人）:")
    try:
        count = int(input("> ").strip())
        if count < 5:
            print("玩家数量必须大于5人，默认为8人")
            count = 8
    except ValueError:
        count = 8

    # 游玩模式需要指定人类玩家ID
    human_player_id = None
    if mode == "play":
        print(f"\n请选择你的玩家编号（0-{count-1}）:")
        try:
            human_player_id = int(input("> ").strip())
            if human_player_id < 0 or human_player_id >= count:
                print(f"无效选择，默认玩家0")
                human_player_id = 0
        except ValueError:
            print("无效输入，默认玩家0")
            human_player_id = 0

    game = WerewolfGame(player_count=count, mode=mode, human_player_id=human_player_id)

    game.run()


if __name__ == "__main__":
    main()
