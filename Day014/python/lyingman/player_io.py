"""玩家IO模块 - 人类玩家的输入输出交互"""
import logging
from typing import Optional, Callable, Protocol
from .game_state import GameState, Player

logger = logging.getLogger(__name__)


class InputProvider(Protocol):
    """输入提供者协议"""
    def __call__(self, prompt: str) -> str:
        ...


class HumanPlayerIO:
    """人类玩家IO处理器"""

    def __init__(self, player_name: str, input_func: Optional[InputProvider] = None):
        self.player_name = player_name
        self.input_func = input_func or input

    def prompt(self, message: str) -> str:
        """显示消息并获取输入"""
        print(message)
        return self.input_func("> ")

    def confirm(self, message: str) -> bool:
        """确认选择"""
        response = self.prompt(f"{message} (y/n): ").lower().strip()
        return response in ("y", "yes", "是", "确认")

    def select_from_list(self, message: str, items: list, display_func: Callable = str) -> Optional[int]:
        """从列表中选择"""
        print(f"\n{message}")
        for i, item in enumerate(items):
            print(f"  {i}: {display_func(item)}")

        while True:
            try:
                choice = self.input_func("选择序号: ")
                idx = int(choice)
                if 0 <= idx < len(items):
                    return idx
                print("序号无效")
            except ValueError:
                print("请输入数字")

    def select_player(self, players: dict[int, Player], exclude_id: Optional[int] = None,
                      allow_none: bool = False) -> Optional[int]:
        """选择玩家"""
        print("\n可选玩家:")
        candidates = [(pid, p) for pid, p in players.items() if p.is_alive() and pid != exclude_id]

        for pid, player in candidates:
            print(f"  {pid}: {player.name}")

        if allow_none:
            print("  -1: 跳过/不使用")

        while True:
            try:
                choice = self.input_func("选择玩家ID: ")
                target_id = int(choice)
                if allow_none and target_id == -1:
                    return None
                if target_id in players and target_id != exclude_id and players[target_id].is_alive():
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def get_speech(self, prompt: str = "") -> str:
        """获取发言内容"""
        print(f"\n[{self.player_name}] 请发言：")
        if prompt:
            print(f"提示: {prompt}")
        return self.input_func("> ")

    def get_vote(self, candidates: list[int], players: dict[int, Player]) -> int:
        """获取投票选择"""
        print(f"\n[{self.player_name}] 请投票：")
        for cid in candidates:
            player = players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            try:
                choice = self.input_func("选择玩家ID: ")
                target_id = int(choice)
                if target_id in candidates:
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def get_sheriff_decision(self) -> bool:
        """获取警长竞选决策"""
        print(f"\n[{self.player_name}] 警长竞选阶段")
        while True:
            choice = self.input_func("是否参加警长竞选？(y/n): ").lower().strip()
            if choice in ("y", "yes", "是", "参加"):
                return True
            elif choice in ("n", "no", "否", "不参加"):
                return False
            print("无效输入")

    def get_night_action(self, night_phase: str, alive_players: list[Player], player_id: int) -> Optional[int]:
        """获取夜间动作"""
        print(f"\n[{self.player_name}] 夜间动作 - {night_phase}")
        print("存活玩家:")
        for p in alive_players:
            if p.id != player_id:
                print(f"  {p.id}: {p.name}")

        while True:
            choice = self.input_func("选择目标玩家ID（跳过请输入-1）: ")
            try:
                target_id = int(choice)
                if target_id == -1:
                    return None
                if any(p.id == target_id for p in alive_players if p.id != player_id):
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def get_wolf_target(self, targets: list[int], players: dict[int, Player]) -> int:
        """狼人选择刀人目标"""
        print(f"\n[{self.player_name}] 狼人夜间商讨")
        print("可刀目标:")
        for tid in targets:
            player = players.get(tid)
            if player:
                print(f"  {tid}: {player.name}")

        while True:
            try:
                choice = self.input_func("选择要提议刀的玩家ID: ")
                target_id = int(choice)
                if target_id in targets:
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def get_wolf_confirm(self, target_id: int, players: dict[int, Player]) -> bool:
        """狼人确认刀人"""
        target = players.get(target_id)
        target_name = target.name if target else f"ID:{target_id}"
        choice = self.input_func(f"狼人决定今晚刀 {target_name}，是否确认？(y/n): ").lower().strip()
        return choice in ("y", "yes", "是", "确认")

    def get_hunter_shoot(self, candidates: list[int], players: dict[int, Player]) -> Optional[int]:
        """猎人选择开枪目标"""
        print(f"\n[{self.player_name}] 你是猎人，你死亡了！")
        print("可开枪目标:")
        for cid in candidates:
            player = players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            choice = self.input_func("选择开枪目标ID（跳过请输入-1）: ")
            try:
                target_id = int(choice)
                if target_id == -1:
                    print("你选择不开枪")
                    return None
                if target_id in candidates:
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def get_cupid_lovers(self, candidates: list[int], players: dict[int, Player]) -> tuple[int, int]:
        """丘比特选择情侣"""
        print(f"\n[{self.player_name}] 你是丘比特！请选择两名玩家作为情侣。")
        print("\n可选玩家:")
        for cid in candidates:
            player = players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            try:
                choice = self.input_func("选择第一个情侣ID: ")
                lover1 = int(choice)
                if lover1 in candidates:
                    break
                print("无效选择")
            except ValueError:
                print("请输入数字")

        candidates2 = [c for c in candidates if c != lover1]
        print(f"\n可选玩家(排除第一个):")
        for cid in candidates2:
            player = players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            try:
                choice = self.input_func("选择第二个情侣ID: ")
                lover2 = int(choice)
                if lover2 in candidates2:
                    return (lover1, lover2)
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def get_wild_child_idol(self, candidates: list[int], players: dict[int, Player]) -> int:
        """野孩子选择偶像"""
        print(f"\n[{self.player_name}] 你是野孩子！请选择一名玩家作为偶像。")
        print("\n可选玩家:")
        for cid in candidates:
            player = players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            try:
                choice = self.input_func("选择偶像ID: ")
                idol = int(choice)
                if idol in candidates:
                    return idol
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def get_flutist_charm(self, candidates: list[int], players: dict[int, Player]) -> tuple[int, int]:
        """吹笛人选择迷惑目标"""
        print(f"\n[{self.player_name}] 你是吹笛人！请选择两名玩家进行迷惑。")
        print("\n可选玩家:")
        for cid in candidates:
            player = players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        selected = []
        remaining = candidates.copy()

        while len(selected) < 2:
            print(f"\n已选择: {[players.get(cid).name for cid in selected]}")
            print("可选玩家:")
            for cid in remaining:
                player = players.get(cid)
                if player:
                    print(f"  {cid}: {player.name}")

            try:
                choice = self.input_func(f"选择第{len(selected)+1}个迷惑目标ID: ")
                target = int(choice)
                if target in remaining:
                    selected.append(target)
                    remaining.remove(target)
                else:
                    print("无效选择")
            except ValueError:
                print("请输入数字")

        return (selected[0], selected[1])

    def get_fox_check(self, candidates: list[int], players: dict[int, Player]) -> tuple[int, int, int]:
        """狐狸选择查验位置"""
        print(f"\n[{self.player_name}] 你是狐狸！请选择3个位置进行查验。")
        selected = []
        remaining = candidates.copy()

        while len(selected) < 3:
            print(f"\n已选择: {[players.get(cid).name for cid in selected]}")
            print("可选玩家:")
            for cid in remaining:
                player = players.get(cid)
                if player:
                    print(f"  {cid}: {player.name}")

            try:
                choice = self.input_func(f"选择第{len(selected)+1}个查验位置ID: ")
                target = int(choice)
                if target in remaining:
                    selected.append(target)
                    remaining.remove(target)
                else:
                    print("无效选择")
            except ValueError:
                print("请输入数字")

        return (selected[0], selected[1], selected[2])
