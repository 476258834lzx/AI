"""玩家Agent - 支持vllm/ollama/sglang多种后端"""
import json
import time
import re
import asyncio
import logging
from typing import Optional, Callable, Any, Union

from .game_state import GameState, Player
from .roles import RoleType
from .tools import get_available_tools
from .emotion_skills import get_player_emotion_system, create_emotion_system
from .config import get_llm_config, LLMProvider
from .llm_pool import get_llm_pool, LLMResponse, LLMRequest, LLMPool
from .player_strategies import get_role_strategy, is_wolf_role

logger = logging.getLogger("game.player_agent")


# LLM调用配置
LLM_TIMEOUT = 30  # 超时时间（秒）
LLM_MAX_RETRIES = 3  # 最大重试次数
LLM_RETRY_DELAY = 2  # 重试间隔（秒）
MAX_CONVERSATION_HISTORY = 50  # 对话历史最大条数
MAX_PROMPT_LENGTH = 500  # prompt最大长度
MAX_PLAYER_NAME_LENGTH = 50  # 玩家名称最大长度


class PlayerAgent:
    """玩家Agent - 使用共享LLM连接池"""

    _llm_pool = None  # 类级别的LLM池（所有实例共享）

    @classmethod
    def get_llm_pool(cls):
        """获取共享的LLM连接池"""
        if cls._llm_pool is None:
            cls._llm_pool = get_llm_pool(pool_size=3, max_concurrent_per_client=5)
        return cls._llm_pool

    @classmethod
    async def parallel_speak(
        cls,
        players: list["PlayerAgent"],
        prompt: str = "",
    ) -> dict[int, str]:
        """并行发言（异步 + 流式输出）"""
        if not players:
            return {}

        speeches = {}

        async def speak_one(player):
            messages = player.get_speak_messages(prompt)
            chunks = []

            loop = asyncio.get_event_loop()
            pool = cls.get_llm_pool()

            def sync_stream():
                for chunk in pool.stream(messages):
                    chunks.append(chunk)
                    print(chunk, end="", flush=True)
                print()

            await loop.run_in_executor(None, sync_stream)

            speech = "".join(chunks)
            speech = player.emotion_system.generate_speech_with_emotion(speech)
            player._add_to_history("ai", speech)
            return player.player_id, speech

        tasks = [speak_one(p) for p in players]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                logger.error(f"并行发言失败: {result}")
            else:
                pid, speech = result
                speeches[pid] = speech

        return speeches

    @classmethod
    def parallel_speak_sync(
        cls,
        players: list["PlayerAgent"],
        prompt: str = "",
    ) -> dict[int, str]:
        """并行发言（同步版本 + 流式输出）"""
        if not players:
            return {}

        speeches = {}
        pool = cls.get_llm_pool()

        for player in players:
            messages = player.get_speak_messages(prompt)
            chunks = []

            try:
                for chunk in pool.stream(messages):
                    chunks.append(chunk)
                    # 打印时过滤think标签内容
                    safe_chunk = cls._filter_think_tags(chunk)
                    print(safe_chunk, end="", flush=True)
                print()

                speech = "".join(chunks)
                speech = player.emotion_system.generate_speech_with_emotion(speech)
                speeches[player.player_id] = speech
                player._add_to_history("ai", speech)
            except Exception as e:
                logger.error(f"并行发言失败 player={player.player_id}: {e}")
                speeches[player.player_id] = f"[推理失败: {e}]"

        return speeches

    def __init__(
        self,
        player_id: int,
        player_name: str,
        model: str = None,
    ):
        self.player_id = player_id
        self.player_name = player_name
        self.conversation_history = []
        self.game_state: Optional[GameState] = None
        self.emotion_system = create_emotion_system(
            player_id,
            primary_style="rational",
        )

        # 不再独立初始化LLM，使用共享池
        self._llm_config = get_llm_config()

    def set_game_state(self, game_state: GameState):
        """设置游戏状态"""
        self.game_state = game_state

    def get_role(self) -> Optional[str]:
        """获取自己的角色"""
        if self.game_state:
            player = self.game_state.players.get(self.player_id)
            if player and player.role:
                return player.role.name
        return None

    def get_available_tools(self) -> list:
        """获取可用工具"""
        if self.game_state:
            player = self.game_state.players.get(self.player_id)
            if player and player.role and player.role.role_type:
                return get_available_tools(player.role.role_type)
        return []

    def _get_role_strategy(self, role: str) -> str:
        """获取角色专属策略提示（委托给player_strategies模块）"""
        return get_role_strategy(role)

    def get_system_prompt(self) -> str:
        """生成系统提示"""
        from .referee import get_role_description_summary, get_game_config_summary, ROLE_CONFIGS

        role = self.get_role()
        role_desc = ""
        role_strategy = ""

        if role:
            role_desc = f"你的角色是【{role}】，这是你的秘密，绝对不要在发言中暴露！"
            role_strategy = self._get_role_strategy(role)

        # 获取本局阵容配置
        config_info = ""
        if self.game_state and self.game_state.players:
            player_count = len(self.game_state.players)
            if player_count in ROLE_CONFIGS:
                config = ROLE_CONFIGS[player_count]
                config_info = get_game_config_summary(player_count, config)

        return f"""你是狼人杀游戏中的一名玩家。

{role_desc}

你的任务是：
1. 根据当前游戏状态和你的角色做出最佳决策
2. 使用合适的技能（如果你是神职或狼人）
3. 在发言环节发表符合角色和策略的发言

【关键规则】身份隐藏：
- 【禁止】发言开头说"我是XX"，除了预言家报查验外
- 【禁止】直接说"我是好人"或"我是狼"
- 狼人必须伪装成好人发言，绝不能说自己是狼
- 好人通过分析他人发言来判断身份，不要主动跳身份
- 只有在被质疑、被投票时才考虑跳身份自证

{role_strategy}

游戏规则：
- 狼人阵营：消灭所有好人
- 好人阵营：找出并消灭所有狼人
- 中立阵营：根据角色技能达成特定胜利条件
- 每个人可以投票、发言
- 神职有特殊技能

{get_role_description_summary()}
{config_info}

发言时请注意：
- 【重要】不要在发言开头说身份，用分析来代替
- 发言要像你真正身份的人，狼人要模仿好人发言
- 适当使用情绪技巧增加感染力
- 考虑战术配合
- 狼人可以使用悍跳（跳神职）或潜水策略

{self.emotion_system.get_speech_prompt({})}"""

    def get_speech_system_prompt(self) -> str:
        """精简版系统提示（用于发言环节，避免token超限）"""
        role = self.get_role()
        role_desc = f"【{role}】" if role else ""

        return f"""你是狼人杀游戏玩家{self.player_id}。

你的秘密身份：{role_desc}
{self.emotion_system.get_speech_prompt({})}

发言要求：
- 不要开头说"我是XX"
- 狼人必须伪装好人发言
- 简洁有力，50字以内
- 符合当前局势"""



    def get_current_context(self) -> str:
        """获取当前游戏上下文（精简版）"""
        if not self.game_state:
            return "游戏未开始"

        alive_players = self.game_state.get_alive_players()
        player = self.game_state.players.get(self.player_id)

        # 精简格式：只显示ID和存活状态
        player_info = " ".join([f"ID:{p.id}" for p in alive_players])

        return f"""【第{self.game_state.current_day}天】
存活玩家({len(alive_players)}人): {player_info}
你是ID:{self.player_id}{f" 【{player.role.name}】" if player and player.role else ""}"""

    def get_recent_speeches(self, max_count: int = 10, use_summary: bool = True) -> str:
        """获取本轮其他玩家的发言（用于上下文感知）

        Args:
            max_count: 最大获取发言数量
            use_summary: 是否优先使用摘要（减少token消耗）
        """
        if not self.game_state:
            return ""

        # 优先使用摘要模式
        if use_summary:
            summary = self.get_speech_summary()
            if summary:
                return self._format_summary_as_context(summary)

        speeches = []
        # 从 day_actions 获取本轮发言
        for action in self.game_state.day_actions[-max_count:]:
            if action.speaker_id != self.player_id:
                speaker = self.game_state.players.get(action.speaker_id)
                speaker_name = speaker.name if speaker else f"ID:{action.speaker_id}"
                speeches.append(f"【{speaker_name}】: {action.content}")

        if speeches:
            return "\n=== 本轮其他玩家发言 ===\n" + "\n".join(speeches)
        return ""

    def get_speech_summary(self, days_back: int = 1) -> Optional[dict]:
        """获取最近的发言摘要

        Args:
            days_back: 往前取多少天的摘要，默认1

        Returns:
            摘要字典，如果不存在返回None
        """
        if not self.game_state:
            return None

        summaries = []
        for round_info in reversed(self.game_state.round_history[-days_back * 3:]):
            if round_info.speech_summary:
                summaries.append(round_info.speech_summary)
                if len(summaries) >= days_back:
                    break

        if summaries:
            return summaries[0] if len(summaries) == 1 else summaries
        return None

    def _format_summary_as_context(self, summary: Union[dict, list]) -> str:
        """将摘要格式化为上下文字符串

        Args:
            summary: 单个摘要dict或摘要列表

        Returns:
            格式化的上下文字符串
        """
        if isinstance(summary, list):
            parts = []
            for s in summary:
                parts.append(self._format_single_summary(s))
            return "\n=== 近期发言摘要 ===\n" + "\n".join(parts)
        else:
            return "\n=== 本轮发言摘要 ===\n" + self._format_single_summary(summary)

    def _format_single_summary(self, summary: dict) -> str:
        """格式化单个摘要为字符串"""
        lines = [f"【第{summary.get('day', '?')}天发言】"]

        if summary.get('summary'):
            lines.append(f"概述: {summary['summary']}")

        if summary.get('key_points'):
            lines.append("要点: " + "；".join(summary['key_points'][:3]))

        if summary.get('suspicions'):
            lines.append("质疑: " + "；".join(summary['suspicions'][:2]))

        if summary.get('alliances'):
            lines.append("站边: " + "；".join(summary['alliances'][:2]))

        return "\n".join(lines)

    def get_conversation_history_str(self, max_count: int = 10) -> str:
        """获取对话历史字符串"""
        if not self.conversation_history:
            return ""

        # 只取最近的历史
        recent = self.conversation_history[-max_count:]
        lines = []
        for item in recent:
            role = item.get("role", "user")
            content = item.get("content", "")
            if role == "ai":
                lines.append(f"【你之前的发言】: {content}")
            else:
                lines.append(f"【其他玩家发言】: {content}")

        if lines:
            return "\n=== 你的发言历史 ===\n" + "\n".join(lines)
        return ""

    def act(self, action_type: str, **kwargs) -> dict:
        """
        执行动作

        Args:
            action_type: 动作类型 (speak, vote, skill, etc.)
            **kwargs: 其他参数

        Returns:
            动作结果
        """
        if action_type == "speak":
            return self.speak(kwargs.get("prompt", ""))
        elif action_type == "vote":
            return self.vote(kwargs.get("candidates", []))
        elif action_type == "skill":
            return self.use_skill(kwargs.get("skill_name", ""), kwargs.get("target_id", None))
        else:
            return {"error": f"未知动作类型: {action_type}"}

    def speak(self, prompt: str = "") -> dict:
        """发言（同步，使用共享LLM池 + 流式输出）"""
        sanitized_prompt = self._sanitize_input(prompt, MAX_PROMPT_LENGTH)

        # 使用完整系统提示
        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
        ]

        # 添加本轮其他玩家的发言
        recent_speeches = self.get_recent_speeches(max_count=10)
        if recent_speeches:
            messages.append(("human", recent_speeches))

        # 添加对话历史
        history_str = self.get_conversation_history_str(max_count=5)
        if history_str:
            messages.append(("human", history_str))

        if sanitized_prompt:
            messages.append(("human", sanitized_prompt))

        messages.append(("human", "请发表你的发言："))

        # 流式收集响应
        speech = self._stream_invoke(messages)

        # 更新对话历史
        self._add_to_history("human", sanitized_prompt or "")
        self._add_to_history("ai", speech)

        return {
            "player_id": self.player_id,
            "speech": speech,
        }

    def _stream_invoke(self, messages: list) -> str:
        """流式调用LLM并收集完整响应"""
        pool = self.get_llm_pool()
        chunks = []
        full_output = []  # 用于收集完整输出（不过滤think）

        try:
            for chunk in pool.stream(messages):
                chunks.append(chunk)
                full_output.append(chunk)
                # 打印时过滤think标签内容
                safe_chunk = self._filter_think_tags(chunk)
                print(safe_chunk, end="", flush=True)
            print()  # 换行
        except Exception as e:
            logger.error(f"流式调用失败: {e}")
            return f"LLM调用失败: {e}"

        speech = "".join(chunks)
        # 应用情绪调整（会自动清理think标签）
        speech = self.emotion_system.generate_speech_with_emotion(speech)
        return speech

    @staticmethod
    def _filter_think_tags(text: str) -> str:
        """过滤think标签内容，用于流式打印时隐藏思考过程"""
        import re
        # 替换think标签内容为提示
        text = re.sub(r'<think>.*?</think>', '[思考中...]', text, flags=re.DOTALL)
        return text

    def _clean_speech(self, speech: str) -> str:
        """清理发言内容，移除think标签（实例方法，供graph调用）"""
        return self._filter_think_tags(speech)

    async def a_speak(self, prompt: str = "") -> dict:
        """异步发言（使用共享LLM池 + 流式输出）"""
        sanitized_prompt = self._sanitize_input(prompt, MAX_PROMPT_LENGTH)

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
        ]

        recent_speeches = self.get_recent_speeches(max_count=10)
        if recent_speeches:
            messages.append(("human", recent_speeches))

        history_str = self.get_conversation_history_str(max_count=5)
        if history_str:
            messages.append(("human", history_str))

        if sanitized_prompt:
            messages.append(("human", sanitized_prompt))

        messages.append(("human", "请发表你的发言："))

        # 异步流式收集
        speech = await self._async_stream_invoke(messages)

        self._add_to_history("human", sanitized_prompt or "")
        self._add_to_history("ai", speech)

        return {
            "player_id": self.player_id,
            "speech": speech,
        }

    async def _async_stream_invoke(self, messages: list) -> str:
        """异步流式调用LLM"""
        loop = asyncio.get_event_loop()
        chunks = []

        def sync_stream():
            pool = self.get_llm_pool()
            for chunk in pool.stream(messages):
                # 流式输出时过滤think标签
                safe_chunk = self._filter_think_tags(chunk)
                chunks.append(safe_chunk)
                print(safe_chunk, end="", flush=True)
            print()

        await loop.run_in_executor(None, sync_stream)
        speech = "".join(chunks)
        # 最终清理，确保完全移除think标签
        speech = self._filter_think_tags(speech)
        speech = self.emotion_system.generate_speech_with_emotion(speech)
        return speech

    def get_speak_messages(self, prompt: str = "") -> list:
        """获取发言用的消息列表（用于并行发言）"""
        sanitized_prompt = self._sanitize_input(prompt, MAX_PROMPT_LENGTH)

        # 使用完整系统提示
        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
        ]

        recent_speeches = self.get_recent_speeches(max_count=10)
        if recent_speeches:
            messages.append(("human", recent_speeches))

        history_str = self.get_conversation_history_str(max_count=5)
        if history_str:
            messages.append(("human", history_str))

        if sanitized_prompt:
            messages.append(("human", sanitized_prompt))

        messages.append(("human", "请发表你的发言："))
        return messages

    def _sanitize_input(self, text: str, max_length: int) -> str:
        """输入验证和过滤"""
        if not text:
            return ""
        # 限制长度
        text = text[:max_length]
        # 移除控制字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        return text

    def _add_to_history(self, role: str, content: str):
        """添加对话历史（带滑动窗口）"""
        if content:
            self.conversation_history.append({"role": role, "content": content})
            # 限制历史长度
            if len(self.conversation_history) > MAX_CONVERSATION_HISTORY:
                self.conversation_history = self.conversation_history[-MAX_CONVERSATION_HISTORY:]

    def _invoke_llm_with_retry(self, messages: list) -> any:
        """带重试机制的LLM调用（使用共享LLM池）"""
        pool = self.get_llm_pool()
        last_error = None

        for attempt in range(LLM_MAX_RETRIES):
            try:
                response = pool.invoke(messages)
                if response.success:
                    return response.content
                else:
                    last_error = response.error
            except Exception as e:
                last_error = e
                if attempt < LLM_MAX_RETRIES - 1:
                    import time
                    time.sleep(LLM_RETRY_DELAY)
                    continue

        raise RuntimeError(f"LLM调用失败，已重试{LLM_MAX_RETRIES}次: {last_error}")

    async def _ainvoke_llm_with_retry(self, messages: list) -> any:
        """异步带重试机制的LLM调用（使用共享LLM池）"""
        pool = self.get_llm_pool()

        for attempt in range(LLM_MAX_RETRIES):
            try:
                response = await pool._async_invoke(0, messages)
                if response.success:
                    return response.content
                else:
                    if attempt < LLM_MAX_RETRIES - 1:
                        import asyncio
                        await asyncio.sleep(LLM_RETRY_DELAY)
                        continue
                    else:
                        raise RuntimeError(f"LLM调用失败: {response.error}")
            except Exception as e:
                if attempt < LLM_MAX_RETRIES - 1:
                    import asyncio
                    await asyncio.sleep(LLM_RETRY_DELAY)
                    continue
                else:
                    raise RuntimeError(f"LLM调用失败: {str(e)}")

    def vote(self, candidates: list[int]) -> int:
        """投票"""
        if not candidates:
            return -1

        candidates_info = []
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                # 截断过长的玩家名称
                name = player.name[:MAX_PLAYER_NAME_LENGTH]
                candidates_info.append(f"ID:{cid} {name}")

        prompt = f"""【投票环节】请选择你要投票的玩家。

候选人列表（你要投票给的人）：
{chr(10).join(candidates_info)}

重要提示：
- 候选人ID列表中的玩家都是可以被投票的对象
- 请仔细分析发言后，选择你认为需要被投出的玩家
- 回复格式：请只回复数字ID，例如"3"或"ID:3"

请选择你要投票的玩家ID："""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
        ]

        # 添加本轮其他玩家的发言（投票前应该听完所有发言）
        recent_speeches = self.get_recent_speeches(max_count=20)
        if recent_speeches:
            messages.append(("human", recent_speeches))

        # 添加对话历史
        history_str = self.get_conversation_history_str(max_count=10)
        if history_str:
            messages.append(("human", history_str))

        messages.append(("human", prompt))

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # 解析投票目标 - 更精确的正则匹配
        # 优先匹配明确的"投给ID:X"或"投票给X"格式
        patterns = [
            r'ID[：:]\s*(\d+)',  # 优先匹配ID:格式
            r'投[给票]?\s*[:：]?\s*(\d+)号?',  # 投:3 或 投3号
            r'选择\s*(\d+)',
            r'\b(\d+)\b',  # 最后才使用通用数字匹配
        ]

        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                target_id = int(match.group(1))
                if target_id in candidates:
                    return target_id

        # 无法解析时记录警告并选择第一个候选人
        logger.warning(f"[VOTE] 无法解析投票目标，选择第一个候选人: {candidates[0] if candidates else None}")
        if candidates:
            return candidates[0]
        raise ValueError(f"无法从回复中解析有效的投票目标: {content[:100]}")

    def special_vote(self, candidates: list[int], custom_prompt: str = "") -> int:
        """特殊投票方法，支持自定义prompt（用于警长竞选等特殊场景）

        Args:
            candidates: 候选人ID列表
            custom_prompt: 自定义投票提示

        Returns:
            投票目标ID
        """
        if not candidates:
            return -1

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
        ]

        # 添加本轮其他玩家的发言
        recent_speeches = self.get_recent_speeches(max_count=20)
        if recent_speeches:
            messages.append(("human", recent_speeches))

        # 添加对话历史
        history_str = self.get_conversation_history_str(max_count=10)
        if history_str:
            messages.append(("human", history_str))

        # 使用自定义prompt（如果提供）
        if custom_prompt:
            messages.append(("human", custom_prompt))
        else:
            # 默认prompt
            candidates_info = []
            for cid in candidates:
                player = self.game_state.players.get(cid)
                if player:
                    candidates_info.append(f"ID:{cid} {player.name}")
            messages.append(("human", f"请投票给候选人：{', '.join(candidates_info)}\n只回复数字ID："))

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # 解析投票目标
        patterns = [
            r'ID[：:]\s*(\d+)',
            r'投[给票]?\s*[:：]?\s*(\d+)号?',
            r'选择\s*(\d+)',
            r'\b(\d+)\b',
        ]

        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                target_id = int(match.group(1))
                if target_id in candidates:
                    return target_id

        # 无法解析时选择第一个候选人
        logger.warning(f"[SPECIAL_VOTE] 无法解析投票目标，选择第一个: {candidates[0]}")
        return candidates[0]

    def use_skill(self, skill_name: str, target_id: Optional[int] = None) -> dict:
        """使用技能"""
        tools = self.get_available_tools()
        tool_map = {t.name.replace("_", " "): t for t in tools}

        if skill_name not in tool_map:
            return {"error": f"技能 {skill_name} 不可用"}

        tool_func = tool_map[skill_name]

        # 构建工具参数
        args = {"game_state": self.game_state.__dict__, "player_id": self.player_id}
        if target_id is not None:
            args["target_id"] = target_id

        try:
            result = tool_func.invoke(args)
            return {"success": True, "result": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def decide_sheriff_run(self) -> bool:
        """决定是否参加警长竞选"""
        role = self.get_role()

        # 强神通常上警
        if role in ["预言家", "女巫", "猎人"]:
            return True

        # 狼人可能悍跳
        if role and role.endswith("狼"):
            return True

        return False

    def decide_speech_direction(self) -> bool:
        """警长决定发言方向"""
        # 获取当前存活玩家信息
        alive = self.game_state.get_alive_players()
        role = self.get_role()

        prompt = f"""你是警长，需要决定发言顺序方向。

=== 当前状态 ===
存活玩家数: {len(alive)}
你的角色: {role}

请分析当前局势，决定是顺时针还是逆时针发言。考虑因素：
1. 顺时针发言：按座号顺序依次发言
2. 逆时针发言：按座号逆序依次发言
3. 根据场上形式，选择对己方阵营有利的发言顺序

格式要求：回复必须包含"决定: 顺时针"或"决定: 逆时针"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # 解析决定
        if "决定: 顺时针" in content or "决定:顺时针" in content:
            return True
        return False

    def decide_night_action(self, night_phase: str) -> Optional[int]:
        """决定夜间动作目标"""
        role = self.get_role()

        if night_phase == "wolf_kill":
            # 狼人选择刀人目标
            alive = self.game_state.get_alive_players()
            # 排除狼人阵营，选择好人目标
            non_wolf = [p for p in alive if not (p.role and p.role.is_wolf())]
            # 优先刀神
            for p in non_wolf:
                if p.role and p.role.name in ["预言家", "女巫", "猎人"]:
                    return p.id
            return non_wolf[0].id if non_wolf else None

        elif night_phase == "seer_check":
            # 预言家查验
            alive = self.game_state.get_alive_players()
            for p in alive:
                if p.id != self.player_id:
                    return p.id
            return None

        elif night_phase == "witch_heal":
            # 女巫救人（如果有人被刀）
            # 注意：wolf_kill_target可能是0，所以用 is not None 判断
            if self.game_state.wolf_kill_target is not None and not self.game_state.witch_heal_used:
                return self.game_state.wolf_kill_target
            return None

        elif night_phase == "guardian_protect":
            # 守卫守护
            alive = self.game_state.get_alive_players()
            # 排除自己
            alive = [p for p in alive if p.id != self.player_id]

            if not alive:
                return None  # 只有自己存活，跳过守护

            # 优先守神
            for p in alive:
                if p.role and p.role.name in ["预言家", "女巫"]:
                    if p.id != self.game_state.guardian_last_protect:
                        return p.id
            # 如果没有可守的神职，选择没被连续守护的玩家
            for p in alive:
                if p.id != self.game_state.guardian_last_protect:
                    return p.id
            return None  # 所有可守目标都被连续守护，跳过

        elif night_phase == "witch_poison":
            # 女巫毒人（AI默认跳过）
            return None

        elif night_phase == "hunter_choice":
            # 猎人开枪（AI默认跳过）
            return None

        return None

    def wolf_discuss(self, wolf_ids: list[int], non_wolf_targets: list[int],
                     other_wolf_suggestions: dict[int, int] = None) -> dict:
        """狼人夜间商讨（互认身份并讨论刀人目标）"""
        other_wolf_suggestions = other_wolf_suggestions or {}

        # 构建狼人队友信息
        wolf_info = []
        for wid in wolf_ids:
            if wid != self.player_id:
                wolf_player = self.game_state.players.get(wid)
                if wolf_player:
                    wolf_info.append(f"ID:{wid} {wolf_player.name}")

        # 构建其他狼人的提议
        suggestions_info = []
        for wid, target in other_wolf_suggestions.items():
            if wid != self.player_id:
                target_player = self.game_state.players.get(target)
                suggester = self.game_state.players.get(wid)
                if target_player and suggester:
                    suggestions_info.append(f"{suggester.name}提议刀{target_player.name}(ID:{target})")

        candidates_info = []
        for tid in non_wolf_targets:
            player = self.game_state.players.get(tid)
            if player:
                candidates_info.append(f"ID:{tid} {player.name}")

        prompt = f"""作为狼人，你需要与其他狼人商讨今晚刀谁。

=== 狼人队友 ===
{chr(10).join(wolf_info) if wolf_info else "你是唯一的狼人"}

=== 其他狼人的提议 ===
{chr(10).join(suggestions_info) if suggestions_info else "暂无提议"}

=== 可刀目标 ===
{chr(10).join(candidates_info)}

请分析局势，选择一个最合适的目标，并在回复中明确说出你选择刀哪个ID的玩家。

格式要求：回复中必须包含"我选择刀 ID:数字"，例如"我选择刀 ID:3"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # 解析目标ID
        import re
        match = re.search(r'ID[：:]\s*(\d+)', content)
        if match:
            target_id = int(match.group(1))
            if target_id in non_wolf_targets:
                return {"player_id": self.player_id, "target_id": target_id, "reason": content}

        # 默认选择第一个
        if non_wolf_targets:
            return {"player_id": self.player_id, "target_id": non_wolf_targets[0], "reason": content}

        return {"player_id": self.player_id, "target_id": None, "reason": content}

    def wolf_confirm_kill(self, target_id: int) -> dict:
        """狼人确认刀人"""
        target_player = self.game_state.players.get(target_id)

        # 检查目标是否存在且存活
        if not target_player:
            return {
                "player_id": self.player_id,
                "target_id": target_id,
                "confirmed": False,
                "error": f"目标 ID:{target_id} 不存在",
                "message": f"错误：目标玩家不存在"
            }

        if not target_player.is_alive():
            return {
                "player_id": self.player_id,
                "target_id": target_id,
                "confirmed": False,
                "error": f"目标 ID:{target_id} 已死亡",
                "message": f"错误：目标玩家已死亡"
            }

        target_name = target_player.name

        return {
            "player_id": self.player_id,
            "target_id": target_id,
            "confirmed": True,
            "message": f"确认刀 {target_name}"
        }

    def decide_hunter_shoot(self, candidates: list[int]) -> Optional[int]:
        """猎人选择开枪目标"""
        if not candidates:
            return None

        # 构建候选目标信息
        candidates_info = []
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                candidates_info.append(f"ID:{cid} {player.name}")

        prompt = f"""你是猎人，今晚你死亡了。你可以选择开枪带走一名玩家。

=== 可开枪目标 ===
{chr(10).join(candidates_info)}

请分析局势，选择一个最合适的目标带走。如果选择不开枪，请说"不开枪"。

格式要求：回复中必须包含"我选择开枪 ID:数字"或"我选择不开枪"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # 检查是否选择不开枪
        if "不开枪" in content:
            return None

        # 解析目标ID
        import re
        match = re.search(r'ID[：:]\s*(\d+)', content)
        if match:
            target_id = int(match.group(1))
            if target_id in candidates:
                return target_id

        # 默认不开枪
        return None

    def decide_wolf_explode(self) -> dict:
        """狼人决定是否自爆（所有狼人类型都可能自爆）"""
        role = self.get_role()

        # 获取当前游戏状态
        alive = self.game_state.get_alive_players()
        wolves = self.game_state.get_wolves()

        # 根据角色类型调整prompt
        if role == "白狼王":
            prompt_intro = "你是白狼王，白天你可以选择自爆带走一名玩家。"
        elif role == "狼王":
            prompt_intro = "你是狼王，白天你可以选择自爆带走一名玩家。"
        elif role == "狼美人":
            prompt_intro = "你是狼美人，白天你可以选择自爆带走一名玩家。"
        else:
            prompt_intro = "你是狼人，白天你可以选择自爆。"

        prompt = f"""{prompt_intro}自爆会打断当前环节并直接进入夜晚。

=== 当前状态 ===
存活玩家数: {len(alive)}
狼人数量: {len(wolves)}

请分析当前局势，决定是否要自爆。考虑因素：
1. 自爆可以打断好人的发言/投票节奏
2. 白狼王/狼王/狼美人自爆可以带走一名玩家（通常是神职或已知的好人）
3. 如果狼人局势不利，自爆可能是一个好的选择

请做出决定。

格式要求：回复必须包含"决定自爆: 是/否"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # 解析决定
        if "决定自爆: 是" in content or "决定自爆:是" in content:
            return {"explode": True, "reason": content}
        return {"explode": False, "reason": content}

    def decide_white_wolf_kill_target(self, candidates: list[int]) -> dict:
        """白狼王选择自爆带走的目标"""
        if not candidates:
            return {"target_id": None}

        candidates_info = []
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                candidates_info.append(f"ID:{cid} {player.name}")

        prompt = f"""你是白狼王，你决定自爆。请问你要带走哪名玩家？

=== 可带走目标 ===
{chr(10).join(candidates_info)}

请分析局势，选择一个最合适的目标带走（通常是神职或已知的好人）。

格式要求：回复中必须包含"我选择带走: ID"或"带走: ID"，例如"带走: 3"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        # 解析目标ID
        match = re.search(r'ID[：:]\s*(\d+)', content)
        if match:
            target_id = int(match.group(1))
            if target_id in candidates:
                return {"target_id": target_id}

        # 默认选择第一个
        return {"target_id": candidates[0] if candidates else None}

    def think(self, question: str) -> str:
        """思考/分析"""
        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", f"问题: {question}\n请分析并回答："),
        ]

        response = self._invoke_llm_with_retry(messages)
        return response.content if hasattr(response, "content") else str(response)

    def decide_cupid_link(self, candidates: list[int]) -> dict:
        """丘比特选择情侣"""
        if len(candidates) < 2:
            return {}

        candidates_info = []
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                candidates_info.append(f"ID:{cid} {player.name}")

        prompt = f"""你是丘比特，第一晚你需要指定两名玩家成为情侣。情侣一方死亡，另一方殉情。如果是人狼链，你们将成为第三方阵营获胜。

=== 可选玩家 ===
{chr(10).join(candidates_info)}

请选择两名玩家作为情侣。

格式要求：回复中必须包含"我选择情侣: ID1和ID2"，例如"我选择情侣: 2和5"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        import re
        # 提取所有数字ID并转换为整数
        ids = []
        for x in re.findall(r'\d+', content):
            try:
                ids.append(int(x))
            except ValueError:
                pass

        if len(ids) >= 2:
            # 返回前两个有效的候选ID
            valid_ids = [cid for cid in ids if cid in candidates]
            if len(valid_ids) >= 2:
                return {"lover1": valid_ids[0], "lover2": valid_ids[1]}
            # 如果没有完全有效的，返回前两个并依赖后续检查
            return {"lover1": ids[0], "lover2": ids[1]}

        return {"lover1": candidates[0], "lover2": candidates[1]}

    def decide_wild_child_idol(self, candidates: list[int]) -> dict:
        """野孩子选择偶像"""
        if not candidates:
            return {}

        candidates_info = []
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                candidates_info.append(f"ID:{cid} {player.name}")

        prompt = f"""你是野孩子，第一晚你需要选择一个偶像。之后你会跟随偶像的阵营。如果偶像死亡，你将变成狼人阵营。

=== 可选玩家 ===
{chr(10).join(candidates_info)}

请分析局势，选择一个最合适的偶像。

格式要求：回复中必须包含"我选择偶像: ID"，例如"我选择偶像: 3"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        import re
        match = re.search(r'偶像[：:]\s*(\d+)', content)
        if match:
            return {"idol": int(match.group(1))}

        return {"idol": candidates[0] if candidates else None}

    def decide_flutist_charm(self, candidates: list[int]) -> dict:
        """吹笛人选择迷惑目标"""
        if len(candidates) < 2:
            return {}

        candidates_info = []
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                candidates_info.append(f"ID:{cid} {player.name}")

        prompt = f"""你是吹笛人，每晚可以迷惑两名玩家。被迷惑的玩家失去投票权。当所有存活玩家都被迷惑时，你获胜。

=== 可选迷惑目标 ===
{chr(10).join(candidates_info)}

请分析局势，选择两个最合适的目标迷惑。

格式要求：回复中必须包含"我迷惑: ID1和ID2"，例如"我迷惑: 1和4"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        import re
        ids = []
        for x in re.findall(r'\d+', content):
            try:
                ids.append(int(x))
            except ValueError:
                pass

        if len(ids) >= 2:
            valid_ids = [cid for cid in ids if cid in candidates]
            if len(valid_ids) >= 2:
                return {"target1": valid_ids[0], "target2": valid_ids[1]}
            return {"target1": ids[0], "target2": ids[1]}

        return {"target1": candidates[0], "target2": candidates[1] if len(candidates) > 1 else None}

    def decide_fox_check(self, candidates: list[int]) -> dict:
        """狐狸选择查验目标（3个相邻位置）"""
        if len(candidates) < 3:
            return {}

        candidates_info = []
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                candidates_info.append(f"ID:{cid} {player.name}")

        prompt = f"""你是狐狸，每晚可以查验3个位置的玩家。如果查验范围内有狼人，你将失去技能；如果没有，你免疫狼刀。

=== 可查验玩家 ===
{chr(10).join(candidates_info)}

请分析局势，选择3个最合适的位置查验。

格式要求：回复中必须包含"我查验: ID1、ID2和ID3"，例如"我查验: 1、2和3"
"""

        messages = [
            ("system", self.get_system_prompt()),
            ("human", self.get_current_context()),
            ("human", prompt),
        ]

        response = self._invoke_llm_with_retry(messages)
        content = response.content if hasattr(response, "content") else str(response)

        import re
        ids = []
        for x in re.findall(r'\d+', content):
            try:
                ids.append(int(x))
            except ValueError:
                pass

        if len(ids) >= 3:
            valid_ids = [cid for cid in ids if cid in candidates]
            if len(valid_ids) >= 3:
                return {"target1": valid_ids[0], "target2": valid_ids[1], "target3": valid_ids[2]}
            return {"target1": ids[0], "target2": ids[1], "target3": ids[2]}

        return {"target1": candidates[0], "target2": candidates[1], "target3": candidates[2]}


class HumanPlayerAgent(PlayerAgent):
    """人类玩家Agent（用于游玩模式）"""

    def __init__(self, player_id: int, player_name: str, input_func: Optional[Callable] = None):
        super().__init__(player_id, player_name)
        self.input_func = input_func or input
        self._input_queue = []  # 输入队列，支持异步输入

    def queue_input(self, value: str):
        """添加输入到队列（用于异步输入支持）"""
        self._input_queue.append(value)

    def _get_input(self, prompt: str) -> str:
        """获取输入，优先从队列获取，如果队列为空则使用input_func"""
        while True:
            if self._input_queue:
                return self._input_queue.pop(0)
            try:
                # 使用标准input函数
                value = self.input_func(prompt)
                return value
            except (EOFError, IOError):
                # 如果input失败，等待队列中有输入
                import time
                time.sleep(0.1)

    def speak(self, prompt: str = "") -> dict:
        """人类玩家发言"""
        role = self.get_role()
        print("\n" + "=" * 50)
        print(f"【发言环节】{self.player_name}请发言")
        print(f"你的角色: {role}")
        print("=" * 50)
        if prompt:
            print(f"\n发言提示: {prompt}")
        print("\n请输入你的发言内容: ")

        speech = self._get_input("> ")
        return {
            "player_id": self.player_id,
            "speech": speech,
        }

    def vote(self, candidates: list[int]) -> int:
        """人类玩家投票"""
        role = self.get_role()
        print("\n" + "=" * 50)
        print(f"【投票环节】{self.player_name}请投票")
        print(f"你的角色: {role}")
        print("=" * 50)
        print("\n请选择你要投票的玩家: ")
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                marker = " (警长+0.5票)" if player.is_sheriff else ""
                print(f"  {cid}: {player.name}{marker}")

        while True:
            try:
                choice = self._get_input("选择玩家ID: ")
                target_id = int(choice)
                if target_id in candidates:
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def special_vote(self, candidates: list[int], custom_prompt: str = "") -> int:
        """人类玩家特殊投票（使用自定义prompt）"""
        role = self.get_role()
        print("\n" + "=" * 50)
        print(f"【投票环节】{self.player_name}请投票")
        print(f"你的角色: {role}")
        print("=" * 50)
        if custom_prompt:
            print(f"\n{custom_prompt}")
        print("\n请选择你要投票的玩家: ")
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            try:
                choice = self._get_input("选择玩家ID: ")
                target_id = int(choice)
                if target_id in candidates:
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def decide_sheriff_run(self) -> bool:
        """人类玩家决定是否上警"""
        role = self.get_role()
        print("\n" + "=" * 50)
        print(f"【警长竞选环节】{self.player_name}")
        print(f"你的角色: {role}")
        print("=" * 50)
        print("\n警长特权：拥有1.5票，决定发言顺序，决定投票顺序")
        print("是否参加警长竞选？")

        while True:
            choice = self._get_input("输入 y 参加竞选，或 n 不参加: ").lower()
            if choice in ["y", "yes", "是", "参加"]:
                print("你决定参加警长竞选！")
                return True
            elif choice in ["n", "no", "否", "不参加"]:
                print("你决定不参加警长竞选，作为警下玩家投票")
                return False
            print("无效输入")

    def decide_night_action(self, night_phase: str) -> Optional[int]:
        """人类玩家夜间动作"""
        role = self.get_role()
        phase_names = {
            "seer_check": "预言家查验",
            "witch_heal": "女巫救人",
            "witch_poison": "女巫毒人",
            "guardian_protect": "守卫守护",
            "wolf_kill": "狼人刀人",
            "hunter_choice": "猎人选择",
        }
        phase_name = phase_names.get(night_phase, night_phase)

        print("\n" + "=" * 50)
        print(f"【夜间-{phase_name}环节】")
        print(f"{self.player_name}，你的角色: {role}")
        print("=" * 50)

        alive = self.game_state.get_alive_players()
        print("\n存活玩家:")
        for p in alive:
            marker = " (你自己)" if p.id == self.player_id else ""
            print(f"  ID:{p.id} - {p.name}{marker}")

        print("\n请选择目标玩家:")
        while True:
            choice = self._get_input("输入目标玩家ID（跳过请输入-1）: ")
            try:
                target_id = int(choice)
                if target_id == -1:
                    print("你选择跳过")
                    return None
                if any(p.id == target_id for p in alive if p.id != self.player_id):
                    target_name = next(p.name for p in alive if p.id == target_id)
                    print(f"你选择: {target_name} (ID:{target_id})")
                    return target_id
                print("无效选择，请输入列表中的ID（不包括自己）")
            except ValueError:
                print("请输入数字")

    def wolf_discuss(self, wolf_ids: list[int], non_wolf_targets: list[int],
                     other_wolf_suggestions: dict[int, int] = None) -> dict:
        """人类玩家狼人商讨"""
        role = self.get_role()
        print("\n" + "=" * 50)
        print(f"【夜间-狼人商讨环节】")
        print(f"{self.player_name}，你的角色: {role}")
        print("=" * 50)
        print("你是狼人！请与其他狼人商讨今晚刀谁。")

        # 显示狼人队友
        wolf_info = []
        for wid in wolf_ids:
            if wid != self.player_id:
                wolf_player = self.game_state.players.get(wid)
                if wolf_player:
                    wolf_info.append(f"ID:{wid} {wolf_player.name}")
        print(f"\n狼人队友: {', '.join(wolf_info) if wolf_info else '无'}")

        # 显示可刀目标
        print("\n可刀目标:")
        for tid in non_wolf_targets:
            player = self.game_state.players.get(tid)
            if player:
                print(f"  {tid}: {player.name}")

        while True:
            choice = self._get_input("选择你要提议刀的玩家ID: ")
            try:
                target_id = int(choice)
                if target_id in non_wolf_targets:
                    target_player = self.game_state.players.get(target_id)
                    print(f"你提议刀 {target_player.name}")
                    return {"player_id": self.player_id, "target_id": target_id, "reason": "human input"}
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def wolf_confirm_kill(self, target_id: int) -> dict:
        """人类玩家确认刀人"""
        target_player = self.game_state.players.get(target_id)
        target_name = target_player.name if target_player else f"ID:{target_id}"

        print(f"\n[{self.player_name}] 狼人确认刀人")
        print(f"狼人决定今晚刀 {target_name}，是否确认？(y/n): ")

        choice = self._get_input("> ").lower()
        if choice in ["y", "yes", "是", "确认"]:
            return {
                "player_id": self.player_id,
                "target_id": target_id,
                "confirmed": True,
                "message": f"确认刀 {target_name}"
            }
        else:
            return {
                "player_id": self.player_id,
                "target_id": target_id,
                "confirmed": False,
                "message": f"不同意刀 {target_name}"
            }

    def decide_hunter_shoot(self, candidates: list[int]) -> Optional[int]:
        """人类玩家猎人选择开枪目标"""
        print("\n" + "=" * 50)
        print(f"【夜间-猎人开枪环节】{self.player_name}")
        print(f"你的角色: 猎人")
        print("=" * 50)
        print("你是猎人，你死亡了！")
        print("你可以选择开枪带走一名玩家。")

        print("\n可开枪目标:")
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            choice = self._get_input("选择开枪目标ID（跳过请输入-1）: ")
            try:
                target_id = int(choice)
                if target_id == -1:
                    print("你选择不开枪")
                    return None
                if target_id in candidates:
                    target_player = self.game_state.players.get(target_id)
                    print(f"你选择开枪带走 {target_player.name}")
                    return target_id
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def decide_cupid_link(self, candidates: list[int]) -> dict:
        """人类玩家丘比特选择情侣"""
        print("\n" + "=" * 50)
        print(f"【夜间-丘比特连线环节】{self.player_name}")
        print(f"你的角色: 丘比特")
        print("=" * 50)
        print("请选择两名玩家作为情侣。")
        print("（情侣一方死亡，另一方殉情；人狼链会成为第三方阵营）")

        print("\n可选玩家:")
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            choice = self._get_input("选择第一个情侣ID: ")
            try:
                lover1 = int(choice)
                if lover1 in candidates:
                    break
                print("无效选择")
            except ValueError:
                print("请输入数字")

        candidates2 = [c for c in candidates if c != lover1]
        print(f"\n可选玩家(排除第一个):")
        for cid in candidates2:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            choice = self._get_input("选择第二个情侣ID: ")
            try:
                lover2 = int(choice)
                if lover2 in candidates2:
                    print(f"你选择 {self.game_state.players.get(lover1).name} 和 {self.game_state.players.get(lover2).name} 为情侣")
                    return {"lover1": lover1, "lover2": lover2}
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def decide_wild_child_idol(self, candidates: list[int]) -> dict:
        """人类玩家野孩子选择偶像"""
        print("\n" + "=" * 50)
        print(f"【夜间-野孩子选偶像环节】{self.player_name}")
        print(f"你的角色: 野孩子")
        print("=" * 50)
        print("请选择一名玩家作为偶像。")
        print("（你的阵营将跟随偶像，偶像死亡后你将变成狼人阵营）")

        print("\n可选玩家:")
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            choice = self._get_input("选择偶像ID: ")
            try:
                idol = int(choice)
                if idol in candidates:
                    print(f"你选择 {self.game_state.players.get(idol).name} 为偶像")
                    return {"idol": idol}
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def decide_flutist_charm(self, candidates: list[int]) -> dict:
        """人类玩家吹笛人选择迷惑目标"""
        print("\n" + "=" * 50)
        print(f"【夜间-吹笛人迷惑环节】{self.player_name}")
        print(f"你的角色: 吹笛人")
        print("=" * 50)
        print("请选择两名玩家进行迷惑。")
        print("（被迷惑的玩家失去投票权，全部存活玩家被迷惑时你获胜）")

        print("\n可选玩家:")
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            choice = self._get_input("选择第一个迷惑目标ID: ")
            try:
                target1 = int(choice)
                if target1 in candidates:
                    break
                print("无效选择")
            except ValueError:
                print("请输入数字")

        candidates2 = [c for c in candidates if c != target1]
        print(f"\n可选玩家(排除第一个):")
        for cid in candidates2:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        while True:
            choice = self._get_input("选择第二个迷惑目标ID: ")
            try:
                target2 = int(choice)
                if target2 in candidates2:
                    print(f"你选择迷惑 {self.game_state.players.get(target1).name} 和 {self.game_state.players.get(target2).name}")
                    return {"target1": target1, "target2": target2}
                print("无效选择")
            except ValueError:
                print("请输入数字")

    def decide_fox_check(self, candidates: list[int]) -> dict:
        """人类玩家狐狸选择查验目标"""
        print("\n" + "=" * 50)
        print(f"【夜间-狐狸查验环节】{self.player_name}")
        print(f"你的角色: 狐狸")
        print("=" * 50)
        print("请选择3个位置进行查验。")
        print("（查验范围有狼人则失去技能；无狼人则免疫狼刀）")

        print("\n可选玩家:")
        for cid in candidates:
            player = self.game_state.players.get(cid)
            if player:
                print(f"  {cid}: {player.name}")

        selected = []
        for i in range(3):
            remaining = [c for c in candidates if c not in selected]
            print(f"\n已选择: {[self.game_state.players.get(cid).name for cid in selected]}")
            print(f"可选玩家:")
            for cid in remaining:
                player = self.game_state.players.get(cid)
                if player:
                    print(f"  {cid}: {player.name}")

            while True:
                choice = self._get_input(f"选择第{i+1}个查验目标ID: ")
                try:
                    target = int(choice)
                    if target in remaining:
                        selected.append(target)
                        break
                    print("无效选择")
                except ValueError:
                    print("请输入数字")

        print(f"\n你选择查验: {[self.game_state.players.get(cid).name for cid in selected]}")
        return {"target1": selected[0], "target2": selected[1], "target3": selected[2]}
