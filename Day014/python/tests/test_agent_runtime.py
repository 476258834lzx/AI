import unittest

from lyingman.agents import auto_action
from lyingman.agents.runtime import LLMRuntimeConfig, MultiAgentRuntime, OpenAIAgentsRuntime, RuntimeContext, guard_agent_text
from lyingman.agents.personas import persona_for_player, load_personas
from lyingman.engine import Phase, RoleType, WerewolfGame


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def health_check(self):
        return {"ready": not isinstance(self.response, Exception), "models": ["fake-model"], "configured_model_available": True, "error": ""}

    def status(self):
        return {"fake": True, "cooling_down": False, "health": self.health_check()}


class RecordingRuntime:
    def __init__(self):
        self.contexts = []
        self.batch_calls = 0

    def decide(self, context):
        self.contexts.append(context)
        from lyingman.agents.runtime import AgentDecision
        if context.phase == Phase.SHERIFF_ELECTION:
            return AgentDecision(target_id=context.player_id, target_ids=[context.player_id], content="上警")
        return AgentDecision(target_id=context.target_candidates[-1], content="投最后一个候选")

    def decide_many(self, contexts):
        self.batch_calls += 1
        return {ctx.player_id: self.decide(ctx) for ctx in contexts}


def context(phase=Phase.DAY_SPEECH, candidates=None):
    return RuntimeContext(
        player_id=1,
        role=RoleType.WEREWOLF,
        phase=phase,
        day=1,
        public_state="1号存活 2号存活",
        private_message="你的身份是：狼人。狼人队友：[3]。",
        target_candidates=list(candidates or [0, 2]),
        allowed_action_types=["submit", "skip"],
    )


class AgentRuntimeTest(unittest.TestCase):
    def test_runtime_context_supports_keyword_defaults(self):
        ctx = context()

        self.assertEqual(ctx.game_id, "")
        self.assertEqual(ctx.player_id, 1)
        self.assertEqual(ctx.role, RoleType.WEREWOLF)

    def test_llm_decision_is_sanitized_to_legal_candidates(self):
        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="llm"),
            client=FakeClient('{"action_type":"submit","target_id":99,"target_ids":[2,99],"content":"我觉得2号发言更像在找抗推位，今天先重点看这里。","reason":"候选校验"}'),
        )

        decision = runtime.decide(context(candidates=[0, 2]))

        self.assertEqual(decision.source, "llm")
        self.assertIsNone(decision.target_id)
        self.assertEqual(decision.target_ids, [2])
        self.assertIn("2号", decision.content)

    def test_cupid_llm_targets_are_filled_from_candidates(self):
        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="llm"),
            client=FakeClient('{"target_ids":[3],"content":"我选择这条链子。"}'),
        )

        decision = runtime.decide(context(phase=Phase.CUPID_LINK, candidates=[1, 2, 3]))

        self.assertEqual(decision.target_ids, [3, 1])


    def test_unclosed_qwen_think_is_removed_before_content(self):
        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="llm"),
            client=FakeClient('<think>这里是很长的思考，且没有闭合'),
        )

        decision = runtime.decide(context())

        self.assertEqual(decision.source, "heuristic_fallback")
        self.assertNotIn("think", decision.content.lower())

    def test_closed_qwen_think_keeps_final_json(self):
        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="llm"),
            client=FakeClient('<think>分析过程</think>{"action_type":"submit","target_id":2,"content":"2号这个位置的攻击比较虚，我建议今天先重点听他的解释。","reason":"压焦点"}'),
        )

        decision = runtime.decide(context(candidates=[0, 2]))

        self.assertEqual(decision.source, "llm")
        self.assertEqual(decision.target_id, 2)
        self.assertNotIn("think", decision.content.lower())
        self.assertIn("2号", decision.content)



    def test_agent_personas_yaml_is_loaded_and_used_in_prompt(self):
        personas = load_personas()

        self.assertGreaterEqual(len(personas), 4)
        self.assertIn("calm_analyst", personas)
        self.assertIn("speech_style", personas["calm_analyst"].to_public_dict())

        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="llm"),
            client=FakeClient('{"action_type":"submit","target_id":2,"content":"2号发言节奏变化很大，我建议先把这个位置作为今天的焦点。"}'),
        )
        runtime.decide(context(candidates=[0, 2]))
        prompt = runtime.client.calls[0][0]["content"] + runtime.client.calls[0][1]["content"]

        profile = persona_for_player(1)
        self.assertIn(profile.name, prompt)
        self.assertIn(profile.speech_style, prompt)


    def test_default_framework_prefers_openai_agents_sdk(self):
        config = LLMRuntimeConfig.from_env()

        self.assertEqual(config.framework, "openai_agents")

    def test_guard_agent_text_replaces_identity_leaks(self):
        cleaned = guard_agent_text("<think>秘密</think>我是狼人，我要隐藏身份。")

        self.assertNotIn("狼人", cleaned)
        self.assertNotIn("think", cleaned.lower())

    def test_openai_agents_runtime_can_parse_sdk_output_without_network(self):
        runtime = OpenAIAgentsRuntime(config=LLMRuntimeConfig(mode="auto", model="fake-model"))
        runtime.client = FakeClient('{"action_type":"submit","target_id":2,"content":"ok"}')

        class Output:
            def model_dump_json(self):
                return '{"action_type":"submit","target_id":2,"target_ids":[],"content":"2号这轮发言和票型不太自然，我建议先听他解释。","reason":"焦点位"}'

        class Result:
            final_output = Output()

            def final_output_as(self, output_type):
                return self.final_output

        from agents import Runner
        original = Runner.run_sync
        Runner.run_sync = staticmethod(lambda *args, **kwargs: Result())
        try:
            decision = runtime.decide(context(candidates=[0, 2]))
        finally:
            Runner.run_sync = original

        self.assertEqual(decision.source, "llm")
        self.assertEqual(decision.target_id, 2)
        self.assertEqual(runtime.status()["product_loop"]["agent_framework"], "openai_agents")

    def test_default_llm_timeout_keeps_auto_mode_responsive(self):
        config = LLMRuntimeConfig.from_env()

        self.assertLessEqual(config.timeout, 8.0)

    def test_llm_failure_falls_back_without_breaking_game(self):
        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="auto"),
            client=FakeClient(RuntimeError("offline")),
        )

        decision = runtime.decide(context(phase=Phase.WOLF_CHAT, candidates=[0, 2]))

        self.assertEqual(decision.source, "heuristic_fallback")
        self.assertEqual(decision.target_id, 0)
        self.assertIn("offline", decision.reason)


    def test_require_llm_raises_instead_of_falling_back(self):
        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="auto", require_llm=True),
            client=FakeClient(RuntimeError("offline")),
        )

        with self.assertRaises(RuntimeError):
            runtime.decide(context(phase=Phase.WOLF_CHAT, candidates=[0, 2]))

        status = runtime.status()
        self.assertTrue(status["require_llm"])
        self.assertEqual(status["fallback"], "disabled")
        self.assertEqual(status["stats"]["fallback_count"], 1)


    def test_openai_agents_runtime_fast_falls_back_when_vllm_health_fails(self):
        runtime = OpenAIAgentsRuntime(
            config=LLMRuntimeConfig(mode="auto", failure_cooldown=30),
        )
        runtime.client = FakeClient(RuntimeError("offline"))

        first = runtime.decide(context(phase=Phase.WOLF_CHAT, candidates=[0, 2]))
        second = runtime.decide(context(phase=Phase.WOLF_CHAT, candidates=[0, 2]))

        self.assertEqual(first.source, "heuristic_fallback")
        self.assertEqual(second.source, "heuristic_fallback")
        self.assertEqual(len(runtime.client.calls), 0)
        self.assertTrue(runtime.status()["sdk_cooling_down"])

    def test_runtime_status_reports_vllm_product_loop(self):
        runtime = MultiAgentRuntime(
            config=LLMRuntimeConfig(mode="auto", require_llm=True, model="fake-model"),
            client=FakeClient('{"action_type":"submit","target_id":2,"content":"2号的发言和票型不自然，我建议今天先听他解释。"}'),
        )
        runtime.decide(context(candidates=[0, 2]))

        status = runtime.status()

        self.assertEqual(status["product_loop"]["driver"], "vllm")
        self.assertTrue(status["product_loop"]["vllm_ready"])
        self.assertEqual(status["stats"]["llm_decision_count"], 1)
        self.assertEqual(status["stats"]["last_decision_source"], "llm")

    def test_group_phases_call_each_player_agent(self):
        roles = [RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = WerewolfGame.create(5, roles_override=roles, seed=1)
        game.phase = Phase.SHERIFF_ELECTION
        runtime = RecordingRuntime()

        action = auto_action(game, runtime)

        self.assertEqual(action.action_type, "submit")
        self.assertEqual(set(action.target_ids), set(game.players))
        self.assertEqual(len(runtime.contexts), 5)
        self.assertEqual(runtime.batch_calls, 1)
        self.assertTrue(all(ctx.phase == Phase.SHERIFF_ELECTION for ctx in runtime.contexts))

    def test_vote_phase_builds_per_voter_decisions(self):
        roles = [RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = WerewolfGame.create(5, roles_override=roles, seed=1)
        game.phase = Phase.DAY_VOTE
        runtime = RecordingRuntime()

        action = auto_action(game, runtime)

        self.assertEqual(action.action_type, "submit")
        self.assertEqual(len(action.votes), 5)
        self.assertEqual(len(runtime.contexts), 5)
        self.assertEqual(runtime.batch_calls, 1)
        for voter_id, target_id in action.votes.items():
            self.assertNotEqual(voter_id, target_id)


if __name__ == "__main__":
    unittest.main()
