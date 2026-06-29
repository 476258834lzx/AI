import os
import tempfile
import unittest

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - optional dependency guard
    TestClient = None

from lyingman.api.app import create_app
from lyingman.api.routes import manager, sessions
from lyingman.engine import GameAction, Phase, RoleType


@unittest.skipIf(TestClient is None, "FastAPI is not installed in this Python environment")
class ApiRoutesTest(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._old_replay_dir = os.environ.get("LYINGMAN_REPLAY_DIR")
        os.environ["LYINGMAN_REPLAY_DIR"] = self._tmpdir.name
        self.client = TestClient(create_app())

    def tearDown(self):
        if self._old_replay_dir is None:
            os.environ.pop("LYINGMAN_REPLAY_DIR", None)
        else:
            os.environ["LYINGMAN_REPLAY_DIR"] = self._old_replay_dir
        self._tmpdir.cleanup()

    def create_game(self):
        response = self.client.post(
            "/games",
            json={
                "player_count": 5,
                "seed": 7,
                "roles_override": ["werewolf", "witch", "guardian", "prophet", "villager"],
                "mode": "spectator",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_create_game_validation_error_returns_400(self):
        response = self.client.post(
            "/games",
            json={"player_count": 5, "seed": 7, "player_names": ["only-one-name"]},
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("player_names length", response.json()["detail"])

    def test_react_frontend_uses_planned_component_structure(self):
        root = "/data/Workspace/airelearn/Day014/python/lyingman/web/src"
        expected = [
            "api/client.ts",
            "types/game.ts",
            "hooks/useGameController.ts",
            "components/AppShell.tsx",
            "components/ControlPanel.tsx",
            "components/PlayerBoard.tsx",
            "components/SeatCard.tsx",
            "components/ActionPanel.tsx",
            "components/LogTabs.tsx",
            "components/RuntimeStatus.tsx",
            "components/ReplayTimeline.tsx",
        ]
        for relpath in expected:
            self.assertTrue(os.path.exists(os.path.join(root, relpath)), relpath)
        with open(os.path.join(root, "App.tsx"), encoding="utf-8") as handle:
            app_source = handle.read()
        self.assertIn("useGameController", app_source)
        self.assertIn("AppShell", app_source)
        self.assertIn("ControlPanel", app_source)
        self.assertLess(len(app_source.splitlines()), 120)

    def test_agent_persona_metadata_reaches_snapshot_and_frontend(self):
        self.assertTrue(os.path.exists("/data/Workspace/airelearn/Day014/python/lyingman/agent_personas.yaml"))
        self.assertTrue(os.path.exists("/data/Workspace/airelearn/Day014/python/lyingman/agents/personas.py"))
        created = self.create_game()
        first_player = created["players"][0]
        self.assertIn("persona", first_player)
        self.assertIn("name", first_player["persona"])
        self.assertIn("speech_style", first_player["persona"])
        root = "/data/Workspace/airelearn/Day014/python/lyingman/web/src"
        with open(os.path.join(root, "components", "SeatCard.tsx"), encoding="utf-8") as handle:
            seat_source = handle.read()
        with open(os.path.join(root, "types", "game.ts"), encoding="utf-8") as handle:
            type_source = handle.read()
        self.assertIn("风格", seat_source)
        self.assertIn("persona", seat_source + type_source)


    def test_react_action_panel_supports_special_actions_and_multi_target(self):
        root = "/data/Workspace/airelearn/Day014/python/lyingman/web/src"
        with open(os.path.join(root, "components", "ActionPanel.tsx"), encoding="utf-8") as handle:
            action_source = handle.read()
        self.assertIn("多目标", action_source)
        self.assertIn("警上退水", action_source)
        self.assertIn("骑士决斗", action_source)
        self.assertIn("狼人自爆", action_source)
        self.assertIn("撕毁警徽", action_source)
        with open(os.path.join(root, "hooks", "useGameController.ts"), encoding="utf-8") as handle:
            hook_source = handle.read()
        combined_source = hook_source + action_source
        self.assertIn("multiTargetIds", combined_source)
        self.assertIn("target_ids", combined_source)
        self.assertIn("withdraw", combined_source)
        self.assertIn("challenge", combined_source)
        self.assertIn("self_destruct", combined_source)
        self.assertIn("tear_badge", combined_source)

    def test_react_vite_frontend_is_available(self):
        root = "/data/Workspace/airelearn/Day014/python/lyingman/web"
        self.assertTrue(os.path.exists(os.path.join(root, "package.json")))
        self.assertTrue(os.path.exists(os.path.join(root, "vite.config.ts")))
        app_source = os.path.join(root, "src", "App.tsx")
        self.assertTrue(os.path.exists(app_source))
        with open(app_source, encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn("function App", source)
        source_text = ""
        for dirpath, _, filenames in os.walk(os.path.join(root, "src")):
            for filename in filenames:
                if filename.endswith((".ts", ".tsx")):
                    with open(os.path.join(dirpath, filename), encoding="utf-8") as handle:
                        source_text += handle.read()
        self.assertIn("观战模式", source_text)
        self.assertIn("游玩模式", source_text)
        self.assertIn("复盘时间线", source_text)

        page = self.client.get("/app")
        self.assertEqual(page.status_code, 200, page.text)
        self.assertIn('id="root"', page.text)
        self.assertIn("/assets/", page.text)
        asset_path = page.text.split('/assets/', 1)[1].split('"', 1)[0]
        asset = self.client.get(f"/assets/{asset_path}")
        self.assertEqual(asset.status_code, 200, asset.text[:200])

    def test_ui_page_and_auto_step_are_available(self):
        page = self.client.get("/ui")
        self.assertEqual(page.status_code, 200, page.text)
        self.assertIn("Lyingman Werewolf", page.text)
        self.assertIn("AI 执行下一步", page.text)
        self.assertIn("托管到我可操作", page.text)
        self.assertIn("观战推进 10 步", page.text)
        self.assertIn("观战模式", page.text)
        self.assertIn("观战/复盘视角只读", page.text)
        self.assertIn("公共阶段状态", page.text)
        self.assertIn("复盘时间线", page.text)
        self.assertIn("AI决策", page.text)
        self.assertIn("AI摘要", page.text)
        self.assertIn("死亡开枪", page.text)
        self.assertIn("确认死亡开枪", page.text)
        self.assertIn("复盘视角", page.text)
        self.assertIn("加载复盘快照", page.text)
        self.assertIn("回到实时", page.text)
        self.assertIn("等待其他玩家/AI", page.text)
        self.assertIn("公共投票/报名只提交你的选择", page.text)
        self.assertIn("实时游玩固定真人视角", page.text)
        self.assertIn("我的视角（已锁定）", page.text)
        self.assertIn("LLM/vLLM 不可用", page.text)
        self.assertIn("payload.votes = {}; if (target !== null) payload.votes[state.viewerId] = target", page.text)
        self.assertIn("发言区", page.text)
        self.assertIn("AI runtime", page.text)
        self.assertIn("vLLM", page.text)
        created = self.create_game()
        response = self.client.post(
            f"/games/{created['game_id']}/auto-step",
            json={"viewer_id": 0, "human_player_id": 0, "max_steps": 3, "stop_for_human": False},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("snapshot", response.json())
        self.assertIn("stop_reason", response.json())
        self.assertGreaterEqual(response.json()["steps"], 1)

    def test_auto_step_stops_for_human_action(self):
        created = self.client.post(
            "/games",
            json={"player_count": 9, "seed": 7},
        ).json()

        response = self.client.post(
            f"/games/{created['game_id']}/auto-step",
            json={"viewer_id": 0, "human_player_id": 0, "max_steps": 32, "stop_for_human": True},
        )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertGreaterEqual(body["steps"], 1)
        self.assertIn(body["stop_reason"], {"waiting_for_human_action", "waiting_for_human_group_action"})
        self.assertIn("snapshot", body)


    def test_health_mode_and_replay_are_available(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200, health.text)
        self.assertTrue(health.json()["ok"])
        self.assertIn("runtime", health.json())

        created = self.client.post(
            "/games",
            json={"player_count": 5, "seed": 7, "mode": "play", "human_player_id": 2},
        )
        self.assertEqual(created.status_code, 200, created.text)
        body = created.json()
        self.assertEqual(body["mode"], "play")
        self.assertEqual(body["human_player_id"], 2)

        timeline = self.client.get(f"/games/{body['game_id']}/timeline")
        self.assertEqual(timeline.status_code, 200, timeline.text)
        self.assertGreaterEqual(len(timeline.json()["timeline"]), 1)
        seq = timeline.json()["timeline"][0]["state_seq"]

        replay = self.client.get(f"/games/{body['game_id']}/replay/{seq}", params={"viewer_id": 2})
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertEqual(replay.json()["state_seq"], seq)
        self.assertEqual(replay.json()["human_player_id"], 2)

    def test_public_group_action_is_stored_on_server(self):
        created = self.client.post(
            "/games",
            json={
                "player_count": 5,
                "seed": 7,
                "mode": "play",
                "human_player_id": 0,
                "roles_override": ["werewolf", "witch", "guardian", "prophet", "villager"],
            },
        ).json()
        game_id = created["game_id"]
        response = self.client.post(
            f"/games/{game_id}/auto-step",
            json={"viewer_id": 0, "human_player_id": 0, "max_steps": 32, "stop_for_human": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        snapshot = response.json()["snapshot"]
        self.assertEqual(snapshot["phase"], "sheriff_election")

        submit = self.client.post(
            f"/games/{game_id}/step",
            json={
                "viewer_id": 0,
                "actor_id": 0,
                "action_type": "submit",
                "target_id": 0,
                "target_ids": [0],
                "client_seq": snapshot["state_seq"],
                "idempotency_key": "human-sheriff-choice",
            },
        )
        self.assertEqual(submit.status_code, 200, submit.text)
        body = submit.json()
        self.assertTrue(body["accepted"])
        status = body["snapshot"]["public_action_status"]
        self.assertIn(0, status["submitted_actor_ids"])
        self.assertNotIn(0, status["pending_actor_ids"])

    def test_play_mode_live_read_is_locked_to_human_view(self):
        created = self.client.post(
            "/games",
            json={
                "player_count": 5,
                "seed": 11,
                "mode": "play",
                "human_player_id": 0,
                "roles_override": ["werewolf", "witch", "guardian", "prophet", "villager"],
            },
        )
        self.assertEqual(created.status_code, 200, created.text)
        game_id = created.json()["game_id"]

        switched = self.client.get(f"/games/{game_id}", params={"viewer_id": 1})
        self.assertEqual(switched.status_code, 200, switched.text)
        body = switched.json()
        self.assertEqual(body["viewer_id"], 0)
        self.assertEqual(body["human_player_id"], 0)
        self.assertIsNotNone(body["players"][0]["role"])
        self.assertIsNone(body["players"][1]["role"])

        reveal = self.client.get(f"/games/{game_id}", params={"viewer_id": 1, "reveal": True})
        self.assertEqual(reveal.status_code, 403, reveal.text)

    def test_play_mode_reveal_endpoint_is_blocked_until_game_over(self):
        created = self.client.post(
            "/games",
            json={"player_count": 5, "seed": 12, "mode": "play", "human_player_id": 0},
        )
        self.assertEqual(created.status_code, 200, created.text)
        game_id = created.json()["game_id"]

        reveal = self.client.get(f"/games/{game_id}/reveal")
        self.assertEqual(reveal.status_code, 403, reveal.text)
        self.assertIn("replay", reveal.json()["detail"].lower())

    def test_play_mode_rejects_non_human_step_submission(self):
        created = self.client.post(
            "/games",
            json={
                "player_count": 5,
                "seed": 7,
                "mode": "play",
                "human_player_id": 0,
                "roles_override": ["werewolf", "witch", "guardian", "prophet", "villager"],
            },
        )
        self.assertEqual(created.status_code, 200, created.text)
        game_id = created.json()["game_id"]
        response = self.client.post(
            f"/games/{game_id}/auto-step",
            json={"viewer_id": 0, "human_player_id": 0, "max_steps": 32, "stop_for_human": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        snapshot = response.json()["snapshot"]
        self.assertEqual(snapshot["phase"], "sheriff_election")

        rejected = self.client.post(
            f"/games/{game_id}/step",
            json={
                "viewer_id": 0,
                "actor_id": 1,
                "action_type": "submit",
                "target_id": 1,
                "target_ids": [1],
                "client_seq": snapshot["state_seq"],
                "idempotency_key": "not-the-human",
            },
        )
        self.assertEqual(rejected.status_code, 403, rejected.text)
        after = self.client.get(f"/games/{game_id}", params={"viewer_id": 0})
        self.assertEqual(after.json()["state_seq"], snapshot["state_seq"])

    def test_replay_list_exposes_timeline_and_view_snapshots(self):
        created = self.create_game()
        game_id = created["game_id"]
        response = self.client.post(
            f"/games/{game_id}/auto-step",
            json={"viewer_id": None, "max_steps": 3, "stop_for_human": False},
        )
        self.assertEqual(response.status_code, 200, response.text)

        replay = self.client.get(f"/games/{game_id}/replay")
        self.assertEqual(replay.status_code, 200, replay.text)
        body = replay.json()
        self.assertEqual(body["game_id"], game_id)
        self.assertEqual(body["mode"], "spectator")
        self.assertGreaterEqual(len(body["timeline"]), 2)
        first = body["timeline"][0]
        self.assertIn("state_seq", first)
        self.assertIn("phase", first)
        self.assertIn("views", first)
        self.assertIn("public", first["views"])
        self.assertIn("god", first["views"])
        self.assertIn("players", first["views"])

        seq = body["timeline"][-1]["state_seq"]
        god = self.client.get(f"/games/{game_id}/replay/{seq}", params={"view": "god"})
        public = self.client.get(f"/games/{game_id}/replay/{seq}", params={"view": "public"})
        self.assertEqual(god.status_code, 200, god.text)
        self.assertEqual(public.status_code, 200, public.text)
        self.assertEqual(god.json()["view"], "god")
        self.assertEqual(public.json()["view"], "public")

    def test_replay_survives_memory_timeline_loss(self):
        created = self.create_game()
        game_id = created["game_id"]
        response = self.client.post(
            f"/games/{game_id}/auto-step",
            json={"viewer_id": None, "max_steps": 2, "stop_for_human": False},
        )
        self.assertEqual(response.status_code, 200, response.text)
        sessions[game_id].timeline.clear()

        replay = self.client.get(f"/games/{game_id}/replay")
        self.assertEqual(replay.status_code, 200, replay.text)
        timeline = replay.json()["timeline"]
        self.assertGreaterEqual(len(timeline), 2)
        seq = timeline[-1]["state_seq"]

        god = self.client.get(f"/games/{game_id}/replay/{seq}", params={"view": "god"})
        self.assertEqual(god.status_code, 200, god.text)
        self.assertEqual(god.json()["state_seq"], seq)
        self.assertEqual(god.json()["view"], "god")
        self.assertTrue(any(player["role"] for player in god.json()["players"]))

    def test_replay_timeline_includes_agent_decision_summary(self):
        created = self.create_game()
        game_id = created["game_id"]
        response = self.client.post(
            f"/games/{game_id}/auto-step",
            json={"viewer_id": None, "max_steps": 1, "stop_for_human": False},
        )
        self.assertEqual(response.status_code, 200, response.text)

        replay = self.client.get(f"/games/{game_id}/replay")
        self.assertEqual(replay.status_code, 200, replay.text)
        timeline = replay.json()["timeline"]
        decisions = [item.get("agent_decision") for item in timeline if item.get("agent_decision")]
        self.assertTrue(decisions, timeline)
        decision = decisions[-1]
        self.assertIn("source", decision)
        self.assertIn("content", decision)
        self.assertIn("reason", decision)
        self.assertIn("actor_id", decision)

    def test_agent_runtime_status_is_available(self):
        response = self.client.get("/agent-runtime")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIn(body["runtime"], {"multi_agent", "heuristic"})
        if body["runtime"] == "multi_agent":
            self.assertIn("product_loop", body)
            self.assertIn("vllm_ready", body["product_loop"])

    def test_create_and_read_snapshot_does_not_advance_state(self):
        created = self.create_game()
        game_id = created["game_id"]
        before_seq = created["state_seq"]

        first = self.client.get(f"/games/{game_id}", params={"viewer_id": 0})
        second = self.client.get(f"/games/{game_id}", params={"viewer_id": 0})

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(first.json()["state_seq"], before_seq)
        self.assertEqual(second.json()["state_seq"], before_seq)

    def test_step_is_idempotent(self):
        created = self.create_game()
        game_id = created["game_id"]
        payload = {
            "actor_id": created["pending_actor_id"],
            "action_type": "skip",
            "client_seq": created["state_seq"],
            "idempotency_key": "api-step-once",
        }

        first = self.client.post(f"/games/{game_id}/step", json=payload)
        second = self.client.post(f"/games/{game_id}/step", json=payload)

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertTrue(first.json()["accepted"])
        self.assertTrue(second.json()["accepted"])
        self.assertEqual(first.json()["server_seq"], second.json()["server_seq"])

    def test_invalid_actor_is_rejected_without_state_change(self):
        created = self.create_game()
        game_id = created["game_id"]
        expected_actor = created["pending_actor_id"]
        wrong_actor = next(pid for pid in range(5) if pid != expected_actor)

        rejected = self.client.post(
            f"/games/{game_id}/step",
            json={
                "actor_id": wrong_actor,
                "action_type": "submit",
                "client_seq": created["state_seq"],
                "idempotency_key": "api-reject-once",
            },
        )
        after = self.client.get(f"/games/{game_id}")

        self.assertEqual(rejected.status_code, 200, rejected.text)
        self.assertFalse(rejected.json()["accepted"])
        self.assertEqual(rejected.json()["server_seq"], created["state_seq"])
        self.assertEqual(after.json()["state_seq"], created["state_seq"])

    def test_auto_step_stops_for_dead_human_death_shot(self):
        created = self.client.post(
            "/games",
            json={
                "player_count": 5,
                "seed": 7,
                "mode": "play",
                "human_player_id": 0,
                "roles_override": ["werewolf", "hunter", "werewolf", "witch", "villager"],
            },
        )
        self.assertEqual(created.status_code, 200, created.text)
        game_id = created.json()["game_id"]
        game = manager.get_game(game_id)
        hunter_id = next(player.id for player in game.players.values() if player.role == RoleType.HUNTER)
        sessions[game_id].human_player_id = hunter_id
        game.phase = Phase.NIGHT_SETTLE
        game.night.wolf_target_id = hunter_id
        game.apply_action(GameAction(None, "skip"))
        self.assertEqual(game.phase, Phase.DEATH_SHOT)

        stopped = self.client.post(
            f"/games/{game_id}/auto-step",
            json={"viewer_id": hunter_id, "human_player_id": hunter_id, "max_steps": 3, "stop_for_human": True},
        )
        self.assertEqual(stopped.status_code, 200, stopped.text)
        body = stopped.json()
        self.assertEqual(body["steps"], 0)
        self.assertEqual(body["stop_reason"], "waiting_for_human_action")
        self.assertEqual(body["snapshot"]["phase"], "death_shot")
        self.assertEqual(body["snapshot"]["pending_actor_id"], hunter_id)
        self.assertEqual(body["snapshot"]["viewer_id"], hunter_id)
        self.assertFalse(body["snapshot"]["players"][hunter_id]["alive"])
        self.assertTrue(body["snapshot"]["target_candidates"])

    def test_legacy_actions_endpoint_returns_snapshot(self):
        created = self.create_game()
        game_id = created["game_id"]
        response = self.client.post(
            f"/games/{game_id}/actions",
            json={
                "actor_id": created["pending_actor_id"],
                "action_type": "skip",
                "client_seq": created["state_seq"],
                "idempotency_key": "legacy-action",
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIn("game_id", body)
        self.assertIn("state_seq", body)
        self.assertNotIn("accepted", body)


if __name__ == "__main__":
    unittest.main()
