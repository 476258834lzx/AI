import unittest

from lyingman.engine import Camp, GameAction, Phase, RoleType, WerewolfGame


def make_game(roles):
    names = [f"P{i}" for i in range(len(roles))]
    return WerewolfGame.create(len(roles), player_names=names, roles_override=list(roles), seed=1)


class EngineRulesTest(unittest.TestCase):
    def advance_until(self, game, phase, limit=80):
        for _ in range(limit):
            if game.phase == phase:
                return
            actor = game.abilities.action_actor()
            if game.phase == Phase.CUPID_LINK:
                game.apply_action(GameAction(actor, "submit", target_ids=[1, 2]))
            elif game.phase == Phase.WILD_CHILD_IDOL:
                game.apply_action(GameAction(actor, "submit", target_id=1))
            elif game.phase == Phase.WOLF_CHAT:
                candidates = game.abilities.wolf_target_candidates()
                game.apply_action(GameAction(actor, "submit", target_id=candidates[0] if candidates else None, content="刀这里"))
            else:
                game.apply_action(GameAction(actor, "skip"))
        self.fail(f"phase {phase} not reached, current={game.phase}")

    def test_import_is_dependency_light(self):
        import lyingman
        self.assertTrue(hasattr(lyingman, "WerewolfGame"))

    def test_role_config_supports_5_to_15_players(self):
        for player_count in range(5, 16):
            with self.subTest(player_count=player_count):
                game = WerewolfGame.create(player_count, seed=player_count)
                self.assertEqual(len(game.players), player_count)
                self.assertNotEqual(game.phase, Phase.SETUP)

    def test_snapshot_hides_roles_and_wolf_chat_by_viewer(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        self.advance_until(game, Phase.WOLF_CHAT)
        wolf_actor = game.abilities.action_actor()
        target = game.abilities.wolf_target_candidates()[0]
        game.apply_action(GameAction(wolf_actor, "submit", target_id=target, content="今晚先讨论这个位置。"))

        wolf_id = next(p.id for p in game.players.values() if p.meta.is_wolf)
        non_wolf_id = next(p.id for p in game.players.values() if not p.meta.is_wolf)
        non_wolf_snapshot = game.to_snapshot(non_wolf_id)
        self.assertEqual(non_wolf_snapshot.players[non_wolf_id].role, game.players[non_wolf_id].meta.display_name)
        self.assertTrue(all(view.role is None for view in non_wolf_snapshot.players if view.id != non_wolf_id))
        self.assertEqual(non_wolf_snapshot.wolf_chat_records, [])

        wolf_snapshot = game.to_snapshot(wolf_id)
        visible_wolf_roles = [view.role for view in wolf_snapshot.players if game.players[view.id].meta.is_wolf]
        self.assertTrue(all(role is not None for role in visible_wolf_roles))
        self.assertGreaterEqual(len(wolf_snapshot.wolf_chat_records), 1)

    def test_witch_knows_knife_only_before_antidote_used_and_guardian_never_knows(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.GUARDIAN, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        self.advance_until(game, Phase.WITCH_HEAL)
        witch_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        guard_id = next(p.id for p in game.players.values() if p.role == RoleType.GUARDIAN)
        self.assertIn("今晚刀口", game.to_snapshot(witch_id).private_message)
        self.assertNotIn("今晚刀口", game.to_snapshot(guard_id).private_message)
        knife = game.night.wolf_target_id
        game.apply_action(GameAction(witch_id, "submit", target_id=knife))
        self.assertFalse(game.resources.witch_antidote_available)
        self.assertNotIn("今晚刀口", game.to_snapshot(witch_id).private_message)

    def test_evil_knight_cannot_self_destruct_and_is_night_immune(self):
        roles = [RoleType.EVIL_KNIGHT, RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        evil_id = next(p.id for p in game.players.values() if p.role == RoleType.EVIL_KNIGHT)
        game.phase = Phase.DAY_SPEECH
        self.assertFalse(game.abilities.can_self_destruct(evil_id))
        game.players[evil_id].alive = True
        game.phase = Phase.NIGHT_SETTLE
        game.night.witch_poison_target_id = evil_id
        game.apply_action(GameAction(None, "skip"))
        self.assertTrue(game.players[evil_id].alive)

    def test_witch_poisoning_evil_knight_kills_witch_not_evil_knight(self):
        roles = [RoleType.EVIL_KNIGHT, RoleType.WITCH, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        self.advance_until(game, Phase.WITCH_POISON)
        evil_id = next(p.id for p in game.players.values() if p.role == RoleType.EVIL_KNIGHT)
        witch_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        self.assertIn(evil_id, game.abilities.target_candidates(witch_id))

        game.apply_action(GameAction(witch_id, "submit", target_id=evil_id))
        self.advance_until(game, Phase.NIGHT_SETTLE)
        game.apply_action(GameAction(None, "skip"))

        self.assertTrue(game.players[evil_id].alive)
        self.assertFalse(game.players[witch_id].alive)
        self.assertEqual(game.death_causes[witch_id].value, "evil_knight_retaliate")

    def test_control_is_fast_path_to_wolf_win_reason(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.VILLAGER, RoleType.VILLAGER]
        game = make_game(roles)
        for p in game.players.values():
            p.alive = p.role in {RoleType.WEREWOLF, RoleType.PROPHET}
        game._check_winner()
        self.assertEqual(game.winner, "wolf")
        self.assertIn("控票快捷判定", game.winner_reason)

    def test_under_nine_city_win(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        for p in game.players.values():
            if p.meta.base_camp == Camp.GOOD:
                p.alive = False
        game._check_winner()
        self.assertEqual(game.winner, "wolf")
        self.assertIn("屠城", game.winner_reason)

    def test_nine_or_more_edge_win(self):
        roles = [
            RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.WEREWOLF,
            RoleType.PROPHET, RoleType.WITCH, RoleType.HUNTER,
            RoleType.VILLAGER, RoleType.VILLAGER, RoleType.VILLAGER,
        ]
        game = make_game(roles)
        for p in game.players.values():
            if p.meta.is_god:
                p.alive = False
        game._check_winner()
        self.assertEqual(game.winner, "wolf")
        self.assertIn("屠边", game.winner_reason)


    def test_lovers_know_each_other_identity(self):
        roles = [RoleType.CUPID, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        cupid = next(p.id for p in game.players.values() if p.role == RoleType.CUPID)
        wolf = next(p.id for p in game.players.values() if p.role == RoleType.WEREWOLF)
        prophet = next(p.id for p in game.players.values() if p.role == RoleType.PROPHET)
        game.relations.cupid_id = cupid
        game.relations.lovers = {wolf: prophet, prophet: wolf}
        game.relations.love_chain_type = "人狼链"

        wolf_message = game.to_snapshot(wolf).private_message
        prophet_message = game.to_snapshot(prophet).private_message

        self.assertIn("身份是", wolf_message)
        self.assertIn("预言家", wolf_message)
        self.assertIn("狼人", prophet_message)

    def test_human_wolf_lovers_third_party_control(self):
        roles = [
            RoleType.CUPID, RoleType.WEREWOLF, RoleType.PROPHET,
            RoleType.WEREWOLF, RoleType.VILLAGER, RoleType.WITCH,
            RoleType.HUNTER,
        ]
        game = make_game(roles)
        cupid = next(p.id for p in game.players.values() if p.role == RoleType.CUPID)
        wolf_lover = next(p.id for p in game.players.values() if p.role == RoleType.WEREWOLF)
        human_lover = next(p.id for p in game.players.values() if p.role == RoleType.PROPHET)
        game.relations.cupid_id = cupid
        game.relations.lovers = {wolf_lover: human_lover, human_lover: wolf_lover}
        game.relations.love_chain_type = "人狼链"
        for p in game.players.values():
            if p.id not in {cupid, wolf_lover, human_lover} and p.role == RoleType.WEREWOLF:
                p.alive = False
        alive_keep = {cupid, wolf_lover, human_lover, next(p.id for p in game.players.values() if p.role == RoleType.WITCH)}
        for p in game.players.values():
            p.alive = p.id in alive_keep
        game._check_winner()
        self.assertEqual(game.winner, "third_party")
        self.assertIn("人狼恋", game.winner_reason)

    def test_step_rejects_invalid_actor_without_state_change(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.GUARDIAN, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        self.advance_until(game, Phase.WITCH_HEAL)
        before_phase = game.phase
        before_seq = game.state_seq
        wrong_actor = next(p.id for p in game.players.values() if p.role == RoleType.GUARDIAN)
        result = game.step(GameAction(wrong_actor, "submit", target_id=game.night.wolf_target_id))
        self.assertFalse(result.accepted)
        self.assertEqual(game.phase, before_phase)
        self.assertEqual(game.state_seq, before_seq)

    def test_step_idempotency_replays_same_result_once(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.GUARDIAN, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        self.advance_until(game, Phase.WITCH_HEAL)
        witch_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        action = GameAction(
            witch_id,
            "submit",
            target_id=game.night.wolf_target_id,
            idempotency_key="heal-once",
            client_seq=game.state_seq,
        )
        first = game.step(action, viewer_id=witch_id)
        second = game.step(action, viewer_id=witch_id)
        self.assertTrue(first.accepted)
        self.assertIs(first, second)
        self.assertEqual(first.server_seq, second.server_seq)
        self.assertEqual(game.state_seq, first.server_seq)

    def test_client_seq_mismatch_is_rejected(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.GUARDIAN, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        before_seq = game.state_seq
        result = game.step(GameAction(game.abilities.action_actor(), "skip", client_seq=999))
        self.assertFalse(result.accepted)
        self.assertIn("client_seq mismatch", result.error)
        self.assertEqual(game.state_seq, before_seq)

    def test_witch_cannot_use_poison_after_heal_same_night(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.GUARDIAN, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        self.advance_until(game, Phase.WITCH_HEAL)
        witch_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        game.apply_action(GameAction(witch_id, "submit", target_id=game.night.wolf_target_id))
        self.assertEqual(game.phase, Phase.WITCH_POISON)
        self.assertEqual(game.abilities.target_candidates(witch_id), [])

    def test_witch_first_night_self_save_depends_on_board_size(self):
        small_roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER, RoleType.VILLAGER]
        small = make_game(small_roles)
        small_witch = next(p.id for p in small.players.values() if p.role == RoleType.WITCH)
        small.phase = Phase.WITCH_HEAL
        small.night.wolf_target_id = small_witch
        self.assertEqual(small.abilities.target_candidates(small_witch), [small_witch])

        large_roles = [
            RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.WEREWOLF,
            RoleType.WITCH, RoleType.PROPHET, RoleType.HUNTER, RoleType.GUARDIAN,
            RoleType.VILLAGER, RoleType.BOMBER,
        ]
        large = make_game(large_roles)
        large_witch = next(p.id for p in large.players.values() if p.role == RoleType.WITCH)
        large.phase = Phase.WITCH_HEAL
        large.night.wolf_target_id = large_witch
        self.assertEqual(large.abilities.target_candidates(large_witch), [])

    def test_evil_knight_poison_and_seer_check_retaliates_against_both(self):
        roles = [RoleType.EVIL_KNIGHT, RoleType.WITCH, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        evil_id = next(p.id for p in game.players.values() if p.role == RoleType.EVIL_KNIGHT)
        witch_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        seer_id = next(p.id for p in game.players.values() if p.role == RoleType.PROPHET)
        game.phase = Phase.NIGHT_SETTLE
        game.night.witch_poison_target_id = evil_id
        game.night.seer_target_id = evil_id

        game.apply_action(GameAction(None, "skip"))

        self.assertTrue(game.players[evil_id].alive)
        self.assertFalse(game.players[witch_id].alive)
        self.assertFalse(game.players[seer_id].alive)

    def test_bomber_wolf_kill_detonates_one_wolf(self):
        roles = [RoleType.WEREWOLF, RoleType.BOMBER, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        bomber_id = next(p.id for p in game.players.values() if p.role == RoleType.BOMBER)
        wolf_id = next(p.id for p in game.players.values() if p.role == RoleType.WEREWOLF)
        game.phase = Phase.NIGHT_SETTLE
        game.night.wolf_target_id = bomber_id

        game.apply_action(GameAction(None, "skip"))

        self.assertFalse(game.players[bomber_id].alive)
        self.assertFalse(game.players[wolf_id].alive)
        self.assertEqual(game.death_causes[wolf_id].value, "bomb")

    def test_bomber_poison_does_not_detonate(self):
        roles = [RoleType.WEREWOLF, RoleType.BOMBER, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        bomber_id = next(p.id for p in game.players.values() if p.role == RoleType.BOMBER)
        wolf_id = next(p.id for p in game.players.values() if p.role == RoleType.WEREWOLF)
        game.phase = Phase.NIGHT_SETTLE
        game.night.witch_poison_target_id = bomber_id

        game.apply_action(GameAction(None, "skip"))

        self.assertFalse(game.players[bomber_id].alive)
        self.assertTrue(game.players[wolf_id].alive)
        self.assertEqual(game.death_causes[bomber_id].value, "witch_poison")

    def test_bomber_vote_all_dead_is_neutral_win(self):
        roles = [RoleType.BOMBER, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        bomber_id = next(p.id for p in game.players.values() if p.role == RoleType.BOMBER)
        game.phase = Phase.DAY_VOTE
        votes = {pid: bomber_id for pid in game.players if pid != bomber_id}

        game.apply_action(GameAction(None, "submit", votes=votes))

        self.assertEqual(game.winner, "neutral")
        self.assertIn("炸弹人", game.winner_reason)
        self.assertTrue(all(not player.alive for player in game.players.values()))

    def test_rules_document_roles_do_not_include_fox_bear_or_blood_moon(self):
        role_values = {role.value for role in RoleType}
        phase_values = {phase.value for phase in Phase}

        self.assertNotIn("fox", role_values)
        self.assertNotIn("bear", role_values)
        self.assertNotIn("blood_moon", role_values)
        self.assertNotIn("fox_check", phase_values)
        self.assertNotIn("bear_roar", phase_values)

    def test_role_config_neutral_pool_matches_rules_document(self):
        from lyingman.engine.config import load_role_config
        config = load_role_config()
        self.assertEqual(set(config.neutral_role_pool), {RoleType.CUPID, RoleType.BOMBER, RoleType.WILD_CHILD, RoleType.FLUTIST})

    def test_night_death_causes_are_precise(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        wolf_target = next(p.id for p in game.players.values() if p.role == RoleType.VILLAGER)
        poison_target = next(p.id for p in game.players.values() if p.role == RoleType.PROPHET)
        game.phase = Phase.NIGHT_SETTLE
        game.night.wolf_target_id = wolf_target
        game.night.witch_poison_target_id = poison_target

        game.apply_action(GameAction(None, "skip"))

        self.assertEqual(game.death_causes[wolf_target].value, "wolf_kill")
        self.assertEqual(game.death_causes[poison_target].value, "witch_poison")

    def test_night_dead_sheriff_badge_transfer_resumes_day_flow(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        sheriff_id = next(p.id for p in game.players.values() if p.role == RoleType.PROPHET)
        heir_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        game._assign_sheriff(sheriff_id)
        game.phase = Phase.NIGHT_SETTLE
        game.night.wolf_target_id = sheriff_id

        game.apply_action(GameAction(None, "skip"))
        self.assertEqual(game.phase, Phase.BADGE_TRANSFER)
        game.apply_action(GameAction(sheriff_id, "submit", target_id=heir_id))

        self.assertEqual(game.sheriff_id, heir_id)
        self.assertEqual(game.phase, Phase.SHERIFF_ELECTION)
        self.assertEqual(game.day, 1)

    def test_day_dead_sheriff_badge_transfer_enters_next_night(self):
        roles = [RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        sheriff_id = next(p.id for p in game.players.values() if p.role == RoleType.PROPHET)
        heir_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        game._assign_sheriff(sheriff_id)
        game.phase = Phase.DAY_VOTE
        game.apply_action(GameAction(None, "submit", votes={0: sheriff_id, 1: sheriff_id, 3: sheriff_id, 4: sheriff_id}))
        self.assertEqual(game.phase, Phase.LAST_WORDS)
        game.apply_action(GameAction(sheriff_id, "submit", content="警徽给女巫"))
        self.assertEqual(game.phase, Phase.BADGE_TRANSFER)
        game.apply_action(GameAction(sheriff_id, "submit", target_id=heir_id))

        self.assertEqual(game.sheriff_id, heir_id)
        self.assertEqual(game.phase, Phase.WOLF_CHAT)
        self.assertEqual(game.day, 2)


    def test_withdraw_must_be_current_speaker(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        game.phase = Phase.SHERIFF_ELECTION
        game.apply_action(GameAction(None, "submit", target_ids=[0, 1]))
        self.assertEqual(game.current_speaker_id(), 0)

        result = game.step(GameAction(1, "withdraw", content="我想退水"))

        self.assertFalse(result.accepted)
        self.assertEqual(game.current_speaker_id(), 0)

    def test_sheriff_on_stage_withdrawn_player_still_cannot_vote_badge(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        game.phase = Phase.SHERIFF_ELECTION
        game.apply_action(GameAction(None, "submit", target_ids=[0, 1]))
        game.apply_action(GameAction(0, "withdraw", content="退水"))
        game.apply_action(GameAction(1, "submit", content="继续竞选"))

        result = game.step(GameAction(None, "submit", votes={0: 1, 2: 1, 3: 1, 4: 1}))

        self.assertFalse(result.accepted)
        self.assertIn("invalid sheriff voter", result.error)

    def test_flutist_charm_removes_vote_next_day_then_restores(self):
        roles = [RoleType.WEREWOLF, RoleType.FLUTIST, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        flutist_id = next(p.id for p in game.players.values() if p.role == RoleType.FLUTIST)
        target_ids = [p.id for p in game.players.values() if p.id != flutist_id][:2]
        game.phase = Phase.FLUTIST_CHARM

        game.apply_action(GameAction(flutist_id, "submit", target_ids=target_ids))
        self.assertTrue(set(target_ids).issubset(game.resources.flutist_charmed_ids))
        self.assertTrue(all(game.players[pid].can_vote for pid in target_ids))
        game.apply_action(GameAction(None, "skip"))

        self.assertTrue(all(not game.players[pid].can_vote for pid in target_ids))
        self.assertTrue(set(target_ids).issubset(game.resources.flutist_muted_vote_ids))
        game._advance_to_next_night()
        self.assertTrue(all(game.players[pid].can_vote for pid in target_ids))
        self.assertEqual(game.resources.flutist_muted_vote_ids, set())

    def test_hunter_death_opens_death_shot_phase_and_can_shoot(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.HUNTER, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        hunter_id = next(p.id for p in game.players.values() if p.role == RoleType.HUNTER)
        target_id = next(p.id for p in game.players.values() if p.role == RoleType.WEREWOLF)
        game.phase = Phase.NIGHT_SETTLE
        game.night.wolf_target_id = hunter_id

        game.apply_action(GameAction(None, "skip"))

        self.assertEqual(game.phase, Phase.DEATH_SHOT)
        self.assertEqual(game.current_subject_id, hunter_id)
        self.assertFalse(game.players[hunter_id].alive)
        self.assertIn(target_id, game.abilities.target_candidates(hunter_id))

        game.apply_action(GameAction(hunter_id, "submit", target_id=target_id))

        self.assertFalse(game.players[target_id].alive)
        self.assertEqual(game.death_causes[target_id].value, "hunter_shot")
        self.assertEqual(game.phase, Phase.SHERIFF_ELECTION)

    def test_hunter_poison_death_cannot_shoot(self):
        roles = [RoleType.WEREWOLF, RoleType.HUNTER, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        hunter_id = next(p.id for p in game.players.values() if p.role == RoleType.HUNTER)
        game.phase = Phase.NIGHT_SETTLE
        game.night.witch_poison_target_id = hunter_id

        game.apply_action(GameAction(None, "skip"))

        self.assertFalse(game.players[hunter_id].alive)
        self.assertNotEqual(game.phase, Phase.DEATH_SHOT)

    def test_wolf_king_voted_out_opens_death_shot_but_self_destruct_does_not(self):
        roles = [RoleType.WOLF_KING, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        wolf_king_id = next(p.id for p in game.players.values() if p.role == RoleType.WOLF_KING)
        target_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        game.phase = Phase.DAY_VOTE

        game.apply_action(GameAction(None, "submit", votes={1: wolf_king_id, 2: wolf_king_id, 3: wolf_king_id, 4: wolf_king_id}))

        self.assertEqual(game.phase, Phase.DEATH_SHOT)
        self.assertEqual(game.current_subject_id, wolf_king_id)
        game.apply_action(GameAction(wolf_king_id, "submit", target_id=target_id))
        self.assertFalse(game.players[target_id].alive)
        self.assertEqual(game.death_causes[target_id].value, "hunter_shot")

        boom_game = make_game(roles)
        boom_wolf_king_id = next(p.id for p in boom_game.players.values() if p.role == RoleType.WOLF_KING)
        boom_game.phase = Phase.DAY_SPEECH
        result = boom_game.step(GameAction(boom_wolf_king_id, "self_destruct", target_id=target_id))

        self.assertTrue(result.accepted)
        self.assertNotEqual(boom_game.phase, Phase.DEATH_SHOT)
        self.assertTrue(boom_game.players[target_id].alive)

    def test_death_shooter_does_not_auto_kill_without_choice(self):
        roles = [RoleType.WEREWOLF, RoleType.HUNTER, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        hunter_id = next(p.id for p in game.players.values() if p.role == RoleType.HUNTER)
        game.phase = Phase.NIGHT_SETTLE
        game.night.wolf_target_id = hunter_id

        game.apply_action(GameAction(None, "skip"))

        self.assertFalse(game.players[hunter_id].alive)
        self.assertEqual(len([p for p in game.players.values() if not p.alive]), 1)

    def test_human_wolf_love_chain_lone_wolf_lover_keeps_knife(self):
        roles = [RoleType.CUPID, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WEREWOLF, RoleType.WITCH, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        cupid = next(p.id for p in game.players.values() if p.role == RoleType.CUPID)
        wolf_lover = next(p.id for p in game.players.values() if p.role == RoleType.WEREWOLF)
        human_lover = next(p.id for p in game.players.values() if p.role == RoleType.PROPHET)
        game.relations.cupid_id = cupid
        game.relations.lovers = {wolf_lover: human_lover, human_lover: wolf_lover}
        game.relations.love_chain_type = "人狼链"
        for player in game.players.values():
            if player.role == RoleType.WEREWOLF and player.id != wolf_lover:
                player.alive = False
        game._start_wolf_chat()

        self.assertEqual(game.night.wolf_actor_ids, [wolf_lover])
        self.assertNotIn(human_lover, game.abilities.wolf_target_candidates())

    def test_sheriff_withdraw_keeps_player_offstage_and_without_vote(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        game.phase = Phase.SHERIFF_ELECTION
        game.apply_action(GameAction(None, "submit", target_ids=[0, 1]))
        game.apply_action(GameAction(0, "withdraw", content="退水"))
        game.apply_action(GameAction(1, "submit", content="继续竞选"))
        self.assertEqual(game.phase, Phase.SHERIFF_VOTE)
        game.apply_action(GameAction(None, "submit", votes={2: 1, 3: 1, 4: 1}))
        self.assertEqual(game.sheriff_id, 1)
        self.assertTrue(any(s.player_id == 0 and "退水" in s.content for s in game.speeches))

    def test_knight_challenge_kills_wolf_or_self(self):
        roles = [RoleType.KNIGHT, RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        knight_id = next(p.id for p in game.players.values() if p.role == RoleType.KNIGHT)
        wolf_id = next(p.id for p in game.players.values() if p.role == RoleType.WEREWOLF)
        game.phase = Phase.DAY_SPEECH
        result = game.step(GameAction(knight_id, "challenge", target_id=wolf_id))
        self.assertTrue(result.accepted)
        self.assertFalse(game.players[wolf_id].alive)
        self.assertIn(knight_id, game.resources.knight_used_ids)

    def test_white_wolf_king_self_destruct_can_take_target(self):
        roles = [RoleType.WHITE_WOLF_KING, RoleType.WEREWOLF, RoleType.WITCH, RoleType.PROPHET, RoleType.VILLAGER]
        game = make_game(roles)
        white_id = next(p.id for p in game.players.values() if p.role == RoleType.WHITE_WOLF_KING)
        target_id = next(p.id for p in game.players.values() if p.role == RoleType.WITCH)
        game.phase = Phase.DAY_SPEECH
        result = game.step(GameAction(white_id, "self_destruct", target_id=target_id))
        self.assertTrue(result.accepted)
        self.assertFalse(game.players[white_id].alive)
        self.assertFalse(game.players[target_id].alive)


    def test_public_day_vote_single_submission_waits_until_all_required_submit(self):
        roles = [RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        game.phase = Phase.DAY_VOTE
        before_seq = game.state_seq

        result = game.step(GameAction(0, "submit", votes={0: 1}))

        self.assertTrue(result.accepted)
        self.assertEqual(game.phase, Phase.DAY_VOTE)
        self.assertEqual(game.state_seq, before_seq + 1)
        self.assertEqual(result.snapshot.public_action_status.submitted_actor_ids, [0])
        self.assertIn(0, game.public_action_choices)
        self.assertEqual(game.public_action_choices[0], 1)

    def test_public_day_vote_duplicate_single_submission_is_rejected_without_advancing(self):
        roles = [RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        game.phase = Phase.DAY_VOTE
        first = game.step(GameAction(0, "submit", votes={0: 1}))
        seq_after_first = game.state_seq

        duplicate = game.step(GameAction(0, "submit", votes={0: 2}))

        self.assertTrue(first.accepted)
        self.assertFalse(duplicate.accepted)
        self.assertEqual(game.state_seq, seq_after_first)
        self.assertIn("already submitted", duplicate.error)
        self.assertEqual(game.public_action_choices[0], 1)

    def test_public_votes_force_fill_resolves_without_overwriting_existing_choice(self):
        roles = [RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        game.phase = Phase.DAY_VOTE
        game.apply_action(GameAction(0, "submit", votes={0: 1}))

        game.apply_action(GameAction(None, "submit", votes={0: 2}, extra={"auto_fill": True}))

        self.assertEqual(game.phase, Phase.LAST_WORDS)
        self.assertFalse(game.players[1].alive)
        first_vote = next(v for v in game.votes if v.voter_id == 0 and v.vote_type == "exile")
        self.assertEqual(first_vote.target_id, 1)

    def test_full_public_vote_payload_resolves_in_one_step(self):
        roles = [RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER, RoleType.GUARDIAN]
        game = make_game(roles)
        game.phase = Phase.DAY_VOTE

        game.apply_action(GameAction(None, "submit", votes={0: 1, 1: 0, 2: 0, 3: 0, 4: 0}))

        self.assertEqual(game.phase, Phase.LAST_WORDS)
        self.assertFalse(game.players[0].alive)

    def test_all_players_skip_sheriff_election_loses_badge_without_default_candidates(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        game.phase = Phase.SHERIFF_ELECTION

        game.apply_action(GameAction(None, "submit", target_ids=[]))

        self.assertTrue(game.sheriff_done)
        self.assertIsNone(game.sheriff_id)
        self.assertEqual(game.sheriff_candidate_ids, [])
        self.assertEqual(game.phase, Phase.DAY_SPEECH)

    def test_sheriff_tie_loses_badge(self):
        roles = [RoleType.WEREWOLF, RoleType.WEREWOLF, RoleType.PROPHET, RoleType.WITCH, RoleType.VILLAGER]
        game = make_game(roles)
        game.phase = Phase.SHERIFF_VOTE
        game.sheriff_candidate_ids = [0, 1]
        game.apply_action(GameAction(None, "submit", votes={2: 0, 3: 1}))
        self.assertIsNone(game.sheriff_id)
        self.assertTrue(any("警徽流失" in e.message for e in game.events))


if __name__ == "__main__":
    unittest.main()
