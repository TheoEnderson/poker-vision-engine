"""
tests/test_openspiel_decision_engine.py
Suíte de validação matemática e estratégica da integração com Google DeepMind OpenSpiel:
1. Equivalência numérica exata (<1e-12) entre o `DCFRSolver` nativo rápido do PAE e o
   `discounted_cfr.DCFRSolver` oficial do OpenSpiel (`pyspiel`), auditado via `exploitability.nash_conv`.
2. Eliminação de clarividência do vilão (seleção adversa em subjogos de informação imperfeita,
   conservação exata de EV/equity, controle de pote com bluff-catchers e ajuste multiway).
3. Classificação isomórfica das 169 mãos pré-flop, sensibilidade posicional 6-max (UTG vs BTN,
   posição desconhecida neutra sem assumir BTN/CO), determinismo e correção do spot real `A8s`.
"""

import math
import tempfile
import time
import unittest
from pathlib import Path

from src.engine.blueprint import PreflopBlueprint
from src.engine.cfr_solver import CFRSolver, DCFRSolver, SubgameRangeProfile
from src.engine.game_tree import GameNode, GameTreeBuilder
from src.engine.openspiel_adapter import (
    HAS_OPENSPIEL,
    compute_subgame_nash_conv,
    solve_with_openspiel_dcfr,
)
from src.engine.preflop_tier import (
    ALL_169_HANDS,
    HAND_169_PERCENTILE,
    canonicalize_hand,
    get_hand_playability_score,
)
from src.engine.risk_engine import make_decision
from src.engine.train_blueprint import train_openspiel_blueprint


@unittest.skipUnless(HAS_OPENSPIEL, "Requer open-spiel instalado no ambiente")
class TestOpenSpielEquivalenceAndNashConv(unittest.TestCase):
    def test_native_dcfr_matches_openspiel_dcfr_to_machine_precision(self):
        root = GameTreeBuilder(max_depth_per_street=1).build_tree(
            GameNode(
                player=0,
                pot_size=100.0,
                hero_stack=400.0,
                villain_stack=400.0,
                board_cards=["As", "Kd", "7h", "2c", "9s"],
                current_street="RIVER",
                bet_to_call=30.0,
            )
        )
        profile = SubgameRangeProfile.from_context(
            equity=62.0,
            street="RIVER",
            pot_size=100.0,
            bet_to_call=30.0,
            num_opponents=1,
        )

        pae_solver = DCFRSolver(alpha=1.5, beta=0.0, gamma=2.0)
        pae_strat = pae_solver.solve(root, ["Ah", "Qh"], 62.0, iterations=30, subgame_profile=profile)
        pae_full = pae_solver.get_full_subgame_policy(root, profile)
        pae_nash_conv = compute_subgame_nash_conv(root, profile, pae_full)

        osp_strat, osp_nash_conv = solve_with_openspiel_dcfr(
            root, profile, iterations=30, alpha=1.5, beta=0.0, gamma=2.0
        )

        self.assertEqual(set(pae_strat.keys()), set(osp_strat.keys()))
        for action in pae_strat:
            self.assertAlmostEqual(pae_strat[action], osp_strat[action], delta=1e-12)
        self.assertAlmostEqual(pae_nash_conv, osp_nash_conv, delta=1e-11)
        # Em 30 iterações de DCFR num subjogo de 900 fichas em jogo (pote 100 + stacks 400/400), NashConv < 2 fichas
        self.assertLess(pae_nash_conv, 2.0)

    def test_dcfr_nash_conv_decreases_rapidly_with_iterations(self):
        root = GameTreeBuilder(max_depth_per_street=1).build_tree(
            GameNode(
                player=0,
                pot_size=80.0,
                hero_stack=300.0,
                villain_stack=300.0,
                board_cards=["Qs", "Jh", "4c", "8d", "2s"],
                current_street="RIVER",
                bet_to_call=0.0,
            )
        )
        profile = SubgameRangeProfile.from_context(equity=55.0, street="RIVER", pot_size=80.0, bet_to_call=0.0)

        nash_convs = []
        for iters in (2, 10, 30, 80):
            solver = DCFRSolver()
            solver.solve(root, ["Qd", "Ts"], 55.0, iterations=iters, subgame_profile=profile)
            nc = compute_subgame_nash_conv(root, profile, solver.get_full_subgame_policy(root, profile))
            nash_convs.append(nc)

        self.assertLess(nash_convs[1], nash_convs[0])
        self.assertLess(nash_convs[2], nash_convs[1])
        self.assertLess(nash_convs[3], nash_convs[2])
        self.assertLess(nash_convs[-1], 0.25)

    def test_preflop_blueprint_trainer_verifies_low_nash_conv_with_openspiel(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "gto_test.json"
            payload = train_openspiel_blueprint(str(out_file), iterations=120)
            self.assertTrue(out_file.exists())
            metrics = payload["metadata"]["nash_conv_by_regime"]
            for regime, nc in metrics.items():
                with self.subTest(regime=regime):
                    self.assertLess(nc, 0.05)


class TestImperfectInformationSubgamePhysics(unittest.TestCase):
    def test_equity_matrix_conserves_exact_monte_carlo_equity_and_adverse_selection(self):
        for equity in (12.5, 33.33, 50.0, 74.2, 95.0):
            profile = SubgameRangeProfile.from_context(
                equity=equity, street="FLOP", pot_size=120.0, bet_to_call=40.0, num_opponents=2, outs=8
            )
            row = profile.equity_matrix[profile.hero_bucket]
            # 1. Conservação exata da equidade marginal contra o range a priori do vilão
            marginal_eq = math.fsum(w * m for w, m in zip(profile.villain_priors, row)) * 100.0
            self.assertAlmostEqual(marginal_eq, equity, delta=1e-11)
            # 2. Seleção adversa estrita: contra buckets mais fortes do vilão, a equidade do Hero cai
            for i in range(len(row) - 1):
                self.assertGreater(row[i], row[i + 1])

    def test_community_royal_flush_tie_preserves_flat_pot_share(self):
        profile = SubgameRangeProfile.from_context(
            equity=25.0, street="RIVER", pot_size=100.0, bet_to_call=20.0, num_opponents=3, p_tie=100.0
        )
        for row in profile.equity_matrix:
            for cell in row:
                self.assertAlmostEqual(cell, 0.25, delta=1e-15)

    def test_bluff_catcher_controls_pot_while_nuts_raises_and_air_folds(self):
        board = ["As", "Kd", "9c", "4h", "2s"]
        # Bluff-catcher médio (42% equity pagando 20 num pote de 100 -> pot odds 16.7%): CALL, não shove!
        bluff_catcher = make_decision(
            p_win=42.0, p_lose=58.0, p_tie=0.0,
            pot_size=100.0, bet_to_call=20.0, hero_stack=500.0,
            state="RIVER", hero_cards=["Kh", "Qd"], board_cards=board, equity=42.0, num_opponents=1
        )
        self.assertEqual(bluff_catcher["action"], "CALL")

        # Mão monstro (97% equity, ex: top set AA no river): extrai valor com RAISE / ALL-IN!
        monster = make_decision(
            p_win=97.0, p_lose=3.0, p_tie=0.0,
            pot_size=100.0, bet_to_call=20.0, hero_stack=300.0,
            state="RIVER", hero_cards=["Ah", "Ad"], board_cards=board, equity=97.0, num_opponents=1
        )
        self.assertIn(monster["action"], ("RAISE", "ALL-IN"))

        # Lixo puro enfrentando aposta no river (4% equity): FOLD!
        air = make_decision(
            p_win=4.0, p_lose=96.0, p_tie=0.0,
            pot_size=100.0, bet_to_call=50.0, hero_stack=500.0,
            state="RIVER", hero_cards=["6h", "5h"], board_cards=board, equity=4.0, num_opponents=1
        )
        self.assertEqual(air["action"], "FOLD")

    def test_multiway_skews_villain_field_toward_stronger_hands(self):
        hu = SubgameRangeProfile.from_context(equity=50.0, street="FLOP", pot_size=60.0, bet_to_call=0.0, num_opponents=1)
        mw = SubgameRangeProfile.from_context(equity=50.0, street="FLOP", pot_size=60.0, bet_to_call=0.0, num_opponents=4)
        # No pote com 4 oponentes, a probabilidade do campo ter um bucket forte (topo) é maior que no HU
        self.assertGreater(mw.villain_priors[-1], hu.villain_priors[-1])
        self.assertLess(mw.villain_priors[0], hu.villain_priors[0])


class TestPreflop169And6MaxGTO(unittest.TestCase):
    def test_169_canonical_classes_and_suit_isomorphism(self):
        self.assertEqual(len(ALL_169_HANDS), 169)
        self.assertEqual(len(HAND_169_PERCENTILE), 169)
        self.assertEqual(canonicalize_hand(["8h", "Ah"]), "A8s")
        self.assertEqual(canonicalize_hand(["As", "8s"]), "A8s")
        self.assertEqual(canonicalize_hand(["10c", "Kc"]), "KTs")
        self.assertEqual(canonicalize_hand(["10c", "Ks"]), "KTo")
        self.assertEqual(canonicalize_hand(["Qd", "Qc"]), "QQ")

        # Ordenação GTO fundamental
        order = ["AA", "KK", "QQ", "AKs", "JJ", "KQs", "A8s", "22", "76s", "K4o", "72o"]
        scores = [get_hand_playability_score(h) for h in order]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_a8_suited_facing_small_preflop_raise_does_not_fold(self):
        """Caso real relatado: Ah 8h com stack 4355 enfrentando call de 10 num pote de 25 não pode foldar."""
        decision = make_decision(
            p_win=22.5, p_lose=75.5, p_tie=2.0, equity=23.5,
            pot_size=25.0, bet_to_call=10.0, hero_stack=4355.0,
            state="PRE_FLOP", hero_cards=["Ah", "8h"], board_cards=[],
            num_opponents=4, hero_position="Desconhecida"
        )
        self.assertNotEqual(decision["action"], "FOLD")
        self.assertIn(decision["action"], ("CALL", "RAISE"))
        self.assertIn("A8s", decision["reason"])

    def test_position_sensitivity_btn_wider_than_utg_and_unknown_never_assumes_btn(self):
        # 76s enfrentando open padrão: BTN joga mais solto que UTG; Desconhecida iguala MP (conservador)
        strat_utg = PreflopBlueprint.get_strategy(
            3, 6.0, 20.0, hero_cards=["7s", "6s"], position="UTG", pot_size=15.0, hero_stack=300.0
        )
        strat_mp = PreflopBlueprint.get_strategy(
            3, 6.0, 20.0, hero_cards=["7s", "6s"], position="MP", pot_size=15.0, hero_stack=300.0
        )
        strat_unknown = PreflopBlueprint.get_strategy(
            3, 6.0, 20.0, hero_cards=["7s", "6s"], position="Desconhecida", pot_size=15.0, hero_stack=300.0
        )
        strat_btn = PreflopBlueprint.get_strategy(
            3, 6.0, 20.0, hero_cards=["7s", "6s"], position="BTN", pot_size=15.0, hero_stack=300.0
        )
        self.assertEqual(strat_unknown, strat_mp)
        self.assertGreater(strat_btn.get("CALL", 0.0), strat_utg.get("CALL", 0.0))

    def test_realtime_latency_budget(self):
        t0 = time.perf_counter()
        res = make_decision(
            p_win=58.0, p_lose=40.0, p_tie=2.0, equity=59.0,
            pot_size=80.0, bet_to_call=25.0, hero_stack=400.0,
            state="TURN", hero_cards=["Ah", "Jh"], board_cards=["As", "9d", "4c", "2h"],
            num_opponents=1, hero_position="BTN"
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIn(res["action"], ("CALL", "RAISE"))
        self.assertLess(elapsed_ms, 80.0)


if __name__ == "__main__":
    unittest.main()
