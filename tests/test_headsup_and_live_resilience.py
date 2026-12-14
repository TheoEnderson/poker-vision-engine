"""
tests/test_headsup_and_live_resilience.py
Validação determinística das melhorias de estabilidade do modo `--live` e
inteligência estratégica GTO para duelos Heads-Up (1v1):

1. Anti-travamento OCR/CDP:
   - Rejeição de palavras do terminal sobreposto contendo 'ment' ('investimento',
     'incremento', 'reconhecimento', 'encerramento') na busca de `The_Ment_End`.
   - Timeouts explícitos seguros em `_safe_ocr_string` / `_safe_ocr_data`.
   - Fechamento garantido de WebSocket CDP em caso de timeout de `recv()`.
   - Autorrecuperação automática de `hero_coords` obsoleto sem exigir `Ctrl+C`.

2. Estratégia Heads-Up 1v1 (`num_opponents == 1`) & Mistura GTO Determinística:
   - Normalização posicional 1v1 (`UTG`/`MP`/`CO` geométrico 6-max -> `BB` fechando ação).
   - Defesa/ataque lucrativo no pré-flop 1v1 (`A5o`, `A4o`, `A3o`, `J7s`, `Q3o` vs min-open,
     e fold disciplinado de `Q3o` vs 3-bet e de lixo real `72o`, `83o`, `85o`, `J2o`).
   - Defesa pós-flop MDF contra c-bet de meio pote com pares feitos e EV+ (`2c Qc` em `Kd 3d 2s`,
     `9s 9d` em `2d Ac 8d`), mantendo fold em underpair com EV- (`3d 3c` vs 67% pote em `2d 8s Ah`).
   - Mistura GTO determinística por naipe/contexto: 100% estável entre frames idênticos, mas
     genuinamente imprevisível (`CALL` + `RAISE`) ao longo das combinações de naipes no 1v1.
"""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

import numpy as np

import main as main_mod
from main import PokerAnalyticsApp, run_live
from src.engine.blueprint import PreflopBlueprint, normalize_heads_up_position
from src.engine.risk_engine import make_decision
from src.ocr.ocr_reader import _is_hero_identifier_token, _safe_ocr_data, _safe_ocr_string
from src.vision import vision


class TestLiveLoopAntiFreezeAndSelfHealing(unittest.TestCase):
    def test_hero_identifier_filter_rejects_portuguese_terminal_ment_words(self):
        id_clean = "thementend"
        distinctive = ["ment"]

        # Identificadores legítimos do Hero (completos, parciais ou com leve ruído OCR)
        for valid_tok in ("the_ment_end", "TheMentEnd", "ment", "Ment_", "mcnt_thementend"):
            with self.subTest(valid_tok=valid_tok):
                self.assertTrue(_is_hero_identifier_token(valid_tok, id_clean, distinctive))

        # Palavras da janela do terminal sobreposta que antes disparavam dezenas de chamadas OCR
        for terminal_word in (
            "investimento",
            "incremento",
            "reconhecimento",
            "encerramento",
            "pagamento",
            "momentos",
            "atualmente",
            "ferramenta",
        ):
            with self.subTest(terminal_word=terminal_word):
                self.assertFalse(_is_hero_identifier_token(terminal_word, id_clean, distinctive))

    def test_safe_ocr_wrappers_catch_timeouts_without_hanging(self):
        dummy = np.zeros((30, 80, 3), dtype=np.uint8)
        with patch("src.ocr.ocr_reader.pytesseract.image_to_string", side_effect=RuntimeError("Tesseract timeout")):
            self.assertEqual(_safe_ocr_string(dummy, config="--psm 6", timeout=0.5), "")

        with patch("src.ocr.ocr_reader.pytesseract.image_to_data", side_effect=TimeoutError("Timed out")):
            res = _safe_ocr_data(dummy, timeout=0.5)
            self.assertEqual(res["text"], [])

    def test_grab_screen_cdp_closes_websocket_on_recv_timeout(self):
        vision._cdp_unavailable_until = 0.0
        mock_resp = MagicMock()
        mock_resp.json.return_value = [
            {
                "type": "page",
                "url": "https://www.replaypoker.com/play/table/123",
                "webSocketDebuggerUrl": "ws://localhost:9222/devtools/page/1",
            }
        ]
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = TimeoutError("CDP recv timed out")

        with patch("src.vision.vision.requests.get", return_value=mock_resp), \
             patch("src.vision.vision.websocket.create_connection", return_value=mock_ws):
            frame = vision.grab_screen_cdp()

        self.assertIsNone(frame)
        mock_ws.close.assert_called_once()

    def test_stale_hero_coords_auto_heals_on_hero_turn_without_ctrl_c(self):
        stale_box = {"left": 1100, "top": 420, "width": 160, "height": 58}
        new_box = {"left": 1461, "top": 424, "width": 168, "height": 58}
        seen_hints = []
        frame_idx = {"n": 0}

        def fake_grab():
            frame_idx["n"] += 1
            if frame_idx["n"] > 4:
                raise KeyboardInterrupt()
            return np.zeros((1080, 1920, 3), dtype=np.uint8)

        def fake_find_hero(frame, **kwargs):
            hint = kwargs.get("hero_coords_hint")
            diag = kwargs.get("diagnostics")
            seen_hints.append(hint)
            if frame_idx["n"] == 1:
                # Primeiro frame trava um assento inicial
                return (["3s", "Ks"], stale_box)
            if hint == stale_box:
                # Janela/assento deslocou: falha no assento antigo, mas há candidato aberto na mesa
                if isinstance(diag, dict):
                    diag["rejection"] = "NO_CANDIDATE_AT_KNOWN_SEAT"
                    diag["unmatched_open_candidates"] = 1
                return ([], None)
            # Após autorrecuperação (hint=None), readquire imediatamente o novo assento!
            return (["Qc", "As"], new_box)

        active_turn = {
            "is_hero_turn": True,
            "bet_to_call": 0.0,
            "action_type": "CHECK",
            "available_actions": ["FOLD", "CHECK", "RAISE"],
        }

        buf = io.StringIO()
        with patch("main.grab_screen", side_effect=fake_grab), \
             patch("main.find_and_detect_hero_cards", side_effect=fake_find_hero), \
             patch("main.detect_board", return_value=["Vazio"] * 5), \
             patch("main.extract_pot", return_value=200.0), \
             patch("main.extract_hand_identity", side_effect=[("100", "99"), ("101", "100"), ("101", "100"), ("101", "100")]), \
             patch("main.detect_turn_and_bet_to_call", return_value=active_turn), \
             patch("main.extract_hero_position", return_value="BB"), \
             patch("main.extract_hero_stack", return_value=10434.0), \
             patch("main.detect_active_opponents", return_value=3), \
             patch("main.calculate_equity", return_value=(30.0, 4.0, 66.0, 32.0, 0.01)), \
             patch("main.time.sleep"), \
             redirect_stdout(buf):
            run_live(poll_interval=0.01)

        # Frame 1: None -> trava stale_box
        # Frames 2 e 3: usa stale_box, detecta 2 falhas consecutivas com turno ativo -> limpa hero_coords!
        # Frame 4: hint volta a ser None automaticamente e readquire new_box sem Ctrl+C!
        self.assertEqual(seen_hints, [None, stale_box, stale_box, None])


class TestHeadsUp1v1StrategyAndMixing(unittest.TestCase):
    def test_heads_up_position_normalization_maps_6max_utg_mp_co_to_bb(self):
        for raw_pos in ("UTG", "MP", "CO", "SB", "BB"):
            self.assertEqual(normalize_heads_up_position(raw_pos, 30.0, 70.0, 3195.0), "BB")
        self.assertEqual(normalize_heads_up_position("BTN", 10.0, 30.0, 3225.0), "BTN")
        # Pote 30, Call 10 (25% pot odds, 0.5 BB para completar 1.5 BB) antes do template D fixar
        self.assertEqual(normalize_heads_up_position("Desconhecida", 10.0, 30.0, 3225.0), "BTN")

        # Dashboard renderiza BB (1v1 Heads-Up) em vez de UTG (estimativa 6-max) quando OPONENTES == 1
        app = PokerAnalyticsApp(hero_cards=["3d", "3c"], hero_stack=3195.0, num_opponents=1, auto_detect_hero=False)
        app.hero_position = "UTG"
        app._position_basis = "geometria 6-max; ocupação dos assentos não confirmada"
        out = io.StringIO()
        with patch("main.calculate_equity", return_value=(45.1, 1.0, 53.9, 45.6, 0.01)), redirect_stdout(out):
            app.process_cards(["Vazio"] * 5, pot_size=70.0, bet_to_call=30.0, show_dashboard=True)
        self.assertIn("BB (1v1 Heads-Up)", out.getvalue())

    def test_real_session_heads_up_preflop_profitable_hands_play_and_trash_folds(self):
        # 1. A5o no BTN (Pote 30, Call 10, Equity 49.59%) -> JOGA (RAISE ou CALL), nunca FOLD!
        a5o = make_decision(
            p_win=47.49, p_lose=48.31, p_tie=4.20, equity=49.59,
            pot_size=30.0, bet_to_call=10.0, hero_stack=3155.0,
            state="PRE_FLOP", hero_cards=["5d", "As"], board_cards=[],
            num_opponents=1, hero_position="BTN",
        )
        self.assertIn(a5o["action"], ("CALL", "RAISE"))

        # 2. A4o rotulado UTG pelo layout 6-max (na verdade BB 1v1 contra min-raise, Pote 70, Call 30, Equity 48.63%)
        a4o = make_decision(
            p_win=45.80, p_lose=48.54, p_tie=5.66, equity=48.63,
            pot_size=70.0, bet_to_call=30.0, hero_stack=3200.0,
            state="PRE_FLOP", hero_cards=["Ac", "4d"], board_cards=[],
            num_opponents=1, hero_position="UTG",
        )
        self.assertIn(a4o["action"], ("CALL", "RAISE"))
        self.assertIn("BB 1v1", a4o["reason"])

        # 3. A3o no BB 1v1 (rotulado UTG, Pote 70, Call 30, Equity 46.81%) -> DEFENDE
        a3o = make_decision(
            p_win=43.94, p_lose=50.32, p_tie=5.74, equity=46.81,
            pot_size=70.0, bet_to_call=30.0, hero_stack=3259.0,
            state="PRE_FLOP", hero_cards=["3s", "Ac"], board_cards=[],
            num_opponents=1, hero_position="UTG",
        )
        self.assertIn(a3o["action"], ("CALL", "RAISE"))

        # 4. J7s no BB 1v1 (rotulado UTG, Pote 70, Call 30, Equity 39.22%) -> DEFENDE
        j7s = make_decision(
            p_win=37.42, p_lose=58.98, p_tie=3.60, equity=39.22,
            pot_size=70.0, bet_to_call=30.0, hero_stack=3135.0,
            state="PRE_FLOP", hero_cards=["Js", "7s"], board_cards=[],
            num_opponents=1, hero_position="UTG",
        )
        self.assertIn(j7s["action"], ("CALL", "RAISE"))

        # 5. Q3o no BTN: joga barato em Pote 30 / Call 10, mas FOLDA disciplinadamente contra 3-bet (Pote 100 / Call 60)
        q3o_open = make_decision(
            p_win=38.37, p_lose=58.32, p_tie=3.31, equity=40.02,
            pot_size=30.0, bet_to_call=10.0, hero_stack=3225.0,
            state="PRE_FLOP", hero_cards=["Qh", "3d"], board_cards=[],
            num_opponents=1, hero_position="BTN",
        )
        self.assertIn(q3o_open["action"], ("CALL", "RAISE"))

        q3o_vs_3bet = make_decision(
            p_win=38.37, p_lose=58.32, p_tie=3.31, equity=40.02,
            pot_size=100.0, bet_to_call=60.0, hero_stack=3215.0,
            state="PRE_FLOP", hero_cards=["Qh", "3d"], board_cards=[],
            num_opponents=1, hero_position="BTN",
        )
        self.assertEqual(q3o_vs_3bet["action"], "FOLD")

        # 6. Lixo genuíno continua foldando no 1v1 (72o no BTN; 83o, 85o e J2o contra raise no BB)
        for trash_cards, pot, call, eq, pos in (
            (["7s", "2c"], 30.0, 10.0, 29.39, "BTN"),
            (["8s", "3h"], 70.0, 30.0, 28.17, "UTG"),
            (["8c", "5s"], 70.0, 30.0, 31.52, "UTG"),
            (["2d", "Jc"], 70.0, 30.0, 32.06, "UTG"),
        ):
            with self.subTest(trash=trash_cards):
                res = make_decision(
                    p_win=eq - 1.0, p_lose=101.0 - eq, p_tie=0.0, equity=eq,
                    pot_size=pot, bet_to_call=call, hero_stack=3100.0,
                    state="PRE_FLOP", hero_cards=trash_cards, board_cards=[],
                    num_opponents=1, hero_position=pos,
                )
                self.assertEqual(res["action"], "FOLD")

    def test_real_session_heads_up_postflop_mdf_defends_positive_ev_pairs_and_folds_negative_ev(self):
        # 1. 2c Qc em Kd 3d 2s (Um Par, Pote 80, Call 40, Equity 39.63% > 33.33% Pot Odds, EV +7.56) -> CALL
        q2_pair = make_decision(
            p_win=39.10, p_lose=59.84, p_tie=1.06, equity=39.63,
            pot_size=80.0, bet_to_call=40.0, hero_stack=3225.0,
            state="FLOP", hero_cards=["2c", "Qc"], board_cards=["Kd", "3d", "2s"],
            num_opponents=1, hero_position="BTN",
        )
        self.assertEqual(q2_pair["action"], "CALL")
        self.assertEqual(q2_pair["recommended_amount"], 40.0)

        # 2. 9s 9d em 2d Ac 8d (2º Par 99, Pote 700, Call 350, Equity 44.05% > 33.33% Pot Odds, EV +112.52) -> CALL
        p99 = make_decision(
            p_win=43.90, p_lose=55.80, p_tie=0.30, equity=44.05,
            pot_size=700.0, bet_to_call=350.0, hero_stack=3500.0,
            state="FLOP", hero_cards=["9s", "9d"], board_cards=["2d", "Ac", "8d"],
            num_opponents=1, hero_position="BTN",
        )
        self.assertEqual(p99["action"], "CALL")
        self.assertEqual(p99["recommended_amount"], 350.0)

        # 3. 3d 3c em 2d 8s Ah contra bet pesada (Pote 300, Call 200, Equity 31.41% < 40.00% Pot Odds, EV -42.95) -> FOLD
        p33_neg = make_decision(
            p_win=31.35, p_lose=68.53, p_tie=0.12, equity=31.41,
            pot_size=300.0, bet_to_call=200.0, hero_stack=3165.0,
            state="FLOP", hero_cards=["3d", "3c"], board_cards=["2d", "8s", "Ah"],
            num_opponents=1, hero_position="UTG",
        )
        self.assertEqual(p33_neg["action"], "FOLD")

    def test_heads_up_context_seeded_mixing_is_unpredictable_across_hands_yet_stable_per_frame(self):
        # 1. Estabilidade absoluta entre frames idênticos (zero flicker no modo --live)
        actions_same_frame = {
            make_decision(
                p_win=47.5, p_lose=48.3, p_tie=4.2, equity=49.6,
                pot_size=30.0, bet_to_call=10.0, hero_stack=3155.0,
                state="PRE_FLOP", hero_cards=["5d", "As"], board_cards=[],
                num_opponents=1, hero_position="BTN",
            )["action"]
            for _ in range(15)
        }
        self.assertEqual(len(actions_same_frame), 1)

        # 2. Variedade real entre as 12 combinações offsuit de A3o no BTN 1v1 (mistura RAISE e CALL)
        suits = ("s", "h", "d", "c")
        observed_actions = set()
        for s1 in suits:
            for s2 in suits:
                if s1 == s2:
                    continue
                act = make_decision(
                    p_win=45.0, p_lose=51.0, p_tie=4.0, equity=47.0,
                    pot_size=30.0, bet_to_call=10.0, hero_stack=3000.0,
                    state="PRE_FLOP", hero_cards=[f"A{s1}", f"3{s2}"], board_cards=[],
                    num_opponents=1, hero_position="BTN",
                )["action"]
                observed_actions.add(act)
        self.assertEqual(observed_actions, {"CALL", "RAISE"})


if __name__ == "__main__":
    unittest.main()
