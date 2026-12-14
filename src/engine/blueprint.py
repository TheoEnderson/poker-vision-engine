"""
src/engine/blueprint.py
Camada 1: Blueprint Pré-Flop GTO 6-Max (169 mãos canônicas, 12 buckets de equilíbrio OpenSpiel DCFR).

Combina:
1. Tabela de equilíbrio de Nash pré-computada via Google DeepMind OpenSpiel (`openspiel_preflop_gto.json`,
   `NashConv < 0.003` em todos os 5 regimes: UNOPENED, FACING_CHEAP, FACING_OPEN, FACING_3BET, SHORT_STACK).
2. Ajuste posicional 6-max estrito (UTG, MP, CO, BTN, SB, BB; posição desconhecida tratada de forma neutra/conservadora,
   sem jamais presumir CO ou BTN).
3. Interpolação contínua entre buckets adjacentes, adaptação multiway e proteção financeira contra apostas que
   comprometem o stack.
4. Compatibilidade reversa integral com a assinatura legada `get_strategy(tier, bet_to_call, spr)` e
   `load_trained_blueprint(...)`.
"""

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.engine.cfr_solver import CFRSolver
from src.engine.preflop_tier import (
    NUM_PREFLOP_BUCKETS,
    canonicalize_hand,
    get_hand_playability_score,
    get_preflop_bucket,
)


_DEFAULT_OPENSPIEL_JSON = Path(__file__).resolve().parent / "openspiel_preflop_gto.json"

# Deslocamentos posicionais GTO 6-max sobre o quantil de jogabilidade [0, 1].
# Posição desconhecida recebe 0.0 (conservador/neutro, nunca assume BTN/CO).
POSITION_PLAYABILITY_SHIFT: Dict[str, float] = {
    "UTG": -0.045,
    "MP":   0.000,
    "CO":  +0.030,
    "BTN": +0.055,
    "SB":  -0.030,
    "BB":  +0.020,
}

_RANK_VAL_LOOKUP: Dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}


def normalize_heads_up_position(
    position: Optional[str],
    bet_to_call: float = 0.0,
    pot_size: Optional[float] = None,
    hero_stack: Optional[float] = None,
) -> str:
    """
    Normaliza a posição efetiva quando há exatamente 1 oponente ativo (`num_opponents == 1`).
    Numa mesa 6-max com 4 assentos vazios, a geometria fixa de ângulos rotula o oponente
    sentado do outro lado com o botão D como se o Hero fosse 'UTG'/'MP'/'CO'. Porém, com
    apenas 1 adversário segurando cartas, se o Hero não é o BTN, o Hero é necessariamente
    o Big Blind (BB) fechando a ação pré-flop.
    """
    pos_key = (position or "").strip().upper()
    if pos_key == "BTN":
        return "BTN"
    if pos_key in ("BB", "SB", "UTG", "MP", "CO"):
        return "BB"
    if bet_to_call > 0 and pot_size is not None and pot_size > 0:
        pot_odds_frac = bet_to_call / (pot_size + bet_to_call)
        stack = float(hero_stack) if (hero_stack is not None and hero_stack > 0) else pot_size * 20.0
        bet_stack_ratio = bet_to_call / stack
        # No 1v1 Heads-Up, completar 0.5 BB num pote de 1.5 BB (pot odds = 25.0%) é exclusivo do BTN/SB
        if 0.21 <= pot_odds_frac <= 0.265 and bet_stack_ratio <= 0.06:
            return "BTN"
    return ""


def _compute_heads_up_playability(
    hand_code: str,
    base_score: float,
    hu_pos: str,
    loose_mode: bool,
    bet_stack_ratio: float,
) -> float:
    """
    Ajusta o quantil 6-max para a física real de Heads-Up (1v1):
    Contra um único range aleatório/amplo, Ases e Reis offsuit não sofrem a severa
    dominação multiway de 5 oponentes, e conectores baixos ganham realização direta.
    """
    bonus = 0.0
    if len(hand_code) == 3 and hand_code[2] == "o":
        v1 = _RANK_VAL_LOOKUP.get(hand_code[0], 0)
        v2 = _RANK_VAL_LOOKUP.get(hand_code[1], 0)
        gap = v1 - v2 - 1
        if v1 == 14 and v2 <= 9:
            bonus += 0.14  # A2o-A9o: ~53%-61% de equidade bruta no 1v1
        elif v1 == 13 and v2 <= 9:
            bonus += 0.07  # K2o-K9o
        elif v1 == 12 and v2 <= 9:
            bonus += 0.03  # Q2o-Q9o
        if gap == 0 and 5 <= v1 <= 9:
            bonus += 0.08  # Conectores diretos 54o-98o
        elif gap == 1 and 6 <= v1 <= 9:
            bonus += 0.03

    if hu_pos == "BTN":
        bonus += 0.035
    elif hu_pos == "BB":
        bonus += 0.015

    if loose_mode and bet_stack_ratio < 0.25:
        bonus += 0.025

    return max(0.0, min(0.999, base_score + bonus))


def _score_to_continuous_bucket(score: float, quantiles: List[float]) -> float:
    """Mapeia um quantil [0, 1] para coordenada contínua em [0, K-1] para interpolação suave."""
    k = len(quantiles)
    if not quantiles or score <= quantiles[0]:
        return 0.0
    if score >= quantiles[-1]:
        return float(k - 1)
    for i in range(k - 1):
        q_lo, q_hi = quantiles[i], quantiles[i + 1]
        if q_lo <= score <= q_hi:
            span = max(1e-9, q_hi - q_lo)
            return i + (score - q_lo) / span
    return float(k - 1)


class PreflopBlueprint:
    """
    Camada 1: Blueprint Strategy para Pré-flop (OpenSpiel GTO 169 mãos + fallback legado).
    """

    STRATEGY_UNOPENED: Dict[int, Dict[str, float]] = {
        1: {"BET_100": 0.8, "BET_50": 0.2},
        2: {"BET_100": 0.4, "BET_50": 0.6},
        3: {"BET_50": 0.3, "CALL": 0.4, "FOLD": 0.3},
        4: {"FOLD": 1.0},
    }

    STRATEGY_FACING_BET: Dict[int, Dict[str, float]] = {
        1: {"ALL_IN": 0.3, "BET_100": 0.6, "CALL": 0.1},
        2: {"BET_100": 0.2, "CALL": 0.7, "FOLD": 0.1},
        3: {"CALL": 0.3, "FOLD": 0.7},
        4: {"FOLD": 1.0},
    }

    _loaded: bool = False
    _openspiel_data: Optional[Dict[str, Any]] = None

    @classmethod
    def load_trained_blueprint(cls, filepath: str = "blueprint_trained.json") -> None:
        path = Path(filepath)
        if cls._loaded and filepath == "blueprint_trained.json":
            return

        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                if "STRATEGY_UNOPENED" in data:
                    cls.STRATEGY_UNOPENED = {int(k): v for k, v in data["STRATEGY_UNOPENED"].items()}
                if "STRATEGY_FACING_BET" in data:
                    cls.STRATEGY_FACING_BET = {int(k): v for k, v in data["STRATEGY_FACING_BET"].items()}
                if filepath == "blueprint_trained.json":
                    cls._loaded = True
            except Exception as e:
                print(f"Erro ao carregar blueprint treinado: {e}")

    @classmethod
    def load_openspiel_gto(cls, filepath: Path = _DEFAULT_OPENSPIEL_JSON) -> Optional[Dict[str, Any]]:
        if cls._openspiel_data is not None and filepath == _DEFAULT_OPENSPIEL_JSON:
            return cls._openspiel_data
        if filepath.exists():
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "regimes" in data and "bucket_quantiles" in data:
                    if filepath == _DEFAULT_OPENSPIEL_JSON:
                        cls._openspiel_data = data
                    return data
            except Exception as e:
                print(f"Erro ao carregar OpenSpiel GTO Blueprint: {e}")
        return None

    @classmethod
    def select_regime(
        cls,
        bet_to_call: float,
        pot_size: Optional[float],
        hero_stack: Optional[float],
        spr: float,
    ) -> str:
        if bet_to_call <= 0:
            return "UNOPENED"
        pot = float(pot_size) if (pot_size is not None and pot_size > 0) else max(1.0, bet_to_call * 1.5)
        stack = float(hero_stack) if (hero_stack is not None and hero_stack > 0) else max(bet_to_call, pot * max(0.1, spr))
        pot_odds_frac = bet_to_call / (pot + bet_to_call)
        bet_stack_ratio = bet_to_call / stack if stack > 0 else 1.0

        if spr <= 2.5 or bet_stack_ratio >= 0.38:
            return "SHORT_STACK"
        if pot_odds_frac <= 0.21 and bet_stack_ratio <= 0.06:
            return "FACING_CHEAP"
        if pot_odds_frac >= 0.36 or bet_stack_ratio >= 0.18:
            return "FACING_3BET"
        return "FACING_OPEN"

    @classmethod
    def get_strategy(
        cls,
        tier: int,
        bet_to_call: float,
        spr: float,
        *,
        hero_cards: Optional[List[str]] = None,
        position: Optional[str] = None,
        pot_size: Optional[float] = None,
        equity: Optional[float] = None,
        num_opponents: Optional[int] = None,
        hero_stack: Optional[float] = None,
        loose_mode: bool = False,
    ) -> Dict[str, float]:
        """
        Retorna a distribuição estratégica GTO para o estado pré-flop.
        Se `hero_cards` não for fornecido, preserva exatamente o comportamento legado por `tier`.
        """
        cls.load_trained_blueprint()

        # Caminho legado para chamadas de 3 argumentos sem `hero_cards`
        if not hero_cards:
            if spr < 2.0 and tier <= 2:
                return {"ALL_IN": 1.0}
            if bet_to_call == 0:
                return dict(cls.STRATEGY_UNOPENED.get(tier, {"FOLD": 1.0}))
            return dict(cls.STRATEGY_FACING_BET.get(tier, {"FOLD": 1.0}))

        gto_data = cls.load_openspiel_gto()
        hand_code = canonicalize_hand(hero_cards)
        if not gto_data or not hand_code:
            if spr < 2.0 and tier <= 2:
                return {"ALL_IN": 1.0}
            if bet_to_call == 0:
                return dict(cls.STRATEGY_UNOPENED.get(tier, {"FOLD": 1.0}))
            return dict(cls.STRATEGY_FACING_BET.get(tier, {"FOLD": 1.0}))

        pot = float(pot_size) if (pot_size is not None and pot_size > 0) else max(1.0, bet_to_call * 1.5)
        stack = float(hero_stack) if (hero_stack is not None and hero_stack > 0) else max(bet_to_call, pot * max(0.1, spr))
        pot_odds_frac = bet_to_call / (pot + bet_to_call) if (pot + bet_to_call) > 0 else 0.0
        bet_stack_ratio = bet_to_call / stack if stack > 0 else 1.0
        is_heads_up = (num_opponents == 1 and not isinstance(num_opponents, bool))
        n_opp = max(1, int(num_opponents)) if (num_opponents is not None and not isinstance(num_opponents, bool)) else 1

        base_score = get_hand_playability_score(hand_code)

        # Modo Heads-Up (1v1 explícito): ranges amplos, agressivos e balanceados com traps/3-bets
        if is_heads_up:
            hu_pos = normalize_heads_up_position(position, bet_to_call, pot, stack)
            hu_score = _compute_heads_up_playability(hand_code, base_score, hu_pos, loose_mode, bet_stack_ratio)
            eq_frac = (float(equity) / 100.0) if equity is not None else hu_score * 0.65

            # Sobrevivência contra shove / 4-bet gigante no 1v1
            if bet_to_call > 0 and (bet_stack_ratio >= 0.38 or pot_odds_frac >= 0.45):
                if hu_score < 0.48 or (hu_score < 0.86 and eq_frac < pot_odds_frac + 0.015):
                    return {"FOLD": 1.0}
                if hu_score >= 0.94:
                    return {"ALL_IN": 0.65, "CALL": 0.35} if bet_stack_ratio < 0.85 else {"CALL": 1.0}
                return {"CALL": 1.0}

            # 1. Check grátis no BB (oponente apenas completou o SB)
            if bet_to_call <= 0:
                if hu_score >= 0.82:
                    return {"BET_100": 0.80, "CALL": 0.20}
                if hu_score >= 0.58:
                    return {"BET_100": 0.56, "CALL": 0.44}
                if hu_score >= 0.30:
                    return {"CALL": 0.72, "BET_50": 0.28}
                return {"CALL": 1.0}

            # 2. BTN/SB First-In completando 0.5 BB num pote de 1.5 BB (pot odds <= 26.5%)
            if pot_odds_frac <= 0.265 and bet_stack_ratio <= 0.06:
                if hu_score < 0.21:
                    return {"FOLD": 1.0}
                if hu_score < 0.42:
                    return {"CALL": 0.68, "BET_50": 0.32}
                if hu_score < 0.68:
                    return {"BET_50": 0.58, "CALL": 0.42}
                if hu_score < 0.90:
                    return {"BET_100": 0.62, "BET_50": 0.16, "CALL": 0.22}
                return {"BET_100": 0.84, "CALL": 0.16}

            # 3. BB fechando a ação contra min-raise / open padrão (26.5% < pot odds <= 35.5%)
            if pot_odds_frac <= 0.355 and bet_stack_ratio <= 0.14:
                min_defend = 0.34 + max(0.0, (pot_odds_frac - 0.29) * 1.8)
                if hu_score < min_defend:
                    if equity is not None and eq_frac >= pot_odds_frac + 0.085 and hu_score >= 0.28:
                        return {"CALL": 0.85, "FOLD": 0.15}
                    return {"FOLD": 1.0}
                if hu_score < 0.64:
                    return {"CALL": 0.80, "BET_100": 0.20}
                if hu_score < 0.88:
                    return {"CALL": 0.68, "BET_100": 0.32}
                return {"BET_100": 0.78, "CALL": 0.22}

            # 4. Enfrentando 3-bet ou raise pesado no 1v1 (pot odds > 35.5%, ex: Call 60 num pote de 100)
            min_3bet_def = 0.56 + max(0.0, (pot_odds_frac - 0.36) * 1.5)
            if hu_score < min_3bet_def:
                return {"FOLD": 1.0}
            if hu_score < 0.86:
                return {"CALL": 0.78, "FOLD": 0.22}
            if hu_score < 0.95:
                return {"CALL": 0.62, "BET_100": 0.38}
            if spr <= 6.0:
                return {"BET_100": 0.60, "ALL_IN": 0.24, "CALL": 0.16}
            return {"BET_100": 0.72, "CALL": 0.28}

        # Proteção estrita de sobrevivência de stack contra apostas pesadas / all-in com mãos fracas (6-max / multiway)
        if bet_to_call > 0 and (bet_stack_ratio >= 0.38 or pot_odds_frac >= 0.45):
            eq_frac = (float(equity) / 100.0) if equity is not None else base_score * 0.5
            if tier >= 4 or (base_score < 0.85 and eq_frac < pot_odds_frac):
                return {"FOLD": 1.0}

        # Ajuste posicional 6-max (posição desconhecida = 0.0, nunca assume BTN/CO)
        pos_key = (position or "").strip().upper()
        pos_shift = POSITION_PLAYABILITY_SHIFT.get(pos_key, 0.0)

        # Ajuste multiway: mãos suited e pares retêm equidade nut/set-mining; offsuit perdem realização
        is_suited_or_pair = len(hand_code) == 2 or hand_code.endswith("s")
        if n_opp >= 3 and bet_to_call > 0:
            if is_suited_or_pair:
                pos_shift += 0.012
            else:
                pos_shift -= 0.012 * min(3, n_opp - 2)

        if loose_mode and bet_stack_ratio < 0.25:
            pos_shift += 0.030

        adj_score = max(0.0, min(0.999, base_score + pos_shift))
        regime = cls.select_regime(bet_to_call, pot, stack, spr)

        quantiles = gto_data["bucket_quantiles"]
        regime_table = gto_data["regimes"][regime]
        cont_b = _score_to_continuous_bucket(adj_score, quantiles)
        b_lo = max(0, min(NUM_PREFLOP_BUCKETS - 1, int(math.floor(cont_b))))
        b_hi = max(0, min(NUM_PREFLOP_BUCKETS - 1, int(math.ceil(cont_b))))
        alpha = cont_b - b_lo

        strat_lo = regime_table[str(b_lo)]
        strat_hi = regime_table[str(b_hi)]
        all_acts = set(strat_lo.keys()) | set(strat_hi.keys())
        blended: Dict[str, float] = {
            a: (1.0 - alpha) * strat_lo.get(a, 0.0) + alpha * strat_hi.get(a, 0.0)
            for a in all_acts
        }

        # Refinamentos de domínio 6-max multiway & check grátis:
        if bet_to_call == 0:
            # No check grátis (ex: BB option), monstros constroem pote em vez de slowplay >50%,
            # e lixo puro faz check grátis sem blefar fora de contexto.
            if base_score >= 0.96:
                blended["BET_100"] = blended.get("BET_100", 0.0) + 0.65 * blended.get("CALL", 0.0)
                blended["CALL"] = 0.35 * blended.get("CALL", 0.0)
            elif adj_score < 0.55:
                return {"CALL": 1.0}
        else:
            # Mãos Tier 4 desconectadas/dominadas (ex: T4s sem posição, K4o, Q5o, 83o, 74o)
            # enfrentando aposta real não pagam fora de posição / posição desconhecida.
            if tier == 4:
                in_closing_or_btn = pos_key in ("BTN", "BB")
                if pot_odds_frac >= 0.22 or not (in_closing_or_btn and loose_mode):
                    return {"FOLD": 1.0}

            # Em potes multiway (n_opp >= 2), broadways fortes não-monstros (Bucket 10: KQs, AQs, TT, 99)
            # preferem flat-call em posição (~65% CALL / ~35% 3-bet) para manter mãos dominadas no pote,
            # enquanto Bucket 11 (JJ+, AKs) mantém 3-bet por valor dominante.
            raw_bucket = get_preflop_bucket(hero_cards, NUM_PREFLOP_BUCKETS)
            if regime in ("FACING_OPEN", "FACING_CHEAP") and n_opp >= 2 and raw_bucket == 10:
                aggr = blended.pop("ALL_IN", 0.0) + blended.get("BET_100", 0.0) + blended.get("BET_50", 0.0)
                if aggr > 0.0:
                    blended["CALL"] = blended.get("CALL", 0.0) + 0.65 * aggr
                    blended["BET_100"] = 0.35 * aggr
                    blended["BET_50"] = 0.0

            # Em FACING_3BET deep-stack (SPR > 3.5), mãos que não são QQ+/AKs usam 4-bet convencional (BET_100) ou CALL em vez de 100bb jam direto
            if regime == "FACING_3BET" and spr > 3.5 and "ALL_IN" in blended and blended["ALL_IN"] > 0:
                jam = blended.pop("ALL_IN")
                if base_score >= 0.98:
                    blended["BET_100"] = blended.get("BET_100", 0.0) + 0.70 * jam
                    blended["ALL_IN"] = 0.30 * jam
                else:
                    blended["CALL"] = blended.get("CALL", 0.0) + 0.75 * jam
                    blended["BET_100"] = blended.get("BET_100", 0.0) + 0.25 * jam

        return CFRSolver._normalize({a: max(0.0, p) for a, p in blended.items()})

    @classmethod
    def sample_action(
        cls,
        strategy: Dict[str, float],
        deterministic: bool = True,
        mix_u: Optional[float] = None,
    ) -> str:
        """
        Seleciona a ação recomendada a partir da distribuição de equilíbrio.
        - Se `mix_u` em [0, 1) for fornecido (derivado deterministicamente do naipe/contexto da mão),
          executa a estratégia mista GTO real entre os ramos qualificados sem oscilar entre frames!
        - Caso contrário (`deterministic=True`), seleciona a ação de maior suporte no equilíbrio.
        """
        if not strategy:
            return "FOLD"
        if mix_u is not None and 0.0 <= mix_u < 1.0:
            non_fold_mass = math.fsum(p for a, p in strategy.items() if a != "FOLD" and p > 0.0)
            order = ("BET_100", "BET_50", "BET_25", "ALL_IN", "CALL", "FOLD")
            qualified = []
            for act in order:
                prob = float(strategy.get(act, 0.0))
                if prob < 0.14:
                    continue
                if act == "FOLD" and non_fold_mass >= 0.65:
                    continue
                qualified.append((act, prob))
            if len(qualified) >= 2:
                total = math.fsum(p for _, p in qualified)
                acc = 0.0
                for act, prob in qualified:
                    acc += prob / total
                    if mix_u <= acc or act == qualified[-1][0]:
                        return act
        if deterministic:
            tie_break = {"CALL": 4, "BET_50": 3, "BET_100": 2, "BET_25": 1, "ALL_IN": 0, "FOLD": -1}
            return max(strategy.items(), key=lambda item: (round(item[1], 12), tie_break.get(item[0], 0)))[0]
        actions = list(strategy.keys())
        probs = list(strategy.values())
        return random.choices(actions, weights=probs, k=1)[0]
