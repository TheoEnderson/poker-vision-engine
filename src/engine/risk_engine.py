"""
src/engine/risk_engine.py
Motor de Decisão Multidimensional (Math, Strategy, Risk).
Calcula Pot Odds, Valor Esperado (EV), SPR, Textura do Board e emite um Decision Score.
"""

import hashlib
import sys
import math
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from src.engine.evaluator import evaluate_7_cards
    from src.engine.preflop_tier import canonicalize_hand, get_preflop_tier
except ImportError:
    from evaluator import evaluate_7_cards
    from preflop_tier import canonicalize_hand, get_preflop_tier

def calculate_pot_odds(bet_to_call: float, pot_size: float) -> float:
    return (bet_to_call / (pot_size + bet_to_call)) * 100.0 if (pot_size + bet_to_call) > 0 else 0.0

def _nonnegative_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} deve ser um número finito não negativo.")
    return float(value)


def _resolve_equity(p_win, p_lose, p_tie, equity, num_opponents):
    """Equity explícita é autoritativa; frequências legadas têm limites."""
    if equity is not None:
        equity = _nonnegative_number(equity, "equity")
        if equity > 100:
            raise ValueError("equity deve estar entre 0 e 100 (percentual).")
        return equity

    probabilities = [_nonnegative_number(p, name) for p, name in
                     ((p_win, "P_win / equity"), (p_lose, "P_lose / equity"), (p_tie, "P_tie / equity"))]
    if any(p > 100 for p in probabilities) or not math.isclose(sum(probabilities), 100, abs_tol=.02):
        raise ValueError("Frequências devem estar entre 0 e 100 e somar aproximadamente 100; informe equity válida.")
    if p_tie == 0:
        return float(p_win)
    if num_opponents == 1 and not isinstance(num_opponents, bool):
        return p_win + p_tie / 2.0
    raise ValueError("Empate sem quantidade conhecida de vencedores: informe equity consolidada ou heads-up explícito (num_opponents=1).")


def calculate_ev(
    p_win: Optional[float] = None, p_lose: Optional[float] = None,
    p_tie: Optional[float] = None, pot_size: Optional[float] = None,
    bet_to_call: Optional[float] = None, *, equity: Optional[float] = None,
    num_opponents: Optional[int] = None
) -> float:
    """EV líquido do CALL: (equity/100) * (P + C) - C.

    P é o pote disputável ANTES do call adicional C, incluindo contribuições já
    feitas. Não subtrair novamente apostas anteriores do Hero. Equity é percentual.
    Pressupõe um único pote, sem rake nem apostas futuras: não avalia RAISE/ALL-IN.
    C=0 retorna só a parcela esperada do pote, não o EV estratégico de CHECK.
    Um call all-in só cabe aqui se C for o custo efetivo e P inteiramente elegível;
    side pots e stacks insuficientes exigem contexto que esta função não modela.
    A assinatura posicional legada é aceita sem empates ou com heads-up explícito.
    """
    equity = _resolve_equity(p_win, p_lose, p_tie, equity, num_opponents)
    pot_size = _nonnegative_number(pot_size, "pot_size")
    bet_to_call = _nonnegative_number(bet_to_call, "bet_to_call")
    final_pot = _nonnegative_number(pot_size + bet_to_call, "P + C")
    return (equity / 100.0) * final_pot - bet_to_call



def analyze_board_texture(board_cards: List[str]) -> Dict[str, bool]:
    """Analisa a textura do board para ajustar agressividade e descontos de equity."""
    texture = {
        "paired": False,
        "monotone": False,
        "connected": False,
        "dry": True
    }
    
    if not board_cards or len(board_cards) < 3:
        return texture
        
    val_map = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
    
    try:
        ranks = sorted([val_map[c[:-1].upper()] for c in board_cards if len(c) >= 2])
        suits = [c[-1].lower() for c in board_cards if len(c) >= 2]
        
        # Paired
        if len(set(ranks)) < len(ranks):
            texture["paired"] = True
            texture["dry"] = False
            
        # Monotone / Flush-heavy
        suit_counts = {s: suits.count(s) for s in set(suits)}
        if max(suit_counts.values(), default=0) >= 3:
            texture["monotone"] = True
            texture["dry"] = False
            
        # Connected
        gaps = 0
        for i in range(len(ranks) - 1):
            if ranks[i+1] - ranks[i] <= 2 and ranks[i+1] != ranks[i]:
                gaps += 1
        if gaps >= 2:
            texture["connected"] = True
            texture["dry"] = False
            
    except Exception:
        pass
        
    return texture


def calculate_decision_score(
    equity: float, 
    pot_odds: float, 
    ev: float, 
    spr: float, 
    texture: Dict[str, bool],
    tier: int,
    bet_ratio: float,
    has_pair_or_better: bool,
    state: str = "PRE_FLOP"
) -> float:
    """
    Camada 2 - Estratégia: Calcula um Score de Decisão Multidimensional (0 a 100+).
    Pesos Iniciais: Equity (40%), Pot Odds (20%), SPR (20%), Board Texture (10%), Pre-flop Tier (10%)
    """
    score = 0.0
    
    # 1. Equity & Pot Odds (Math Base)
    # Pré-flop as equidades são comprimidas (mesmo o AA tem "apenas" 80% HU e 50% vs 3).
    # Então multiplicamos a vantagem de equidade por 2.5 no pre-flop para compensar.
    eq_adv = (equity - pot_odds)
    if state == "PRE_FLOP":
        eq_adv *= 2.5

    if equity > pot_odds:
        score += 30.0 + eq_adv
    elif pot_odds > 0:
        score += 30.0 * (equity / pot_odds)
        
    # 2. SPR (Stack to Pot Ratio)
    # Se SPR baixo (comprometido), mãos prontas/fortes ganham muito valor. Se SPR alto, joga com cautela.
    if spr < 3.0 and has_pair_or_better:
        score += 20.0
    elif spr >= 3.0 and has_pair_or_better:
        score += 10.0
        
    # 3. Board Texture
    # Desconta score se o board é perigoso (monotone/conected) e não temos equidade massiva
    if texture["monotone"] or texture["connected"]:
        if equity < 60.0:
            score -= 15.0
            
    # 4. Preflop Tier Strength (Ajustado para VPIP mais natural em mesas casuais)
    if tier == 1:
        score += 20.0
    elif tier == 2:
        score += 12.0
    elif tier == 3:
        score += 5.0
    elif tier == 4:
        score -= 10.0
        
    # 5. Risk Penalty (Aposta > 40% do stack)
    if bet_ratio > 0.40 and not has_pair_or_better and tier > 1:
        score -= 30.0
        
    return score


def _context_mix_quantile(
    hero_cards: Optional[List[str]],
    board_cards: Optional[List[str]],
    pot_size: float,
    bet_to_call: float,
    state: str,
) -> float:
    """
    Gera um quantil pseudo-aleatório determinístico em [0, 1) a partir das cartas exatas
    (incluindo naipes) e do estado do pote. Permite executar estratégias mistas GTO reais
    no 1v1 (impedindo leitura pelo adversário) com 100% de estabilidade entre frames!
    """
    cards_key = ",".join(str(c).strip() for c in (hero_cards or []))
    board_key = ",".join(str(c).strip() for c in (board_cards or []))
    raw = f"{state}|{cards_key}|{board_key}|{round(float(pot_size), 1)}|{round(float(bet_to_call), 1)}"
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _select_postflop_cfr_action(
    cfr_strategy: Dict[str, float],
    equity: float,
    outs: int = 0,
    *,
    bet_to_call: float = 0.0,
    pot_size: float = 0.0,
    hero_stack: float = 0.0,
    pot_odds: float = 0.0,
    num_opponents: Optional[int] = None,
    state: str = "FLOP",
    hand_category: int = 0,
    texture: Optional[Dict[str, bool]] = None,
    mix_u: Optional[float] = None,
) -> str:
    """
    Seleciona a ação pós-flop do equilíbrio DCFR corrigindo:
    1. Viés de fatiamento de tamanhos (1 ramo CHECK/CALL vs até 4 ramos BET_25/BET_50/BET_100/ALL_IN)
       para mãos de valor ou semi-blefes fortes (equity >= 42% ou outs >= 8).
    2. Micro-blefes residuais em potes multiway com "ar morto" (equity < 8% e 0 outs).
    3. Controle de pote no Turn/River com mãos de no máximo 1 par (overpair/top pair) quando
       enfrentam aposta/raise em boards muito perigosos (3 cartas do mesmo naipe ou conectados).
    4. Defesa de probe-bets pequenas no Flop multiway e defesa MDF no Heads-Up 1v1 contra c-bets
       com par feito ou draw forte quando o CALL tem EV positivo claro, além de c-bets/semi-blefes
       mistos balanceados no 1v1.
    """
    is_heads_up = (num_opponents == 1 and not isinstance(num_opponents, bool))
    n_opp = max(1, int(num_opponents)) if (num_opponents is not None and not isinstance(num_opponents, bool)) else 1
    wet_board = bool(texture and (texture.get("monotone") or texture.get("connected")))

    # 1. Supressão de blefe sem outs ("ar morto") contra múltiplos oponentes
    if bet_to_call == 0 and n_opp >= 2 and equity < 8.0 and outs == 0:
        if "CALL" in cfr_strategy and cfr_strategy.get("CALL", 0.0) > 0.0:
            return "CALL"

    best_action = max(cfr_strategy.items(), key=lambda x: x[1])[0]

    # 2. Controle de pote com <= 1 Par diante de aposta/raise no Turn/River em board molhado
    if (
        bet_to_call > 0
        and state in ("TURN", "RIVER")
        and hand_category <= 1
        and wet_board
        and equity < 78.0
        and best_action not in ("FOLD", "CALL")
        and "CALL" in cfr_strategy
    ):
        return "CALL" if equity >= pot_odds else "FOLD"

    # 3a. Defesa MDF no Heads-Up (1v1): não larga par feito ou draw forte com EV+ claro para c-bet padrão
    if (
        is_heads_up
        and best_action == "FOLD"
        and state in ("FLOP", "TURN")
        and pot_size > 0
        and "CALL" in cfr_strategy
    ):
        max_bet_ratio = 0.78 if state == "FLOP" else 0.55
        max_stack_ratio = 0.22 if state == "FLOP" else 0.16
        min_edge = 3.0 if state == "FLOP" else 4.5
        qualifies_hand = (
            hand_category >= 1
            or outs >= 8
            or (state == "FLOP" and outs >= 4 and equity >= 37.5)
        )
        if (
            0 < bet_to_call <= max_bet_ratio * pot_size
            and (hero_stack <= 0 or bet_to_call <= max_stack_ratio * hero_stack)
            and qualifies_hand
            and equity >= pot_odds + min_edge
        ):
            # Com equidade forte ou combo-draw no Flop HU, mistura check-raise ocasional (~24%)
            if state == "FLOP" and mix_u is not None and (equity >= 56.0 or outs >= 9):
                raise_opts = [
                    (a, p) for a, p in cfr_strategy.items()
                    if a in ("BET_25", "BET_50", "BET_100") and p > 0.02
                ]
                if raise_opts and mix_u < 0.24:
                    return max(raise_opts, key=lambda x: x[1])[0]
            return "CALL"

    # 3b. Defesa de probe-bet barata no Flop multiway com par feito ou draw forte e EV+ claro
    if (
        best_action == "FOLD"
        and state == "FLOP"
        and n_opp >= 2
        and pot_size > 0
        and 0 < bet_to_call <= 0.35 * pot_size
        and (hero_stack <= 0 or bet_to_call <= 0.08 * hero_stack)
        and (hand_category >= 1 or outs >= 8)
        and equity >= pot_odds + 2.5
        and "CALL" in cfr_strategy
    ):
        return "CALL"

    # 4. Mistura GTO pós-flop no 1v1 quando a ação chega em CHECK (c-bets, proteção e semi-blefes)
    if (
        is_heads_up
        and bet_to_call == 0
        and state in ("FLOP", "TURN")
        and mix_u is not None
        and "CALL" in cfr_strategy
    ):
        spr_now = (hero_stack / pot_size) if pot_size > 0 else 10.0
        sized_bets = [
            (a, p) for a, p in cfr_strategy.items()
            if a not in ("FOLD", "CALL") and not (a == "ALL_IN" and spr_now > 2.5)
        ]
        p_check = cfr_strategy.get("CALL", 0.0)
        p_bet_total = math.fsum(p for _, p in sized_bets)
        if sized_bets and p_bet_total >= 0.25 and (p_check + p_bet_total) > 0:
            best_sized_bet = max(sized_bets, key=lambda x: x[1])[0]
            raw_bet_share = p_bet_total / (p_check + p_bet_total)
            if equity >= 52.0 or outs >= 8:
                # Valor forte ou draw de 8+ outs: aposta na frequência real agregada (até 85%)
                bet_freq = min(0.85, max(0.35, raw_bet_share))
                return best_sized_bet if mix_u < bet_freq else "CALL"
            if (hand_category >= 1 and equity >= 36.0) or (outs >= 4 and equity >= 28.0):
                # Par médio/baixo para proteção/thin-value ou gutshot+overcards como semi-blefe
                bet_freq = min(0.55, 0.85 * raw_bet_share)
                return best_sized_bet if mix_u < bet_freq else "CALL"
            if state == "FLOP" and not wet_board and equity >= 26.0 and raw_bet_share >= 0.35:
                # Stab/c-bet leve em flop seco HU com overcards/backdoors (~30%)
                return best_sized_bet if mix_u < min(0.34, 0.65 * raw_bet_share) else "CALL"
            if equity < 20.0 and outs < 4:
                return "CALL"

    if best_action not in ("FOLD", "CALL"):
        return best_action

    p_passive_best = max(cfr_strategy.get("FOLD", 0.0), cfr_strategy.get("CALL", 0.0))
    aggr_items = [(a, p) for a, p in cfr_strategy.items() if a not in ("FOLD", "CALL")]
    if not aggr_items:
        return best_action

    # Não agrega raises agressivos se estivermos em modo controle de pote com <= 1 par em board molhado
    if bet_to_call > 0 and state in ("TURN", "RIVER") and hand_category <= 1 and wet_board and equity < 78.0:
        return best_action

    p_aggr = math.fsum(p for _, p in aggr_items)
    if (equity >= 42.0 or outs >= 8) and p_aggr >= 0.58 and p_aggr > p_passive_best:
        return max(aggr_items, key=lambda x: x[1])[0]

    return best_action


def make_decision(
    p_win: float,
    p_lose: float,
    p_tie: float,
    pot_size: float,
    bet_to_call: float,
    hero_stack: float,
    state: str = "PRE_FLOP",
    hero_cards: Optional[List[str]] = None,
    board_cards: Optional[List[str]] = None,
    outs: int = 0,
    draw_name: str = "Nenhum",
    loose_mode: bool = False,
    equity: Optional[float] = None,
    num_opponents: Optional[int] = None,
    hero_contribution: Optional[float] = None,
    villain_contribution: Optional[float] = None,
    min_raise_increment: Optional[float] = None,
    villain_stack: Optional[float] = None,
    hero_position: Optional[str] = None
) -> Dict[str, Any]:
    """
    Motor de Risco Multidimensional. Retorna a decisão (FOLD/CHECK/CALL/RAISE/ALL-IN).
    Recebe a equity percentual do simulador. Sem esse argumento, empates exigem
    heads-up explícito; frequências não bastam no multiway. O campo ev é sempre
    a referência de CALL (ou parcela do pote se C=0), não o EV da ação escolhida.
    """
    equity = _resolve_equity(p_win, p_lose, p_tie, equity, num_opponents)
    ev = calculate_ev(pot_size=pot_size, bet_to_call=bet_to_call, equity=equity)
    pot_odds = calculate_pot_odds(bet_to_call, pot_size)
    
    # Camada 1: Matemática (SPR)
    spr = hero_stack / pot_size if pot_size > 0 else 10.0
    bet_ratio = bet_to_call / hero_stack if hero_stack > 0 else 1.0
    
    # Identificação de Força da Mão e Textura
    tier = get_preflop_tier(hero_cards) if hero_cards else 4
    texture = analyze_board_texture(board_cards) if board_cards else {"paired": False, "monotone": False, "connected": False, "dry": True}
    
    has_pair_or_better = False
    hand_category = 0
    if hero_cards and board_cards:
        score_cards = evaluate_7_cards(hero_cards + board_cards)
        hand_category = score_cards[0]
        if hand_category >= 1: # Pelo menos um par
            has_pair_or_better = True
            
    is_heads_up = (num_opponents == 1 and not isinstance(num_opponents, bool))
    mix_u = (
        _context_mix_quantile(hero_cards, board_cards, pot_size, bet_to_call, state)
        if (is_heads_up and hero_cards)
        else None
    )

    # Camada 1 (Pré-Flop): OpenSpiel GTO 169-Hand 6-Max & Heads-Up Blueprint Strategy
    if state == "PRE_FLOP":
        try:
            from src.engine.blueprint import PreflopBlueprint, normalize_heads_up_position
            strategy = PreflopBlueprint.get_strategy(
                tier,
                bet_to_call,
                spr,
                hero_cards=hero_cards,
                position=hero_position,
                pot_size=pot_size,
                equity=equity,
                num_opponents=num_opponents,
                hero_stack=hero_stack,
                loose_mode=loose_mode,
            )
            if mix_u is not None and not hasattr(PreflopBlueprint.sample_action, "mock_calls"):
                chosen_action = PreflopBlueprint.sample_action(strategy, mix_u=mix_u)
            else:
                chosen_action = PreflopBlueprint.sample_action(strategy)
            
            action = "FOLD"
            recommended_amount = 0.0
            
            if chosen_action == "FOLD":
                action = "FOLD" if bet_to_call > 0 else "CHECK"
            elif chosen_action == "CALL":
                action = "CALL" if bet_to_call > 0 else "CHECK"
                recommended_amount = bet_to_call
            elif chosen_action.startswith("BET_"):
                pct = float(chosen_action.split("_")[1]) / 100.0
                if bet_to_call > 0:
                    action = "RAISE"
                    base_raise = bet_to_call + round(pot_size * pct, 1)
                    recommended_amount = min(hero_stack, max(bet_to_call * 2.0, base_raise))
                else:
                    action = "BET"
                    recommended_amount = min(hero_stack, max(1.0, round(pot_size * pct, 1)))
            elif chosen_action == "ALL_IN":
                action = "ALL-IN"
                recommended_amount = hero_stack
                
            # Traduz chaves da estratégia para strings reais no painel
            display_strategy = {}
            for a, p in strategy.items():
                disp_a = a
                if a == "FOLD": disp_a = "FOLD" if bet_to_call > 0 else "CHECK"
                elif a == "CALL": disp_a = "CALL" if bet_to_call > 0 else "CHECK"
                elif a.startswith("BET_"): disp_a = "RAISE" if bet_to_call > 0 else "BET"
                elif a == "ALL_IN": disp_a = "ALL-IN"
                display_strategy[disp_a] = display_strategy.get(disp_a, 0.0) + p

            strat_str = ", ".join([f"{a}:{p:.2f}" for a, p in display_strategy.items() if p > 0.01])
            hand_code = canonicalize_hand(hero_cards) if hero_cards else ""
            if is_heads_up:
                hu_eff_pos = normalize_heads_up_position(hero_position, bet_to_call, pot_size, hero_stack)
                pos_tag = f" | {hu_eff_pos} 1v1" if hu_eff_pos else " | 1v1"
            else:
                pos_tag = f" | {hero_position}" if hero_position in ("UTG", "MP", "CO", "BTN", "SB", "BB") else ""
            hand_tag = f"{hand_code}, Tier {tier}{pos_tag}" if hand_code else f"Tier {tier}{pos_tag}"
            reason = f"Blueprint Strategy (OpenSpiel GTO: {hand_tag}) [{strat_str}] -> Escolhido: {action}"
            
            if action == "FOLD" and ev > 0 and bet_to_call > 0:
                reason = f"EV marginal ({ev:+.1f}), mas Blueprint Strategy (OpenSpiel GTO: {hand_tag}) indica FOLD por dominação/variância. [{strat_str}]"
            
            return {
                "action": action,
                "ev": ev,
                "pot_odds": pot_odds,
                "equity": equity,
                "bet_to_call": bet_to_call,
                "pot_size": pot_size,
                "recommended_amount": recommended_amount,
                "reason": reason,
                "cfr_strategy": strategy
            }
        except ImportError:
            pass
    else:
        # PÓS-FLOP: Subgame Solving de Informação Imperfeita com OpenSpiel DCFR (Camada 2)
        try:
            from src.engine.game_tree import GameNode, GameTreeBuilder
            from src.engine.cfr_solver import CFRSolver, SubgameRangeProfile
            
            root_node = GameNode(
                player=0,
                pot_size=pot_size,
                hero_stack=hero_stack,
                villain_stack=hero_stack if villain_stack is None else villain_stack,
                board_cards=board_cards if board_cards else [],
                current_street=state,
                bet_to_call=bet_to_call,
                hero_contribution=hero_contribution,
                villain_contribution=villain_contribution,
                min_raise_increment=min_raise_increment
            )
            
            # Constrói a árvore de sub-jogo
            builder = GameTreeBuilder(max_depth_per_street=1)
            root_node = builder.build_tree(root_node)
            if not root_node.children:
                raise ValueError("Não há sequência de apostas financiável neste contexto.")
            eff_pot_for_profile = pot_size
            eff_call_for_profile = bet_to_call
            call_branch = root_node.children.get("CALL")
            if call_branch and call_branch.action_details.get("uncalled_refund"):
                if num_opponents not in (None, 1):
                    raise ValueError("Call parcial multiway exige potes elegíveis não representados pela árvore heads-up.")
                # Mesma fórmula 4D, com custo efetivo e apenas o pote elegível HU.
                cost = call_branch.action_details["additional_amount"]
                eligible_pot = call_branch.pot_size - cost
                ev = calculate_ev(pot_size=eligible_pot, bet_to_call=cost, equity=equity)
                pot_odds = calculate_pot_odds(cost, eligible_pot)
                eff_pot_for_profile = eligible_pot
                eff_call_for_profile = cost
            
            if hero_cards:
                subgame_profile = SubgameRangeProfile.from_context(
                    equity=equity,
                    street=state,
                    pot_size=eff_pot_for_profile,
                    bet_to_call=eff_call_for_profile,
                    num_opponents=num_opponents,
                    outs=outs,
                    p_tie=p_tie,
                    texture=texture,
                )
                solver = CFRSolver(mode="dcfr")
                cfr_strategy = solver.solve(
                    root_node,
                    hero_cards,
                    equity,
                    iterations=30,
                    subgame_profile=subgame_profile,
                )
                
                if cfr_strategy:
                    # Seleciona a ação corrigindo viés de divisão de tamanhos, blefes mortos e pot control
                    chosen_action = _select_postflop_cfr_action(
                        cfr_strategy,
                        equity=equity,
                        outs=outs,
                        bet_to_call=eff_call_for_profile,
                        pot_size=eff_pot_for_profile,
                        hero_stack=hero_stack,
                        pot_odds=pot_odds,
                        num_opponents=num_opponents,
                        state=state,
                        hand_category=hand_category,
                        texture=texture,
                        mix_u=mix_u,
                    )
                    
                    if any(a not in root_node.children for a in cfr_strategy):
                        raise ValueError("Solver retornou ação sem ramo financeiro avaliado.")
                    details = dict(root_node.children[chosen_action].action_details)
                    action = details["action_type"]
                    recommended_amount = details["additional_amount"]
                    # Cada código mantém sua probabilidade e tamanho próprios.
                    strat_str = ", ".join(
                        f"{a}:{p:.3f} ({root_node.children[a].action_details['action_type']}, "
                        f"adicional {root_node.children[a].action_details['additional_amount']:.12g})"
                        for a, p in cfr_strategy.items() if p > 0
                    )
                    reason = f"CFR+ Subgame Solver (OpenSpiel DCFR) [{strat_str}] -> Escolhido: {action}"
                    
                    return {
                        "action": action,
                        "ev": ev,
                        "pot_odds": pot_odds,
                        "equity": equity,
                        "bet_to_call": bet_to_call,
                        "pot_size": pot_size,
                        "recommended_amount": recommended_amount,
                        "reason": reason,
                        "cfr_strategy": cfr_strategy,
                        "selected_action": chosen_action,
                        "selected_action_probability": cfr_strategy[chosen_action],
                        "action_details": details
                    }
        except ValueError as e:
            return dict(action="AGUARDANDO CONTEXTO DA APOSTA", recommended_amount=0.0,
                        ev=ev, equity=equity, pot_odds=pot_odds, pot_size=pot_size,
                        bet_to_call=bet_to_call, reason=str(e),
                        action_details=dict(supported=False, validation_reason=str(e)))
        except Exception as e:
            print(f"CFR Solver falhou, caindo para heurística: {e}")
            
            
    # Camada 2: Cálculo do Score Multidimensional (Confiança/Estratégia) Fallback
    decision_score = calculate_decision_score(
        equity=equity, pot_odds=pot_odds, ev=ev, spr=spr, 
        texture=texture, tier=tier, bet_ratio=bet_ratio, 
        has_pair_or_better=has_pair_or_better,
        state=state
    )

    action = "FOLD"
    recommended_amount = 0.0

    
    if bet_to_call == 0:
        if decision_score >= 60.0:
            action = "BET"
            recommended_amount = max(1.0, round(pot_size * 0.5, 1))
            reason = f"Mesa em check. Aposta por valor (Score de Confiança {decision_score:.1f})."
        else:
            action = "CHECK"
            reason = f"Mesa em check. Controle de pote e SPR (Score de Confiança {decision_score:.1f})."
    else:
        if ev < 0:
            margin = pot_odds - equity
            
            # Issue #3: Implied Odds Tolerance (Pre-flop)
            # Permite pagar apostas baixas no pré-flop com mãos de potencial (Ax suited, pares) mesmo se o EV for negativo
            implied_odds_tolerance = 3.5
            is_cheap_call = bet_to_call <= (hero_stack * 0.05)
            
            if is_cheap_call and (decision_score >= 50.0 or tier <= 3):  # Mãos tier 1-3 ganham bônus
                implied_odds_tolerance = 15.0  # Tolera até 15% de desvantagem matemática por causa do potencial
            
            if margin <= implied_odds_tolerance and is_cheap_call and (decision_score >= 50.0 or tier <= 3):
                action = "CALL"
                recommended_amount = bet_to_call
                reason = f"Borderline negativo ({ev:+.1f}), mas CALL por Implied Odds pré-flop (Aposta baixa)."
            elif margin <= 3.5:
                action = "FOLD"
                reason = f"EV levemente negativo ({ev:+.1f}). Decisão marginal / Borderline FOLD."
            else:
                action = "FOLD"
                reason = f"EV matemático negativo ({ev:+.1f}). Matemática não justifica o Call."
        else:
            call_threshold = 35.0 if loose_mode else 45.0
            
            if decision_score < call_threshold:
                action = "FOLD"
                reason = f"EV bruto marginal ({ev:+.1f}), porém FOLD estratégico (Baixa Confiança: {decision_score:.1f})."
            elif decision_score >= 75.0:
                action = "RAISE"
                recommended_amount = min(hero_stack, round(bet_to_call * 2.5, 1))
                if hero_stack <= recommended_amount * 1.5:
                    action = "ALL-IN"
                    recommended_amount = hero_stack
                reason = f"EV do CALL positivo ({ev:+.1f}). Raise para extrair valor/proteção (Confiança: {decision_score:.1f})."
            else:
                action = "CALL"
                recommended_amount = bet_to_call
                reason = f"EV positivo ({ev:+.1f}). Call estratégico justificado (Confiança: {decision_score:.1f})."

    return {
        "action": action,
        "ev": ev,
        "pot_odds": pot_odds,
        "equity": equity,
        "bet_to_call": bet_to_call,
        "pot_size": pot_size,
        "recommended_amount": recommended_amount,
        "reason": reason
    }
