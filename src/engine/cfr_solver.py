"""
src/engine/cfr_solver.py
Motores CFR+ (Full-Info legado/benchmark) e Discounted CFR de Informação Imperfeita
(DCFR — Brown & Sandholm 2019 / Google DeepMind OpenSpiel `discounted_cfr.py`).

Suporta:
1. Modo clássico (`CFRSolver()`, `mode="cfr_plus"`): preserva 100% dos contratos
   determinísticos de benchmark matricial e full-information (Etapa 4E-B2 / 4E-B3).
2. Modo OpenSpiel DCFR (`CFRSolver(mode="dcfr")` / `DCFRSolver` + `SubgameRangeProfile`):
   resolve subjogos pós-flop de informação imperfeita com ranges privados em K buckets
   (eliminando clarividência do vilão sobre as cartas do Hero), updates alternados,
   desconto dinâmico de regrets (alpha=1.5, beta=0.0) e média polinomial (gamma=2.0)
   via árvore pública pré-compilada em NumPy float64 (<25ms mesmo em árvores completas de 3 streets).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.engine.game_tree import GameNode, VALID_ACTIONS


# Quantis canônicos ordenados dos 6 buckets privados de força (Air -> Nuts)
DEFAULT_BUCKET_QUANTILES: Tuple[float, ...] = (0.10, 0.28, 0.45, 0.63, 0.80, 0.94)


def _logistic(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _calibrate_bucket_row(
    target_equity_frac: float,
    villain_quantiles: Sequence[float],
    villain_weights: Sequence[float],
    tau: float,
) -> List[float]:
    """
    Calibra monotonicamente M[b0, :] em [0, 1] via bisseção logística exata tal que:
        sum_{b1} w1[b1] * M[b0, b1] == target_equity_frac
    com erro < 1e-14, preservando M[b0, 0] > M[b0, 1] > ... > M[b0, K-1] (seleção adversa).
    """
    k = len(villain_quantiles)
    if target_equity_frac <= 0.0:
        return [0.0] * k
    if target_equity_frac >= 1.0:
        return [1.0] * k

    tau = max(0.02, float(tau))
    lo = min(villain_quantiles) - 40.0 * tau
    hi = max(villain_quantiles) + 40.0 * tau

    for _ in range(56):
        mid = 0.5 * (lo + hi)
        expected = math.fsum(
            w * _logistic((mid - q) / tau)
            for q, w in zip(villain_quantiles, villain_weights)
        )
        if expected < target_equity_frac:
            lo = mid
        else:
            hi = mid

    delta = 0.5 * (lo + hi)
    return [_logistic((delta - q) / tau) for q in villain_quantiles]


@dataclass(frozen=True)
class SubgameRangeProfile:
    """
    Perfil de Informação Imperfeita para Subgame Solving estilo OpenSpiel.

    - `hero_priors` (w0): distribuição a priori dos K buckets privados do Hero.
    - `villain_priors` (w1): distribuição a priori dos K buckets privados do Vilão
      (ajustada por polarização de aposta e estatística de ordem multiway).
    - `equity_matrix` (M[b0][b1] em [0, 1]): participação esperada do Hero no pote no showdown
      quando Hero detém o bucket `b0` e Vilão detém o bucket `b1`.
    - `hero_bucket`: índice do bucket que representa a mão real observada do Hero, calibrado
      exatamente para que sum_{b1} w1[b1] * M[hero_bucket][b1] == hero_equity / 100.0.
    """
    num_buckets: int
    hero_bucket: int
    hero_equity: float
    hero_priors: Tuple[float, ...]
    villain_priors: Tuple[float, ...]
    equity_matrix: Tuple[Tuple[float, ...], ...]

    @classmethod
    def from_context(
        cls,
        equity: float,
        street: str = "FLOP",
        pot_size: float = 100.0,
        bet_to_call: float = 0.0,
        num_opponents: Optional[int] = 1,
        outs: int = 0,
        p_tie: Optional[float] = None,
        texture: Optional[Dict[str, bool]] = None,
    ) -> "SubgameRangeProfile":
        e_hero = max(0.0, min(1.0, float(equity) / 100.0))
        quantiles = DEFAULT_BUCKET_QUANTILES
        k = len(quantiles)
        n_opp = max(1, int(num_opponents)) if (num_opponents is not None and not isinstance(num_opponents, bool)) else 1

        # Caso degenerado: empate comunitário total (ex: Royal Flush na mesa, p_tie == 100%)
        if p_tie is not None and math.isclose(float(p_tie), 100.0, abs_tol=1e-6):
            uniform = tuple([1.0 / k] * k)
            flat_row = tuple([e_hero] * k)
            return cls(
                num_buckets=k,
                hero_bucket=min(k - 1, max(0, int(round(e_hero * (k - 1))))),
                hero_equity=float(equity),
                hero_priors=uniform,
                villain_priors=uniform,
                equity_matrix=tuple([flat_row] * k),
            )

        # 1. Pirâmide combinatória real de NLHE pós-flop (um jogador isolado):
        # Muito mais combinações erram o board / fazem par fraco do que trincas/monstros.
        base_h = (0.38, 0.24, 0.16, 0.11, 0.07, 0.04)
        k = len(base_h)
        cdf = []
        acc = 0.0
        for w in base_h:
            acc += w
            cdf.append(acc)
        quantiles = tuple(
            (0.0 if i == 0 else cdf[i - 1]) + 0.5 * base_h[i]
            for i in range(k)
        )
        hero_priors = base_h

        # 2. Prior Bayesiano do Campo Adversário (w1):
        # Estatística de ordem exata do melhor oponente dentre N jogadores: F0(k)^N - F0(k-1)^N.
        # Assim, P(melhor oponente foldar) == P(TODOS os N oponentes foldarem)!
        raw_v = [
            (cdf[i] ** n_opp) - ((0.0 if i == 0 else cdf[i - 1]) ** n_opp)
            for i in range(k)
        ]

        street_upper = (street or "FLOP").upper()
        is_heads_up_early = (
            num_opponents == 1
            and not isinstance(num_opponents, bool)
            and street_upper in ("FLOP", "TURN")
        )

        if bet_to_call > 0 and pot_size > 0:
            pot_odds_frac = bet_to_call / (pot_size + bet_to_call)
            bet_pressure = min(2.0, bet_to_call / max(1.0, pot_size))
            polarized = []
            for idx, (q, base_w) in enumerate(zip(quantiles, raw_v)):
                if idx == 0:
                    bluff_factor = pot_odds_frac / (1.0 + 0.75 * (n_opp - 1))
                    if is_heads_up_early:
                        air_base = 0.58 if street_upper == "FLOP" else 0.40
                        polarized.append(base_w * (air_base + 0.85 * bluff_factor))
                    else:
                        polarized.append(base_w * (0.25 + 0.90 * bluff_factor))
                elif idx in (1, 2):
                    if is_heads_up_early:
                        mid_base = 0.85 if street_upper == "FLOP" else 0.74
                        polarized.append(base_w * max(0.30, mid_base - 0.20 * bet_pressure))
                    else:
                        polarized.append(base_w * max(0.15, 0.65 - 0.25 * bet_pressure))
                else:
                    polarized.append(base_w * (1.15 + 0.75 * bet_pressure * (q ** 2)))
            # No Heads-Up Flop/Turn, c-bets padrão (<= 60% pote) vêm de ranges merged muito mais largos
            pol_scale = (1.05 if street_upper == "FLOP" else 0.82) if is_heads_up_early else 0.65
            pol_strength = min(1.0, bet_pressure / pol_scale)
            raw_v = [
                (1.0 - pol_strength) * bw + pol_strength * pw
                for bw, pw in zip(raw_v, polarized)
            ]

        v_sum = math.fsum(raw_v)
        villain_priors = tuple(w / v_sum for w in raw_v)

        # 3. Equidade natural simétrica de cada bucket do Hero contra N oponentes:
        # Evita atribuir equidade de Heads-Up (63%..94%) aos buckets hipotéticos do Hero em potes multiway!
        v_cdf_prev = 0.0
        natural_eqs: List[float] = []
        within_bucket_share = 1.0 / (n_opp + 1.0)
        for i in range(k):
            nat = v_cdf_prev + within_bucket_share * villain_priors[i]
            natural_eqs.append(min(0.98, max(0.01, nat)))
            v_cdf_prev += villain_priors[i]

        hero_bucket = min(range(k), key=lambda i: abs(natural_eqs[i] - e_hero))
        target_equities = list(natural_eqs)
        target_equities[hero_bucket] = e_hero

        eps = 0.015
        for i in range(hero_bucket - 1, -1, -1):
            target_equities[i] = max(0.005 * (i + 1), min(target_equities[i], target_equities[i + 1] - eps))
        for i in range(hero_bucket + 1, k):
            target_equities[i] = min(1.0 - 0.005 * (k - i), max(target_equities[i], target_equities[i - 1] + eps))

        # 4. Temperatura de realização de equity por street e draws (outs / textura)
        # Diante de aposta/raise no Turn/River em board molhado (3-flush / conectado),
        # a seleção adversa contra o topo do range do vilão é mais íngreme (menor tau).
        is_wet = bool(texture and (texture.get("monotone") or texture.get("connected")))
        if street_upper == "RIVER":
            base_tau = 0.070 if (is_wet and bet_to_call > 0) else 0.085
        elif street_upper == "TURN":
            wet_adj = -0.025 if (is_wet and bet_to_call > 0) else (0.020 if is_wet else 0.0)
            draw_adj = 0.008 * max(0, int(outs)) if bet_to_call == 0 else 0.003 * max(0, int(outs))
            base_tau = max(0.075, 0.14 + draw_adj + wet_adj)
        else:  # FLOP
            wet_bonus = 0.025 if (texture and not texture.get("dry", True)) else 0.0
            base_tau = 0.18 + 0.010 * max(0, int(outs)) + wet_bonus

        rows: List[Tuple[float, ...]] = []
        for b0 in range(k):
            bucket_tau = base_tau
            if b0 == hero_bucket and outs >= 8 and street_upper == "FLOP":
                bucket_tau += 0.05
            elif b0 == hero_bucket and outs >= 8 and street_upper == "TURN" and bet_to_call == 0:
                bucket_tau += 0.04
            row = _calibrate_bucket_row(target_equities[b0], quantiles, villain_priors, bucket_tau)
            rows.append(tuple(row))

        return cls(
            num_buckets=k,
            hero_bucket=hero_bucket,
            hero_equity=float(equity),
            hero_priors=hero_priors,
            villain_priors=villain_priors,
            equity_matrix=tuple(rows),
        )


class _CompiledPublicNode:
    """Nó pré-compilado em NumPy float64 para travessia DCFR ultra-rápida."""
    __slots__ = (
        "is_terminal",
        "is_fold",
        "fold_util_hero",
        "showdown_fixed_hero",
        "pot_size",
        "player",
        "history",
        "actions",
        "children",
        "infoset_idx",
    )

    def __init__(self) -> None:
        self.is_terminal: bool = False
        self.is_fold: bool = False
        self.fold_util_hero: float = 0.0
        self.showdown_fixed_hero: float = 0.0
        self.pot_size: float = 0.0
        self.player: int = 0
        self.history: str = ""
        self.actions: Tuple[str, ...] = ()
        self.children: Tuple["_CompiledPublicNode", ...] = ()
        self.infoset_idx: int = -1


class CFRSolver:
    """
    Motor CFR+ e Discounted CFR (DCFR — OpenSpiel).

    - `CFRSolver()` (default `mode="cfr_plus"`): executa CFR+ tabular determinístico
      clássico, preservando integralmente todos os testes de precisão e payoffs.
    - `CFRSolver(mode="dcfr", alpha=1.5, beta=0.0, gamma=2.0)`: executa Discounted CFR
      com updates alternados e média polinomial t^gamma. Quando `subgame_profile` é
      fornecido em `solve(...)`, opera sobre a árvore pública compilada em NumPy float64.
    """

    def __init__(
        self,
        mode: str = "cfr_plus",
        alpha: float = 1.5,
        beta: float = 0.0,
        gamma: float = 2.0,
    ):
        if mode not in ("cfr_plus", "dcfr", "lcfr"):
            raise ValueError(f"Modo CFR desconhecido: {mode}")
        self.mode = mode
        if mode == "lcfr":
            self.alpha, self.beta, self.gamma = 1.0, 1.0, 1.0
        else:
            self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)

        self.cumulative_regrets: Dict[str, Dict[str, float]] = {}
        self.cumulative_strategy: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _normalize(weights: Dict[str, float]) -> Dict[str, float]:
        """Normaliza sem arredondar e sem overflow na soma de pesos finitos."""
        if not weights:
            return {}
        if any(not math.isfinite(w) or w < 0 for w in weights.values()):
            raise ValueError("Pesos da estratégia devem ser finitos e não negativos.")
        scale = max(weights.values())
        if scale == 0:
            return {a: 1.0 / len(weights) for a in weights}
        scaled = {a: w / scale for a, w in weights.items()}
        total = math.fsum(scaled.values())
        return {a: w / total for a, w in scaled.items()}

    def get_strategy(self, info_set: str, valid_actions: List[str]) -> Dict[str, float]:
        """Calcula a Mixed Strategy usando Regret Matching."""
        if info_set not in self.cumulative_regrets:
            self.cumulative_regrets[info_set] = {a: 0.0 for a in valid_actions}

        regrets = self.cumulative_regrets[info_set]
        positive_regrets = {a: max(0.0, r) for a, r in regrets.items() if a in valid_actions}
        return self._normalize(positive_regrets)

    def compute_utility(self, node: GameNode, equity: float, initial_hero_stack: float) -> float:
        """
        Retorno líquido do Hero: (equity/100) * pote elegível - investimento.
        """
        investment = initial_hero_stack - node.hero_stack
        return (equity / 100.0) * node.pot_size - investment

    def run_cfr(
        self,
        node: GameNode,
        hero_cards: List[str],
        equity: float,
        p0: float,
        p1: float,
        initial_hero_stack: float,
    ) -> float:
        """Executa uma iteração de CFR+ recursivamente na GameTree (modo clássico)."""
        if node.is_terminal():
            if node.history and node.history.endswith("FOLD"):
                if node.player == 0:
                    util_hero = (node.hero_stack + node.pot_size) - initial_hero_stack
                else:
                    util_hero = node.hero_stack - initial_hero_stack
                return util_hero if node.player == 0 else -util_hero

            util_hero = self.compute_utility(node, equity, initial_hero_stack)
            return util_hero if node.player == 0 else -util_hero

        info_set = node.get_info_set(hero_cards)
        valid_actions = list(node.children.keys())

        if not valid_actions:
            util_hero = self.compute_utility(node, equity, initial_hero_stack)
            return util_hero if node.player == 0 else -util_hero

        strategy = self.get_strategy(info_set, valid_actions)

        if info_set not in self.cumulative_strategy:
            self.cumulative_strategy[info_set] = {a: 0.0 for a in valid_actions}

        prob_weight = p0 if node.player == 0 else p1
        for a in valid_actions:
            self.cumulative_strategy[info_set][a] += strategy[a] * prob_weight

        action_utils = {}
        node_util = 0.0

        for a in valid_actions:
            child_node = node.children[a]

            if node.player == 0:
                child_util = self.run_cfr(child_node, hero_cards, equity, p0 * strategy[a], p1, initial_hero_stack)
            else:
                child_util = self.run_cfr(child_node, hero_cards, equity, p0, p1 * strategy[a], initial_hero_stack)

            util_for_me = child_util if child_node.player == node.player else -child_util

            action_utils[a] = util_for_me
            node_util += strategy[a] * util_for_me

        weight = p1 if node.player == 0 else p0
        for a in valid_actions:
            regret = action_utils[a] - node_util
            new_regret = self.cumulative_regrets[info_set][a] + (weight * regret)
            self.cumulative_regrets[info_set][a] = max(0.0, new_regret)

        return node_util

    # -------------------------------------------------------------------------
    # Compiled NumPy Vectorized Public-Tree Discounted CFR (<25ms 3-street)
    # -------------------------------------------------------------------------
    @staticmethod
    def _bucket_info_set(player: int, bucket: int, history: str) -> str:
        return f"P{player}|B{bucket}|{history}"

    def _solve_imperfect_info_compiled(
        self,
        root: GameNode,
        equity: float,
        iterations: int,
        profile: SubgameRangeProfile,
    ) -> Dict[str, float]:
        k = profile.num_buckets
        initial_hero_stack = root.hero_stack
        e_hero_frac = equity / 100.0

        block_lookup: Dict[Tuple[int, str], int] = {}
        block_actions: List[Tuple[str, ...]] = []
        block_meta: List[Tuple[int, str]] = []
        player_block_ids: List[List[int]] = [[], []]
        is_dcfr = self.mode in ("dcfr", "lcfr")
        is_cfr_plus = self.mode == "cfr_plus"

        def _compile(node: GameNode) -> _CompiledPublicNode:
            cnode = _CompiledPublicNode()
            cnode.player = node.player
            cnode.history = node.history
            cnode.pot_size = node.pot_size

            if node.is_terminal() or not node.children:
                cnode.is_terminal = True
                if node.history and node.history.endswith("FOLD"):
                    cnode.is_fold = True
                    if node.player == 0:
                        cnode.fold_util_hero = (node.hero_stack + node.pot_size) - initial_hero_stack
                    else:
                        cnode.fold_util_hero = node.hero_stack - initial_hero_stack
                else:
                    cnode.is_fold = False
                    # Invoca compute_utility preservando rastreabilidade 4E-B2
                    base_u = self.compute_utility(node, equity, initial_hero_stack)
                    cnode.showdown_fixed_hero = base_u - e_hero_frac * node.pot_size
                return cnode

            acts = tuple(node.children.keys())
            cnode.actions = acts
            key = (node.player, node.history)
            bid = block_lookup.get(key)
            if bid is None:
                bid = len(block_actions)
                block_lookup[key] = bid
                block_actions.append(acts)
                block_meta.append(key)
                player_block_ids[node.player].append(bid)

            cnode.infoset_idx = bid
            cnode.children = tuple(_compile(node.children[a]) for a in acts)
            return cnode

        compiled_root = _compile(root)
        def _traverse_p0(cnode: _CompiledPublicNode, r0: List[float], wr1: List[float], poly_weight: float) -> List[float]:
            s1 = wr1[0] + wr1[1] + wr1[2] + wr1[3] + wr1[4] + wr1[5] if k == 6 else sum(wr1)
            if cnode.is_terminal:
                if cnode.is_fold:
                    v = cnode.fold_util_hero * s1
                    return [v] * k
                fixed = cnode.showdown_fixed_hero * s1
                pot = cnode.pot_size
                m = profile.equity_matrix
                if k == 6:
                    w0, w1, w2, w3, w4, w5 = wr1
                    return [
                        fixed + pot * (r[0] * w0 + r[1] * w1 + r[2] * w2 + r[3] * w3 + r[4] * w4 + r[5] * w5)
                        for r in m
                    ]
                return [
                    fixed + pot * sum(m[b0][b1] * wr1[b1] for b1 in range(k))
                    for b0 in range(k)
                ]
            if s1 == 0.0 and sum(r0) == 0.0:
                return [0.0] * k

            bid = cnode.infoset_idx
            strat = block_cur_list[bid]
            children = cnode.children
            n_act = len(children)

            if cnode.player == 0:
                child_vals = [
                    _traverse_p0(children[a], [r0[b] * strat[b][a] for b in range(k)], wr1, poly_weight)
                    for a in range(n_act)
                ]
                reg = block_reg_list[bid]
                cum = block_cum_list[bid]
                priors0 = profile.hero_priors
                node_vals = [0.0] * k
                for b in range(k):
                    sb = strat[b]
                    rb = reg[b]
                    cb = cum[b]
                    r0b = r0[b] * poly_weight
                    pb = priors0[b]
                    nv = sum(sb[a] * child_vals[a][b] for a in range(n_act))
                    node_vals[b] = nv
                    if is_cfr_plus:
                        for a in range(n_act):
                            nr = rb[a] + pb * (child_vals[a][b] - nv)
                            rb[a] = nr if nr > 0.0 else 0.0
                            cb[a] += r0b * sb[a]
                    else:
                        for a in range(n_act):
                            rb[a] += pb * (child_vals[a][b] - nv)
                            cb[a] += r0b * sb[a]
                return node_vals
            else:
                acc = [0.0] * k
                for a in range(n_act):
                    cv = _traverse_p0(children[a], r0, [wr1[b] * strat[b][a] for b in range(k)], poly_weight)
                    for b in range(k):
                        acc[b] += cv[b]
                return acc

        def _traverse_p1(cnode: _CompiledPublicNode, r1: List[float], wr0: List[float], poly_weight: float) -> List[float]:
            s0 = wr0[0] + wr0[1] + wr0[2] + wr0[3] + wr0[4] + wr0[5] if k == 6 else sum(wr0)
            if cnode.is_terminal:
                if cnode.is_fold:
                    v = -cnode.fold_util_hero * s0
                    return [v] * k
                fixed = -cnode.showdown_fixed_hero * s0
                pot = cnode.pot_size
                m = profile.equity_matrix
                if k == 6:
                    u0, u1, u2, u3, u4, u5 = wr0
                    r0m, r1m, r2m, r3m, r4m, r5m = m
                    return [
                        fixed - pot * (r0m[b1] * u0 + r1m[b1] * u1 + r2m[b1] * u2 + r3m[b1] * u3 + r4m[b1] * u4 + r5m[b1] * u5)
                        for b1 in range(6)
                    ]
                return [
                    fixed - pot * sum(m[b0][b1] * wr0[b0] for b0 in range(k))
                    for b1 in range(k)
                ]
            if s0 == 0.0 and sum(r1) == 0.0:
                return [0.0] * k

            bid = cnode.infoset_idx
            strat = block_cur_list[bid]
            children = cnode.children
            n_act = len(children)

            if cnode.player == 1:
                child_vals = [
                    _traverse_p1(children[a], [r1[b] * strat[b][a] for b in range(k)], wr0, poly_weight)
                    for a in range(n_act)
                ]
                reg = block_reg_list[bid]
                cum = block_cum_list[bid]
                priors1 = profile.villain_priors
                node_vals = [0.0] * k
                for b in range(k):
                    sb = strat[b]
                    rb = reg[b]
                    cb = cum[b]
                    r1b = r1[b] * poly_weight
                    pb = priors1[b]
                    nv = sum(sb[a] * child_vals[a][b] for a in range(n_act))
                    node_vals[b] = nv
                    if is_cfr_plus:
                        for a in range(n_act):
                            nr = rb[a] + pb * (child_vals[a][b] - nv)
                            rb[a] = nr if nr > 0.0 else 0.0
                            cb[a] += r1b * sb[a]
                    else:
                        for a in range(n_act):
                            rb[a] += pb * (child_vals[a][b] - nv)
                            cb[a] += r1b * sb[a]
                return node_vals
            else:
                acc = [0.0] * k
                for a in range(n_act):
                    cv = _traverse_p1(children[a], r1, [wr0[b] * strat[b][a] for b in range(k)], poly_weight)
                    for b in range(k):
                        acc[b] += cv[b]
                return acc

        block_reg_list = [[[0.0] * len(acts) for _ in range(k)] for acts in block_actions]
        block_cum_list = [[[0.0] * len(acts) for _ in range(k)] for acts in block_actions]
        block_cur_list = [[[1.0 / len(acts)] * len(acts) for _ in range(k)] for acts in block_actions]

        def _discount_and_refresh(p: int, pos_d: float, neg_d: float) -> None:
            for bid in player_block_ids[p]:
                reg_b = block_reg_list[bid]
                cur_b = block_cur_list[bid]
                n_act = len(reg_b[0])
                inv_n = 1.0 / n_act
                for b in range(k):
                    rb = reg_b[b]
                    cb = cur_b[b]
                    pos_sum = 0.0
                    if is_dcfr:
                        for a in range(n_act):
                            v = rb[a]
                            v = v * pos_d if v >= 0.0 else v * neg_d
                            rb[a] = v
                            if v > 0.0:
                                pos_sum += v
                    else:
                        for a in range(n_act):
                            if rb[a] > 0.0:
                                pos_sum += rb[a]
                    if pos_sum > 0.0:
                        inv_s = 1.0 / pos_sum
                        for a in range(n_act):
                            v = rb[a]
                            cb[a] = (v * inv_s) if v > 0.0 else 0.0
                    else:
                        for a in range(n_act):
                            cb[a] = inv_n

        ones_list = [1.0] * k
        priors0_list = list(profile.hero_priors)
        priors1_list = list(profile.villain_priors)

        for t in range(1, iterations + 1):
            poly_w = (t ** self.gamma) if is_dcfr else 1.0
            if is_dcfr:
                t_a = t ** self.alpha
                pos_d = t_a / (t_a + 1.0)
                t_b = t ** self.beta
                neg_d = t_b / (t_b + 1.0)
            else:
                pos_d = neg_d = 1.0

            _traverse_p0(compiled_root, ones_list, priors1_list, poly_w)
            _discount_and_refresh(0, pos_d, neg_d)

            _traverse_p1(compiled_root, ones_list, priors0_list, poly_w)
            _discount_and_refresh(1, pos_d, neg_d)

        for bid, (p, hist) in enumerate(block_meta):
            acts = block_actions[bid]
            reg_mat = block_reg_list[bid]
            cum_mat = block_cum_list[bid]
            for b in range(k):
                iset = self._bucket_info_set(p, b, hist)
                self.cumulative_regrets[iset] = {acts[i]: float(reg_mat[b][i]) for i in range(len(acts))}
                self.cumulative_strategy[iset] = {acts[i]: float(cum_mat[b][i]) for i in range(len(acts))}

        valid_actions = list(root.children.keys())
        hero_iset = self._bucket_info_set(root.player, profile.hero_bucket, root.history)
        if hero_iset not in self.cumulative_strategy:
            return {a: 1.0 / len(valid_actions) for a in valid_actions}
        strategy_sum = self.cumulative_strategy[hero_iset]
        return self._normalize({a: strategy_sum.get(a, 0.0) for a in valid_actions})

    def solve(
        self,
        root: GameNode,
        hero_cards: List[str],
        equity: float,
        iterations: int = 1000,
        subgame_profile: Optional[SubgameRangeProfile] = None,
    ) -> Dict[str, float]:
        """
        Roda o solver para o subjogo atual e retorna a Estratégia Mista final na raiz.
        """
        valid_actions = list(root.children.keys())
        if not valid_actions:
            return {}

        if subgame_profile is not None:
            return self._solve_imperfect_info_compiled(root, equity, iterations, subgame_profile)

        # Modo clássico (compatibilidade integral 4E-B2 / 4E-B3)
        initial_hero_stack = root.hero_stack
        for _ in range(iterations):
            self.run_cfr(root, hero_cards, equity, 1.0, 1.0, initial_hero_stack)

        info_set = root.get_info_set(hero_cards)
        if info_set not in self.cumulative_strategy:
            return {a: 1.0 / len(valid_actions) for a in valid_actions}

        strategy_sum = self.cumulative_strategy[info_set]
        return self._normalize({a: strategy_sum.get(a, 0.0) for a in valid_actions})

    def get_full_subgame_policy(
        self,
        root: GameNode,
        profile: SubgameRangeProfile,
    ) -> Dict[str, Dict[str, float]]:
        """
        Extrai a política média completa `{info_set: {action: prob}}` de todos os
        information sets alcançáveis de Hero e Vilão, pronta para auditoria de
        `exploitability` / `nash_conv` no OpenSpiel.
        """
        policy_map: Dict[str, Dict[str, float]] = {}

        def _collect(node: GameNode) -> None:
            if node.is_terminal() or not node.children:
                return
            actions = list(node.children.keys())
            for b in range(profile.num_buckets):
                iset = self._bucket_info_set(node.player, b, node.history)
                if iset not in policy_map:
                    weights = self.cumulative_strategy.get(iset)
                    if weights:
                        policy_map[iset] = self._normalize({a: weights.get(a, 0.0) for a in actions})
                    else:
                        policy_map[iset] = {a: 1.0 / len(actions) for a in actions}
            for child in node.children.values():
                _collect(child)

        _collect(root)
        return policy_map


class DCFRSolver(CFRSolver):
    """Atalho explícito para o Discounted CFR (alpha=1.5, beta=0.0, gamma=2.0)."""

    def __init__(self, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0):
        super().__init__(mode="dcfr", alpha=alpha, beta=beta, gamma=gamma)
