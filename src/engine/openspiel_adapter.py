"""
src/engine/openspiel_adapter.py
Ponte oficial entre o Poker Analytics Engine (PAE) e o Google DeepMind OpenSpiel (`pyspiel`).

Permite:
1. Converter qualquer subjogo pós-flop (`GameNode` + `SubgameRangeProfile`) em uma instância
   real de `pyspiel.Game` de informação imperfeita e soma-zero (`PAESubgamePokerGame`).
2. Executar os solvers oficiais do OpenSpiel (`discounted_cfr.DCFRSolver`, `cfr.CFRPlusSolver`)
   diretamente sobre o subjogo.
3. Auditar matematicamente a explorabilidade (`exploitability` e `nash_conv`) das estratégias
   produzidas pelo solver nativo vetorizado em tempo real do PAE.
4. Treinar estratégias de equilíbrio de Nash para cenários pré-flop 6-max via OpenSpiel DCFR.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

from src.engine.cfr_solver import CFRSolver, SubgameRangeProfile
from src.engine.game_tree import GameNode, VALID_ACTIONS

try:
    import pyspiel
    from open_spiel.python import policy as osp_policy
    from open_spiel.python.algorithms import cfr as osp_cfr
    from open_spiel.python.algorithms import discounted_cfr as osp_dcfr
    from open_spiel.python.algorithms import exploitability as osp_exploitability
    HAS_OPENSPIEL = True
except ImportError:  # pragma: no cover
    pyspiel = None
    osp_policy = None
    osp_cfr = None
    osp_dcfr = None
    osp_exploitability = None
    HAS_OPENSPIEL = False


ACTION_TO_ID: Dict[str, int] = {act: idx for idx, act in enumerate(VALID_ACTIONS)}
ID_TO_ACTION: Dict[int, str] = {idx: act for idx, act in enumerate(VALID_ACTIONS)}


def _tree_stats(root: GameNode, initial_hero_stack: float) -> Tuple[int, float]:
    """Calcula profundidade máxima de ações e bound de utilidade para `pyspiel.GameInfo`."""
    def _walk(node: GameNode, depth: int) -> Tuple[int, float]:
        max_u = max(abs(node.pot_size + node.hero_stack - initial_hero_stack), abs(initial_hero_stack))
        if node.is_terminal() or not node.children:
            return depth, max_u
        best_d = depth
        best_u = max_u
        for child in node.children.values():
            cd, cu = _walk(child, depth + 1)
            if cd > best_d:
                best_d = cd
            if cu > best_u:
                best_u = cu
        return best_d, best_u

    depth, bound = _walk(root, 0)
    return max(3, depth + 2), max(10.0, float(bound) + 1.0)


if HAS_OPENSPIEL:
    _SUBGAME_REGISTRY: Dict[int, Tuple[GameNode, SubgameRangeProfile]] = {}
    _NEXT_SUBGAME_ID: int = 1

    _SUBGAME_TYPE = pyspiel.GameType(
        short_name="pae_imperfect_info_subgame",
        long_name="PAE Imperfect-Information Poker Subgame",
        dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
        chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
        information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
        utility=pyspiel.GameType.Utility.ZERO_SUM,
        reward_model=pyspiel.GameType.RewardModel.TERMINAL,
        max_num_players=2,
        min_num_players=2,
        provides_information_state_string=True,
        provides_information_state_tensor=False,
        provides_observation_string=True,
        provides_observation_tensor=False,
        provides_factored_observation_string=False,
        parameter_specification={"subgame_id": 0},
    )

    class PAESubgameObserver:
        """Observer compatível com PySpiel produzindo information states idênticos ao PAE."""

        def __init__(self, num_buckets: int, iig_obs_type: Any, params: Optional[Dict[str, Any]]):
            if params:
                raise ValueError(f"Observation parameters not supported: {params}")
            self.num_buckets = num_buckets
            self.iig_obs_type = iig_obs_type
            self.tensor = np.zeros(1, dtype=np.float32)
            self.dict: Dict[str, np.ndarray] = {}

        def set_from(self, state: "PAESubgamePokerState", player: int) -> None:
            pass

        def string_from(self, state: "PAESubgamePokerState", player: int) -> str:
            priv = self.iig_obs_type.private_info == pyspiel.PrivateInfoType.SINGLE_PLAYER
            bucket_str = f"B{state.buckets[player]}" if (priv and len(state.buckets) > player) else "B?"
            if self.iig_obs_type.public_info and self.iig_obs_type.perfect_recall:
                return f"P{player}|{bucket_str}|{state.public_node.history}"
            return f"P{player}|{bucket_str}"

    class PAESubgamePokerGame(pyspiel.Game):
        """Subjogo de poker de informação imperfeita do PAE encapsulado como `pyspiel.Game`."""

        def __init__(self, params: Optional[Dict[str, Any]] = None):
            params = dict(params or {})
            sid = int(params.get("subgame_id", 0))
            if sid not in _SUBGAME_REGISTRY:
                raise ValueError(f"Subgame ID {sid} não encontrado no registro do PAE.")
            root, profile = _SUBGAME_REGISTRY[sid]
            max_len, bound = _tree_stats(root, root.hero_stack)
            game_info = pyspiel.GameInfo(
                num_distinct_actions=len(VALID_ACTIONS),
                max_chance_outcomes=max(len(VALID_ACTIONS), profile.num_buckets),
                num_players=2,
                min_utility=-bound,
                max_utility=bound,
                utility_sum=0.0,
                max_game_length=max_len,
            )
            super().__init__(_SUBGAME_TYPE, game_info, {"subgame_id": sid})
            self.subgame_id = sid
            self.root = root
            self.profile = profile
            self.initial_hero_stack = root.hero_stack

        def new_initial_state(self) -> "PAESubgamePokerState":
            return PAESubgamePokerState(self)

        def make_py_observer(self, iig_obs_type: Any = None, params: Optional[Dict[str, Any]] = None) -> PAESubgameObserver:
            obs_type = iig_obs_type or pyspiel.IIGObservationType(perfect_recall=True)
            return PAESubgameObserver(self.profile.num_buckets, obs_type, params)

    if "pae_imperfect_info_subgame" not in pyspiel.registered_names():
        pyspiel.register_game(_SUBGAME_TYPE, PAESubgamePokerGame)

    class PAESubgamePokerState(pyspiel.State):
        """Estado sequencial enxuto no OpenSpiel: guarda apenas subgame_id, buckets e caminho."""

        def __init__(self, game: PAESubgamePokerGame):
            super().__init__(game)
            self.subgame_id: int = int(game.get_parameters()["subgame_id"])
            self.buckets: List[int] = []
            self.action_path: List[str] = []

        def _resolve_node_and_profile(self) -> Tuple[GameNode, SubgameRangeProfile, float]:
            root, profile = _SUBGAME_REGISTRY[self.subgame_id]
            node = root
            for act in self.action_path:
                node = node.children[act]
            return node, profile, root.hero_stack

        @property
        def public_node(self) -> GameNode:
            node, _, _ = self._resolve_node_and_profile()
            return node

        def current_player(self) -> int:
            if len(self.buckets) < 2:
                return pyspiel.PlayerId.CHANCE
            node = self.public_node
            if node.is_terminal() or not node.children:
                return pyspiel.PlayerId.TERMINAL
            return node.player

        def _legal_actions(self, player: int) -> List[int]:
            if player < 0 or self.is_terminal():
                return []
            return sorted(ACTION_TO_ID[a] for a in self.public_node.children.keys())

        def chance_outcomes(self) -> List[Tuple[int, float]]:
            _, profile, _ = self._resolve_node_and_profile()
            priors = profile.hero_priors if len(self.buckets) == 0 else profile.villain_priors
            return [(idx, float(p)) for idx, p in enumerate(priors) if p > 0.0]

        def _apply_action(self, action: int) -> None:
            if self.is_chance_node():
                self.buckets.append(int(action))
            else:
                self.action_path.append(ID_TO_ACTION[int(action)])

        def _action_to_string(self, player: int, action: int) -> str:
            if player == pyspiel.PlayerId.CHANCE:
                return f"DealBucket:{action}"
            return ID_TO_ACTION[int(action)]

        def is_terminal(self) -> bool:
            if len(self.buckets) < 2:
                return False
            node = self.public_node
            return node.is_terminal() or not node.children

        def returns(self) -> List[float]:
            if not self.is_terminal():
                return [0.0, 0.0]
            node, profile, init_stack = self._resolve_node_and_profile()

            if node.history and node.history.endswith("FOLD"):
                if node.player == 0:
                    util_hero = (node.hero_stack + node.pot_size) - init_stack
                else:
                    util_hero = node.hero_stack - init_stack
                return [float(util_hero), float(-util_hero)]

            b0, b1 = self.buckets[0], self.buckets[1]
            eq_share = profile.equity_matrix[b0][b1]
            investment = init_stack - node.hero_stack
            util_hero = eq_share * node.pot_size - investment
            return [float(util_hero), float(-util_hero)]

        def __str__(self) -> str:
            return f"Buckets={self.buckets}|Hist={self.public_node.history}"


def build_openspiel_subgame(root: GameNode, profile: SubgameRangeProfile) -> Any:
    """Constrói o objeto `PAESubgamePokerGame` (`pyspiel.Game`) para um subjogo do PAE."""
    if not HAS_OPENSPIEL:
        raise RuntimeError("open-spiel (pyspiel) não está instalado neste ambiente.")
    global _NEXT_SUBGAME_ID
    sid = _NEXT_SUBGAME_ID
    _NEXT_SUBGAME_ID += 1
    # Mantém janela enxuta de subjogos recentes no registro
    if len(_SUBGAME_REGISTRY) > 64:
        oldest = min(_SUBGAME_REGISTRY.keys())
        _SUBGAME_REGISTRY.pop(oldest, None)
    _SUBGAME_REGISTRY[sid] = (root, profile)
    return pyspiel.load_game("pae_imperfect_info_subgame", {"subgame_id": sid})


def to_openspiel_tabular_policy(
    game: Any,
    pae_policy_map: Dict[str, Dict[str, float]],
) -> Any:
    """Converte `{info_set: {action_name: prob}}` do PAE em `open_spiel.python.policy.TabularPolicy`."""
    if not HAS_OPENSPIEL:
        raise RuntimeError("open-spiel (pyspiel) não está instalado neste ambiente.")
    tab = osp_policy.TabularPolicy(game)
    for info_state, idx in tab.state_lookup.items():
        if info_state in pae_policy_map:
            row = np.zeros(len(VALID_ACTIONS), dtype=np.float64)
            for act_name, prob in pae_policy_map[info_state].items():
                row[ACTION_TO_ID[act_name]] = prob
            total = float(row.sum())
            if total > 0:
                tab.action_probability_array[idx] = row / total
    return tab


def compute_subgame_nash_conv(
    root: GameNode,
    profile: SubgameRangeProfile,
    pae_policy_map: Dict[str, Dict[str, float]],
) -> float:
    """
    Calcula o `NashConv` exato (soma dos ganhos de Best Response de ambos os jogadores, em fichas)
    usando `open_spiel.python.algorithms.exploitability.nash_conv`.
    Em equilíbrio de Nash exato, NashConv == 0.0.
    """
    game = build_openspiel_subgame(root, profile)
    tab_policy = to_openspiel_tabular_policy(game, pae_policy_map)
    return float(osp_exploitability.nash_conv(game, tab_policy))


def solve_with_openspiel_dcfr(
    root: GameNode,
    profile: SubgameRangeProfile,
    iterations: int = 30,
    alpha: float = 1.5,
    beta: float = 0.0,
    gamma: float = 2.0,
) -> Tuple[Dict[str, float], float]:
    """
    Executa diretamente o `DCFRSolver` oficial do Google DeepMind OpenSpiel sobre o subjogo.
    Retorna `(hero_root_strategy_dict, nash_conv)`.
    """
    game = build_openspiel_subgame(root, profile)
    solver = osp_dcfr.DCFRSolver(game, alpha=alpha, beta=beta, gamma=gamma)
    for _ in range(iterations):
        solver.evaluate_and_update_policy()

    avg_pol = solver.average_policy()
    hero_iset = CFRSolver._bucket_info_set(root.player, profile.hero_bucket, root.history)
    probs = avg_pol.policy_for_key(hero_iset)
    hero_strategy = {
        act_name: float(probs[ACTION_TO_ID[act_name]])
        for act_name in root.children.keys()
    }
    n_conv = float(osp_exploitability.nash_conv(game, avg_pol))
    return CFRSolver._normalize(hero_strategy), n_conv
