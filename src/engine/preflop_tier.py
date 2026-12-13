"""
src/engine/preflop_tier.py
Classificação canônica das 169 mãos iniciais do Texas Hold'em (equivalência de isomorfismo de naipes),
índice contínuo de jogabilidade GTO 6-max e mapeamento em Tiers legados (1..4) e Buckets finos (0..11).
"""

from typing import Dict, List, Tuple


_RANK_ORDER = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
_VAL_MAP: Dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}
_INT_TO_CHAR: Dict[int, str] = {
    2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9",
    10: "T", 11: "J", 12: "Q", 13: "K", 14: "A",
}


def _build_all_169_hands() -> Tuple[str, ...]:
    hands: List[str] = []
    ranks_desc = list(reversed(_RANK_ORDER))
    for i, r1 in enumerate(ranks_desc):
        hands.append(f"{r1}{r1}")
        for r2 in ranks_desc[i + 1:]:
            hands.append(f"{r1}{r2}s")
            hands.append(f"{r1}{r2}o")
    return tuple(hands)


ALL_169_HANDS: Tuple[str, ...] = _build_all_169_hands()


def canonicalize_hand(hero_cards: List[str]) -> str:
    """
    Converte 2 cartas (ex: ['8h', 'Ah'] ou ['10c', 'Ks']) na classe canônica das 169 mãos
    isomórficas por naipe (ex: 'A8s', 'KTs', 'QQ', 'K4o'). Retorna '' se inválida.
    """
    if not isinstance(hero_cards, (list, tuple)) or len(hero_cards) != 2:
        return ""

    c1, c2 = str(hero_cards[0]).strip(), str(hero_cards[1]).strip()
    if len(c1) < 2 or len(c2) < 2:
        return ""

    r1, s1 = c1[:-1].upper(), c1[-1].lower()
    r2, s2 = c2[:-1].upper(), c2[-1].lower()
    if r1 not in _VAL_MAP or r2 not in _VAL_MAP or s1 not in ("s", "h", "d", "c") or s2 not in ("s", "h", "d", "c"):
        return ""
    if r1 == r2 and s1 == s2:
        return ""

    v1, v2 = _VAL_MAP[r1], _VAL_MAP[r2]
    if v1 < v2:
        v1, v2 = v2, v1
        s1, s2 = s2, s1

    ch1, ch2 = _INT_TO_CHAR[v1], _INT_TO_CHAR[v2]
    if v1 == v2:
        return f"{ch1}{ch2}"
    suffix = "s" if s1 == s2 else "o"
    return f"{ch1}{ch2}{suffix}"


def _compute_raw_playability(canonical: str) -> float:
    """
    Pontuação analítica calibrada para ordenação GTO 6-max das 169 mãos iniciais.
    Captura força de par, cartas altas/blockers, realização de flush (suited),
    conectividade de sequência e wheel Aces (A5s-A2s).
    """
    if not canonical or len(canonical) not in (2, 3):
        return 0.0
    v1 = _VAL_MAP.get(canonical[0], 0)
    v2 = _VAL_MAP.get(canonical[1], 0)
    if v1 == 0 or v2 == 0:
        return 0.0
    if v1 < v2:
        v1, v2 = v2, v1

    if len(canonical) == 2:
        # Pocket pairs: AA > KK > QQ > AKs > JJ > TT ... 22 (~top 32%)
        return 51.5 + 2.15 * v1 + 0.195 * (v1 ** 2)

    suited = canonical[2] == "s"
    gap = v1 - v2 - 1

    # Valor base das cartas altas (não linear para refletir blockers A/K/Q)
    high_pts = 2.30 * v1 + 0.095 * (v1 ** 2)
    kicker_pts = 1.45 * v2 + 0.045 * (v2 ** 2)
    score = high_pts + kicker_pts

    # Bônus de realização de equidade por ser suited
    if suited:
        score += 10.5
        if v1 == 14:
            score += 3.0  # Nut flush potential (Axs)
    else:
        # Penalidade de dominação severa para mãos offsuit desconectadas com kicker baixo (ex: K4o, Q5o)
        if v2 <= 8 and gap >= 3:
            score -= 10.5
        elif v2 <= 8:
            score -= 5.0
        if v1 == 14 and v2 <= 6:
            score -= 3.5

    # Conectividade (straights e multi-street playability)
    if gap == 0:
        score += 9.5 if suited else 3.2
        if v1 >= 10:
            score += 2.2  # Broadway connectors (AK, KQ, QJ, JT)
    elif gap == 1:
        score += 6.8 if suited else 1.4
    elif gap == 2:
        score += 3.5 if suited else -1.0
    elif gap == 3:
        score += 0.8 if suited else -3.0
    else:
        # gap >= 4: as duas cartas não conseguem formar sequência juntas.
        # Sem Ás/Rei para nut/2nd-nut flush (ex: T4s, J3s, 92s), sofre reverse implied odds.
        if suited:
            score -= 1.5 if v1 >= 13 else 6.0
        else:
            score -= 6.5

    # Wheel Aces (A5s, A4s, A3s, A2s têm cobertura de sequência A-2-3-4-5)
    if v1 == 14 and 2 <= v2 <= 5:
        if suited:
            score += 3.6 if v2 in (4, 5) else 2.2
        else:
            score += 0.8

    return score


def _build_169_percentile_table() -> Dict[str, float]:
    """
    Mapeia cada uma das 169 mãos canônicas para seu quantil de força ponderado por combinações
    (6 combos para pares, 4 para suited, 12 para offsuit -> 1326 combinações totais) em (0, 1].
    """
    scored = []
    for h in ALL_169_HANDS:
        combos = 6 if len(h) == 2 else (4 if h.endswith("s") else 12)
        scored.append((h, _compute_raw_playability(h), combos))

    scored.sort(key=lambda item: item[1])
    total_combos = 1326.0
    cum = 0.0
    table: Dict[str, float] = {}
    for h, _, combos in scored:
        # Centro de massa do quantil da mão dentro das 1326 combinações
        pct = (cum + 0.5 * combos) / total_combos
        table[h] = round(pct, 6)
        cum += combos
    return table


HAND_169_PERCENTILE: Dict[str, float] = _build_169_percentile_table()
NUM_PREFLOP_BUCKETS: int = 12


def get_hand_playability_score(hero_cards_or_canonical: object) -> float:
    """
    Retorna o quantil GTO de jogabilidade em [0.0, 1.0] para uma mão (ex: ['Ah', '8h'] ou 'A8s').
    `AA` -> ~0.998 (top 0.45%), `A8s` -> ~0.78, `KQs` -> ~0.93, `K4o` -> ~0.34, `32o` -> ~0.005.
    """
    if isinstance(hero_cards_or_canonical, str):
        code = hero_cards_or_canonical.strip()
    elif isinstance(hero_cards_or_canonical, (list, tuple)):
        code = canonicalize_hand(list(hero_cards_or_canonical))
    else:
        return 0.0
    return HAND_169_PERCENTILE.get(code, 0.0)


def get_preflop_bucket(hero_cards: List[str], num_buckets: int = NUM_PREFLOP_BUCKETS) -> int:
    """
    Mapeia as cartas do Hero em um dos `num_buckets` buckets finos (0 = mais fraco .. num_buckets-1 = topo)
    usados pelo modelo de equilíbrio Pré-Flop do OpenSpiel.
    """
    score = get_hand_playability_score(hero_cards)
    if score <= 0.0:
        return 0
    # Partição não uniforme mais granular no topo do range (top 30% das mãos concentradas nos buckets superiores)
    thresholds = (0.18, 0.34, 0.48, 0.58, 0.66, 0.73, 0.79, 0.85, 0.90, 0.945, 0.978)
    if num_buckets == 12:
        for idx, th in enumerate(thresholds):
            if score < th:
                return idx
        return 11
    return min(num_buckets - 1, max(0, int(score * num_buckets)))


def get_preflop_tier(hero_cards: List[str]) -> int:
    """
    Classifica a força inicial (Pré-flop) da mão do Hero em Tiers de 1 a 4 (API legada preservada).

    Tier 1 (Monstros): AA, KK, QQ, JJ, AKs, AKo
    Tier 2 (Fortes): TT, 99, 88, AQs, AJs, KQs, AQo, AJo, KQo
    Tier 3 (Especulativas/Posição): 77-22, T9s, 98s, 87s, 76s, A2s-A9s, KJs, QJs...
    Tier 4 (Trash): Disconnected/low hands (ex: 74o, J2o, K4o)
    """
    if len(hero_cards) != 2:
        return 4

    c1, c2 = hero_cards[0].strip(), hero_cards[1].strip()
    if len(c1) < 2 or len(c2) < 2:
        return 4

    r1, s1 = c1[:-1].upper(), c1[-1].lower()
    r2, s2 = c2[:-1].upper(), c2[-1].lower()

    if r1 not in _VAL_MAP or r2 not in _VAL_MAP:
        return 4

    v1 = _VAL_MAP[r1]
    v2 = _VAL_MAP[r2]

    if v1 < v2:
        v1, v2 = v2, v1

    suited = (s1 == s2)
    is_pair = (v1 == v2)

    # Tier 1
    if is_pair and v1 >= 11:
        return 1  # JJ+
    if v1 == 14 and v2 == 13:
        return 1  # AKs, AKo

    # Tier 2
    if is_pair and 8 <= v1 <= 10:
        return 2  # 88, 99, TT
    if v1 == 14 and v2 == 12:
        return 2  # AQs, AQo
    if suited and v1 == 14 and v2 == 11:
        return 2  # AJs
    if suited and v1 == 13 and v2 == 12:
        return 2  # KQs
    if not suited and v1 == 14 and v2 == 11:
        return 2  # AJo
    if not suited and v1 == 13 and v2 == 12:
        return 2  # KQo

    # Tier 3
    if is_pair and 2 <= v1 <= 7:
        return 3  # 22-77
    if v1 == 14 and v2 == 10:
        return 3  # ATs, ATo
    if suited and v1 == 14 and v2 <= 9:
        return 3  # A2s-A9s
    if not suited and v1 == 14 and v2 <= 9 and v2 >= 7:
        return 3  # A7o-A9o
    if v1 == 13 and v2 in (10, 11):
        return 3  # KJs, KJo, KTs, KTo (broadways)
    if suited and v1 == 13 and v2 <= 9:
        return 3  # K2s-K9s
    if v1 == 12 and v2 in (10, 11):
        return 3  # QJs, QJo, QTs, QTo (broadways)
    if suited and v1 == 12 and v2 <= 9:
        return 3  # Q2s-Q9s
    if suited and v1 == v2 + 1 and v1 >= 5:
        return 3  # Conectores suited (54s+)
    if not suited and v1 == v2 + 1 and v1 >= 9:
        return 3  # Conectores offsuit fortes (T9o+)
    if suited and v1 == v2 + 2 and v1 >= 7:
        return 3  # 1-gappers suited (75s+)
    if suited and v1 == v2 + 3 and v1 >= 8:
        return 3  # 2-gappers suited (85s+)

    # Tier 4
    return 4
