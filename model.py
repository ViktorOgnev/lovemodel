from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numba import njit


INITIAL_MALES = 50_000
INITIAL_FEMALES = 50_000
GENERATIONS = 20
REPLICATES = 10
BASE_SEED = 20261217
LOCAL_GROUP_SIZE = 500
MEAN_FEMALE_FERTILITY = 2.1

WEIBULL_SHAPE = 0.7
WEIBULL_SCALE = 2.0
WEIBULL_SCORE_CAP = 10.0
MALE_RATING_SD = 0.78
FEMALE_CHOICE_BETA = 0.5
MALE_CHOICE_BETA = 0.35
GLOBAL_RANK_PENALTY = 1.0
REPRODUCTIVE_LOGISTIC_SLOPE = 4.0
REPRODUCTIVE_ELASTICITY = 0.8
INHERITANCE_NOISE_SD = 0.25
ALTERNATIVE_DECAY_BASE = 0.2
ALTERNATIVE_DECAY_VISIBILITY = 0.8


@dataclass(frozen=True)
class Scenario:
    visibility: float
    target_share: float
    cutoff: float

    @property
    def scenario_id(self) -> str:
        return (
            f"V{self.visibility:g}_q{self.target_share * 100:g}"
            f"_c{self.cutoff:g}"
        )


def build_fertility_distribution() -> tuple[np.ndarray, np.ndarray]:
    """Translate the CDC 0/1/2/3/4+ bins into an integer sampling law.

    The published percentages sum to 100.1 because of rounding. The reported
    mean is 2.1. The top-coded 4+ bin is represented as a 4/5 mixture that
    matches that rounded mean; this is a transparent approximation, not raw
    microdata.
    """
    shares = np.array([15.0, 16.8, 33.7, 22.0, 12.6], dtype=np.float64)
    shares /= shares.sum()
    mean_if_4 = (
        shares[1] + 2.0 * shares[2] + 3.0 * shares[3] + 4.0 * shares[4]
    )
    five_child_probability_in_top_bin = (
        MEAN_FEMALE_FERTILITY - mean_if_4
    ) / shares[4]
    five_child_probability_in_top_bin = float(
        np.clip(five_child_probability_in_top_bin, 0.0, 1.0)
    )
    probabilities = np.array(
        [
            shares[0],
            shares[1],
            shares[2],
            shares[3],
            shares[4] * (1.0 - five_child_probability_in_top_bin),
            shares[4] * five_child_probability_in_top_bin,
        ],
        dtype=np.float64,
    )
    probabilities /= probabilities.sum()
    values = np.array([0, 1, 2, 3, 4, 5], dtype=np.int16)
    return values, probabilities


FERTILITY_VALUES, FERTILITY_PROBABILITIES = build_fertility_distribution()


def scenarios() -> list[Scenario]:
    return [
        Scenario(v, q, c)
        for v in (0.0, 0.5, 1.0)
        for q in (0.01, 0.03, 0.05)
        for c in (-2.0, -3.0)
    ]


def _rank_fraction(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = (np.arange(values.size, dtype=np.float64) + 0.5) / max(
        values.size, 1
    )
    return ranks


def _group_rank_fraction(
    values: np.ndarray, group_ids: np.ndarray
) -> np.ndarray:
    ranks = np.empty(values.size, dtype=np.float64)
    order = np.argsort(group_ids, kind="stable")
    sorted_groups = group_ids[order]
    boundaries = np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1]) + 1
    starts = np.concatenate((np.array([0]), boundaries))
    ends = np.concatenate((boundaries, np.array([values.size])))
    for start, end in zip(starts, ends, strict=True):
        indexes = order[start:end]
        ranks[indexes] = _rank_fraction(values[indexes])
    return ranks


def _assign_groups(size: int, rng: np.random.Generator) -> np.ndarray:
    permutation = rng.permutation(size)
    assigned = np.empty(size, dtype=np.int32)
    assigned[permutation] = (
        np.arange(size, dtype=np.int32) // LOCAL_GROUP_SIZE
    )
    return assigned


def _weibull_female_scores(global_rank: np.ndarray) -> np.ndarray:
    scores = np.zeros(global_rank.size, dtype=np.float64)
    positive = global_rank >= 0.8
    conditional_rank = np.clip(
        (global_rank[positive] - 0.8) / 0.2, 1e-10, 1.0 - 1e-10
    )
    values = WEIBULL_SCALE * (
        -np.log1p(-conditional_rank)
    ) ** (1.0 / WEIBULL_SHAPE)
    scores[positive] = np.minimum(values, WEIBULL_SCORE_CAP)
    return scores


def _pack_pool(
    indexes: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if indexes.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    selected = weights[indexes].astype(np.float64, copy=True)
    total = selected.sum()
    if not np.isfinite(total) or total <= 0.0:
        selected.fill(1.0 / indexes.size)
    else:
        selected /= total
    cdf = np.cumsum(selected)
    cdf[-1] = 1.0
    return indexes.astype(np.int32, copy=False), cdf


def _pack_group_pools(
    weights: np.ndarray,
    groups: np.ndarray,
    local_rank: np.ndarray,
    target_share: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_groups = int(groups.max()) + 1 if groups.size else 0
    all_ids: list[np.ndarray] = []
    all_cdf: list[np.ndarray] = []
    offsets = np.zeros(n_groups, dtype=np.int64)
    counts = np.zeros(n_groups, dtype=np.int32)
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    boundaries = np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1]) + 1
    starts = np.concatenate((np.array([0]), boundaries))
    ends = np.concatenate((boundaries, np.array([groups.size])))
    start_by_group = np.zeros(n_groups, dtype=np.int64)
    end_by_group = np.zeros(n_groups, dtype=np.int64)
    for start, end in zip(starts, ends, strict=True):
        group = int(sorted_groups[start])
        start_by_group[group] = start
        end_by_group[group] = end
    current_offset = 0
    for group in range(n_groups):
        indexes = order[start_by_group[group] : end_by_group[group]]
        if indexes.size == 0:
            offsets[group] = current_offset
            continue
        is_target = local_rank[indexes] >= 1.0 - target_share
        target = indexes[is_target]
        if target.size == 0:
            target = indexes[np.argmax(local_rank[indexes]) :][:1]
        ids, cdf = _pack_pool(target, weights)
        offsets[group] = current_offset
        counts[group] = ids.size
        all_ids.append(ids)
        all_cdf.append(cdf)
        current_offset += ids.size
    ids_out = np.concatenate(all_ids) if all_ids else np.empty(0, np.int32)
    cdf_out = np.concatenate(all_cdf) if all_cdf else np.empty(0, np.float64)
    return ids_out, cdf_out, offsets, counts


def _pack_group_alternatives(
    weights: np.ndarray,
    groups: np.ndarray,
    local_rank: np.ndarray,
    target_share: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_groups = int(groups.max()) + 1 if groups.size else 0
    all_ids: list[np.ndarray] = []
    all_cdf: list[np.ndarray] = []
    offsets = np.zeros(n_groups, dtype=np.int64)
    counts = np.zeros(n_groups, dtype=np.int32)
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    boundaries = np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1]) + 1
    starts = np.concatenate((np.array([0]), boundaries))
    ends = np.concatenate((boundaries, np.array([groups.size])))
    start_by_group = np.zeros(n_groups, dtype=np.int64)
    end_by_group = np.zeros(n_groups, dtype=np.int64)
    for start, end in zip(starts, ends, strict=True):
        group = int(sorted_groups[start])
        start_by_group[group] = start
        end_by_group[group] = end
    current_offset = 0
    for group in range(n_groups):
        indexes = order[start_by_group[group] : end_by_group[group]]
        if indexes.size == 0:
            offsets[group] = current_offset
            continue
        is_alternative = local_rank[indexes] < 1.0 - target_share
        alternatives = indexes[is_alternative]
        if alternatives.size == 0:
            alternatives = indexes
        ids, cdf = _pack_pool(alternatives, weights)
        offsets[group] = current_offset
        counts[group] = ids.size
        all_ids.append(ids)
        all_cdf.append(cdf)
        current_offset += ids.size
    ids_out = np.concatenate(all_ids) if all_ids else np.empty(0, np.int32)
    cdf_out = np.concatenate(all_cdf) if all_cdf else np.empty(0, np.float64)
    return ids_out, cdf_out, offsets, counts


def _build_choice_pools(
    male_traits: np.ndarray,
    male_groups: np.ndarray,
    scenario: Scenario,
) -> dict[str, np.ndarray]:
    global_rank = _rank_fraction(male_traits)
    local_rank = _group_rank_fraction(male_traits, male_groups)
    female_scores = _weibull_female_scores(global_rank)
    adjusted_scores = np.maximum(
        0.0,
        female_scores
        - GLOBAL_RANK_PENALTY * scenario.visibility * (1.0 - global_rank),
    )
    weights = np.exp(FEMALE_CHOICE_BETA * adjusted_scores)

    global_target = np.flatnonzero(
        global_rank >= 1.0 - scenario.target_share
    )
    if global_target.size == 0:
        global_target = np.array([int(np.argmax(global_rank))], dtype=np.int32)
    global_alternatives = np.flatnonzero(
        global_rank < 1.0 - scenario.target_share
    )
    if global_alternatives.size == 0:
        global_alternatives = np.arange(male_traits.size, dtype=np.int32)

    global_target_ids, global_target_cdf = _pack_pool(
        global_target, weights
    )
    global_alt_ids, global_alt_cdf = _pack_pool(global_alternatives, weights)
    local_target = _pack_group_pools(
        weights, male_groups, local_rank, scenario.target_share
    )
    local_alt = _pack_group_alternatives(
        weights, male_groups, local_rank, scenario.target_share
    )

    return {
        "global_rank": global_rank,
        "global_target_ids": global_target_ids,
        "global_target_cdf": global_target_cdf,
        "global_alt_ids": global_alt_ids,
        "global_alt_cdf": global_alt_cdf,
        "local_target_ids": local_target[0],
        "local_target_cdf": local_target[1],
        "local_target_offsets": local_target[2],
        "local_target_counts": local_target[3],
        "local_alt_ids": local_alt[0],
        "local_alt_cdf": local_alt[1],
        "local_alt_offsets": local_alt[2],
        "local_alt_counts": local_alt[3],
    }


@njit(cache=True)
def _sample_packed(
    ids: np.ndarray, cdf: np.ndarray, offset: int, count: int
) -> int:
    if count <= 0:
        return -1
    u = np.random.random()
    low = 0
    high = count
    while low < high:
        mid = (low + high) // 2
        if u < cdf[offset + mid]:
            high = mid
        else:
            low = mid + 1
    if low >= count:
        low = count - 1
    return int(ids[offset + low])


@njit(cache=True)
def _proposal_matching(
    mother_ids: np.ndarray,
    mother_groups: np.ndarray,
    male_capacity: np.ndarray,
    male_acceptance_scores: np.ndarray,
    visibility: float,
    alternative_probability: float,
    max_attempts: int,
    male_beta: float,
    global_target_ids: np.ndarray,
    global_target_cdf: np.ndarray,
    global_alt_ids: np.ndarray,
    global_alt_cdf: np.ndarray,
    local_target_ids: np.ndarray,
    local_target_cdf: np.ndarray,
    local_target_offsets: np.ndarray,
    local_target_counts: np.ndarray,
    local_alt_ids: np.ndarray,
    local_alt_cdf: np.ndarray,
    local_alt_offsets: np.ndarray,
    local_alt_counts: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed % 2_147_483_647)
    n_slots = mother_ids.size
    fathers = np.full(n_slots, -1, dtype=np.int32)
    search_attempts = np.zeros(n_slots, dtype=np.int16)
    prior_choices = np.full((n_slots, max_attempts), -1, dtype=np.int32)

    for attempt in range(max_attempts):
        proposal_slots = np.empty(n_slots, dtype=np.int32)
        proposal_males = np.empty(n_slots, dtype=np.int32)
        proposal_keys = np.empty(n_slots, dtype=np.int64)
        n_proposals = 0

        for slot in range(n_slots):
            if fathers[slot] >= 0:
                continue
            group = int(mother_groups[mother_ids[slot]])
            use_global = np.random.random() < visibility
            use_alt = (
                attempt > 0
                and np.random.random() < alternative_probability
            )

            candidate = -1
            for retry in range(6):
                if use_global:
                    if use_alt:
                        candidate = _sample_packed(
                            global_alt_ids,
                            global_alt_cdf,
                            0,
                            global_alt_ids.size,
                        )
                    else:
                        candidate = _sample_packed(
                            global_target_ids,
                            global_target_cdf,
                            0,
                            global_target_ids.size,
                        )
                elif use_alt:
                    if group < local_alt_offsets.size:
                        candidate = _sample_packed(
                            local_alt_ids,
                            local_alt_cdf,
                            int(local_alt_offsets[group]),
                            int(local_alt_counts[group]),
                        )
                    if candidate < 0:
                        candidate = _sample_packed(
                            global_alt_ids,
                            global_alt_cdf,
                            0,
                            global_alt_ids.size,
                        )
                else:
                    if group < local_target_offsets.size:
                        candidate = _sample_packed(
                            local_target_ids,
                            local_target_cdf,
                            int(local_target_offsets[group]),
                            int(local_target_counts[group]),
                        )
                    if candidate < 0:
                        candidate = _sample_packed(
                            global_target_ids,
                            global_target_cdf,
                            0,
                            global_target_ids.size,
                        )

                duplicate = False
                for previous in range(attempt):
                    if prior_choices[slot, previous] == candidate:
                        duplicate = True
                        break
                if not duplicate:
                    break

            if candidate < 0:
                continue
            prior_choices[slot, attempt] = candidate
            u = max(np.random.random(), 1e-12)
            gumbel = -math.log(-math.log(u))
            priority = male_beta * male_acceptance_scores[mother_ids[slot]]
            priority += gumbel
            priority_scaled = int((priority + 100.0) * 1000.0)
            proposal_slots[n_proposals] = slot
            proposal_males[n_proposals] = candidate
            proposal_keys[n_proposals] = (
                np.int64(candidate) * np.int64(1_000_000)
                - np.int64(priority_scaled)
            )
            n_proposals += 1

        if n_proposals == 0:
            break
        order = np.argsort(proposal_keys[:n_proposals])
        for position in range(n_proposals):
            proposal_index = order[position]
            slot = proposal_slots[proposal_index]
            male = proposal_males[proposal_index]
            if male_capacity[male] > 0:
                male_capacity[male] -= 1
                fathers[slot] = male
                search_attempts[slot] = attempt + 1

    for slot in range(n_slots):
        if fathers[slot] < 0:
            search_attempts[slot] = max_attempts
    return fathers, search_attempts, male_capacity


def _gini(values: np.ndarray) -> float:
    if values.size == 0 or values.sum() == 0:
        return 0.0
    sorted_values = np.sort(values.astype(np.float64))
    n = sorted_values.size
    positions = np.arange(1, n + 1, dtype=np.float64)
    return float(
        (2.0 * np.dot(positions, sorted_values) / (n * sorted_values.sum()))
        - (n + 1.0) / n
    )


def _top_share(
    traits: np.ndarray, children: np.ndarray, share: float
) -> float:
    if traits.size == 0 or children.sum() == 0:
        return 0.0
    top_n = max(1, int(math.ceil(traits.size * share)))
    indexes = np.argpartition(traits, traits.size - top_n)[-top_n:]
    return float(children[indexes].sum() / children.sum())


def _attractiveness_weights(
    male_traits: np.ndarray, cutoff: float
) -> np.ndarray:
    exponent = np.clip(REPRODUCTIVE_ELASTICITY * male_traits, -30.0, 30.0)
    gate = 1.0 / (
        1.0
        + np.exp(
            np.clip(
                -REPRODUCTIVE_LOGISTIC_SLOPE * (male_traits - cutoff),
                -60.0,
                60.0,
            )
        )
    )
    return np.exp(exponent) * gate


def _initial_groups(
    n_males: int,
    n_females: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    return _assign_groups(n_males, rng), _assign_groups(n_females, rng)


def simulate_trajectory(
    scenario: Scenario,
    replicate: int,
    generations: int = GENERATIONS,
    initial_males: int = INITIAL_MALES,
    initial_females: int = INITIAL_FEMALES,
) -> list[dict[str, float | int | str]]:
    # Common initial conditions make scenario comparisons less noisy.
    seed = BASE_SEED + replicate * 1_000_003
    rng = np.random.default_rng(seed)
    male_traits = rng.normal(0.0, 1.0, initial_males)
    female_traits = rng.normal(0.0, 1.0, initial_females)
    male_groups, female_groups = _initial_groups(
        male_traits.size, female_traits.size, rng
    )

    relative_capacity = _attractiveness_weights(
        male_traits, scenario.cutoff
    )
    lambda_zero = (
        MEAN_FEMALE_FERTILITY * female_traits.size
        / max(relative_capacity.sum(), 1e-12)
    )

    rows: list[dict[str, float | int | str]] = []
    for generation in range(1, generations + 1):
        n_males = male_traits.size
        n_females = female_traits.size
        population_start = n_males + n_females
        if n_males == 0 or n_females == 0:
            rows.append(
                _extinct_row(
                    scenario, replicate, generation, population_start
                )
            )
            continue

        family_sizes = rng.choice(
            FERTILITY_VALUES,
            size=n_females,
            p=FERTILITY_PROBABILITIES,
        ).astype(np.int16)
        mother_ids = np.repeat(
            np.arange(n_females, dtype=np.int32), family_sizes
        )
        female_potential_slots = int(mother_ids.size)
        relative_capacity = _attractiveness_weights(
            male_traits, scenario.cutoff
        )
        lambdas = lambda_zero * relative_capacity
        male_capacity = rng.poisson(lambdas).astype(np.int32)
        male_capacity_before = male_capacity.copy()

        male_rank = _rank_fraction(male_traits)
        male_interest_in_mother = np.clip(
            5.0 + MALE_RATING_SD * female_traits, 0.0, 10.0
        )
        male_groups, female_groups = _initial_groups(
            n_males, n_females, rng
        )
        pools = _build_choice_pools(
            male_traits, male_groups, scenario
        )

        max_attempts = 2 + int(round(3.0 * scenario.visibility))
        alternative_probability = math.exp(
            -ALTERNATIVE_DECAY_BASE
            - ALTERNATIVE_DECAY_VISIBILITY * scenario.visibility
        )
        matching_seed = int(rng.integers(1, 2_147_483_646))
        father_for_slot, search_attempts, remaining_capacity = (
            _proposal_matching(
                mother_ids,
                female_groups,
                male_capacity,
                male_interest_in_mother,
                scenario.visibility,
                alternative_probability,
                max_attempts,
                MALE_CHOICE_BETA,
                pools["global_target_ids"],
                pools["global_target_cdf"],
                pools["global_alt_ids"],
                pools["global_alt_cdf"],
                pools["local_target_ids"],
                pools["local_target_cdf"],
                pools["local_target_offsets"],
                pools["local_target_counts"],
                pools["local_alt_ids"],
                pools["local_alt_cdf"],
                pools["local_alt_offsets"],
                pools["local_alt_counts"],
                matching_seed,
            )
        )

        matched = father_for_slot >= 0
        fathers = father_for_slot[matched]
        mothers = mother_ids[matched]
        births = int(matched.sum())
        children_by_male = np.bincount(fathers, minlength=n_males)
        children_by_female = np.bincount(mothers, minlength=n_females)
        successful_attempts = search_attempts[matched]
        mean_search_attempts = (
            float(successful_attempts.mean())
            if successful_attempts.size
            else float(max_attempts)
        )

        rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "replicate": replicate,
                "generation": generation,
                "visibility": scenario.visibility,
                "target_share": scenario.target_share,
                "cutoff": scenario.cutoff,
                "population_start": population_start,
                "males_start": n_males,
                "females_start": n_females,
                "female_potential_slots": female_potential_slots,
                "male_capacity_slots": int(male_capacity_before.sum()),
                "births": births,
                "population_next": births,
                "unmatched_female_slots": female_potential_slots - births,
                "unused_male_slots": int(remaining_capacity.sum()),
                "female_childless_share": float(
                    np.mean(children_by_female == 0)
                ),
                "male_childless_share": float(
                    np.mean(children_by_male == 0)
                ),
                "mean_children_per_female": float(
                    children_by_female.mean()
                ),
                "mean_children_per_male": float(children_by_male.mean()),
                "male_children_gini": _gini(children_by_male),
                "male_top_1_share": _top_share(
                    male_traits, children_by_male, 0.01
                ),
                "male_top_5_share": _top_share(
                    male_traits, children_by_male, 0.05
                ),
                "male_top_20_share": _top_share(
                    male_traits, children_by_male, 0.20
                ),
                "mean_search_attempts": mean_search_attempts,
                "mean_male_trait_start": float(male_traits.mean()),
                "sd_male_trait_start": float(male_traits.std()),
                "mean_female_trait_start": float(female_traits.mean()),
                "sd_female_trait_start": float(female_traits.std()),
                "mean_trait_next": float(
                    0.5 * (male_traits[fathers] + female_traits[mothers]).mean()
                )
                if births
                else 0.0,
                "max_search_attempts": max_attempts,
            }
        )

        if births == 0:
            male_traits = np.empty(0, dtype=np.float64)
            female_traits = np.empty(0, dtype=np.float64)
            male_groups = np.empty(0, dtype=np.int32)
            female_groups = np.empty(0, dtype=np.int32)
            continue

        male_child = rng.random(births) < 0.5
        parental_mean = 0.5 * (
            male_traits[fathers] + female_traits[mothers]
        )
        male_traits = parental_mean[male_child] + rng.normal(
            0.0, INHERITANCE_NOISE_SD, int(male_child.sum())
        )
        female_traits = parental_mean[~male_child] + rng.normal(
            0.0, INHERITANCE_NOISE_SD, int((~male_child).sum())
        )
        male_groups, female_groups = _initial_groups(
            male_traits.size, female_traits.size, rng
        )

    return rows


def _extinct_row(
    scenario: Scenario,
    replicate: int,
    generation: int,
    population_start: int,
) -> dict[str, float | int | str]:
    return {
        "scenario_id": scenario.scenario_id,
        "replicate": replicate,
        "generation": generation,
        "visibility": scenario.visibility,
        "target_share": scenario.target_share,
        "cutoff": scenario.cutoff,
        "population_start": population_start,
        "males_start": 0,
        "females_start": 0,
        "female_potential_slots": 0,
        "male_capacity_slots": 0,
        "births": 0,
        "population_next": 0,
        "unmatched_female_slots": 0,
        "unused_male_slots": 0,
        "female_childless_share": 1.0,
        "male_childless_share": 1.0,
        "mean_children_per_female": 0.0,
        "mean_children_per_male": 0.0,
        "male_children_gini": 0.0,
        "male_top_1_share": 0.0,
        "male_top_5_share": 0.0,
        "male_top_20_share": 0.0,
        "mean_search_attempts": 0.0,
        "mean_male_trait_start": 0.0,
        "sd_male_trait_start": 0.0,
        "mean_female_trait_start": 0.0,
        "sd_female_trait_start": 0.0,
        "mean_trait_next": 0.0,
        "max_search_attempts": 0,
    }

