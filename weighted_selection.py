"""Select tickets by the total predicted mass of distinct 4+ outcomes."""

import heapq
import math

import numpy as np

from hybrid_selector import select_portfolio


def _outcome_mass(coverage, logits, log_partition):
    """Evaluate only outcomes reachable by one of the proposed tickets."""
    numbers = coverage.candidates - 1
    member_logits = logits[numbers]
    ticket_logp = member_logits.sum(axis=1) - log_partition
    # CoveragePool lists the ticket, then one block per dropped number,
    # each with replacements in increasing order outside the original set.
    outside = np.ones((len(numbers), coverage.maximum), dtype=bool)
    outside[np.arange(len(numbers))[:, None], numbers] = False
    additions = logits[np.nonzero(outside)[1]].reshape(len(numbers), -1)
    replacement_logp = (ticket_logp[:, None] - member_logits)[:, :, None] + additions[:, None, :]
    mass = np.zeros(coverage.total_outcomes)
    mass[coverage.outcomes[:, 0]] = np.exp(ticket_logp)
    mass[coverage.outcomes[:, 1:]] = np.exp(replacement_logp.reshape(len(numbers), -1))
    return mass


def _validate(coverage, ranks, ticket_count):
    count = len(coverage.candidates)
    if (isinstance(ticket_count, (bool, np.bool_)) or not isinstance(ticket_count, (int, np.integer))
            or not 1 <= ticket_count <= count):
        raise ValueError("Invalid ticket count.")
    ranks = np.asarray(ranks, dtype=float)
    if ranks.shape != (count,) or not np.isfinite(ranks).all():
        raise ValueError("Each proposed ticket needs its lexicographic rank.")
    return ranks


def select_mass(coverage, ranks, logits, log_partition, ticket_count):
    """Greedily maximize model probability of at least one 4/5 or 5/5 hit.

    The probability of a legal outcome is proportional to the product of its
    five number weights. Only tickets are filtered for historical repetition.
    The normalizer must cover *all* legal outcomes in the active pool.
    """
    ranks = _validate(coverage, ranks, ticket_count)
    logits = np.asarray(logits, dtype=float)
    maximum = coverage.maximum
    if (logits.shape not in ((maximum,), (45,)) or not np.isfinite(logits[:maximum]).all()
            or np.ndim(log_partition) != 0 or not np.isfinite(log_partition)):
        raise ValueError("Expected finite active number logits and a scalar log partition.")
    logits = logits[:maximum]
    mass = None if np.all(logits == logits[0]) else _outcome_mass(coverage, logits, log_partition)
    return _select(coverage, ranks, mass, ticket_count)


def select_distribution(coverage, ranks, mass, ticket_count):
    """Select by a normalized joint distribution in CoveragePool's colex order.

    All legal outcomes, including historical repeats, belong in the distribution.
    Keep the input intact so the caller can evaluate other lists or outcomes.
    """
    ranks = _validate(coverage, ranks, ticket_count)
    values = np.asarray(mass, dtype=float)
    if (values.shape != (coverage.total_outcomes,) or np.min(values) < 0
            or not np.isclose(values.sum(), 1.0, rtol=1e-7, atol=0)):
        raise ValueError("Expected one finite non-negative mass per outcome, summing to one.")
    remaining = None if np.all(values == values[0]) else values.copy()
    return _select(coverage, ranks, remaining, ticket_count)


def _select(coverage, ranks, mass, ticket_count):
    """Consume a private array of remaining masses, or use exact uniform counts."""
    if mass is None:
        # Reuse the exact integer counts and tie-breaking of the original control.
        uniform = select_portfolio(
            coverage.candidates, np.full(len(ranks), -math.log(coverage.total_outcomes)),
            ranks / max(1, coverage.total_outcomes - 1), 0.5, 0.5, ticket_count,
            maximum=coverage.maximum, coverage=coverage)
        selected = uniform["selected_indices"]
        marginal = uniform["marginal_new_outcomes"]
        probabilities = marginal / coverage.total_outcomes
    else:
        covered = np.zeros(coverage.total_outcomes, dtype=bool)
        selected = np.empty(ticket_count, dtype=int)
        marginal = np.empty(ticket_count, dtype=int)
        probabilities = np.empty(ticket_count)
        # A previous gain is always an upper bound. Recompute just the stale
        # leaders until the best remaining ticket has an up-to-date gain.
        gains = mass[coverage.outcomes].sum(axis=1)
        heap = [(-gain, ranks[i], i, 0) for i, gain in enumerate(gains)]
        heapq.heapify(heap)
        for step in range(ticket_count):
            while True:
                negative, rank, i, version = heapq.heappop(heap)
                outcomes = coverage.outcomes[i]
                if version == step:
                    break
                gain = mass[outcomes].sum()
                heapq.heappush(heap, (-gain, rank, i, step))
            selected[step] = i
            probabilities[step] = -negative
            marginal[step] = len(outcomes) - np.count_nonzero(covered[outcomes])
            covered[outcomes] = True
            mass[outcomes] = 0.0
    total = int(marginal.sum())
    return {"selected_indices": selected, "marginal_new_outcomes": marginal,
            "marginal_probability": probabilities, "covered_outcomes": total,
            "uniform_future_coverage": total / coverage.total_outcomes,
            "covered_probability": float(probabilities.sum())}
