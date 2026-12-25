"""Generate and independently audit an additional 5/45 ranking, keeping old lists intact."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cover45 import N, SIZE, TOTAL, make_ranking
from hybrid_model import KnownHistory, fingerprint, ranks_from_combinations, uniform_proposals, write_json
from hybrid_selector import CoveragePool
from model import load_draws
from number_ranges import maximum_on_date, load_schedule
from portfolio_audit import best_hit_counts
from prefix_coverage import _colex, _tables
from prefix_selection import rerank
from weighted_selection import select_mass


CUTOFFS = (1, 10, 50, 100, 250, 500, 750, SIZE)
SEED = 42


def previous_list(known, index):
    # Rebuild the existing uniform baseline from exactly the same proposal seed.
    candidates, ranks = uniform_proposals(N, known, 4096, SEED + index + 2_000_003)
    pool = CoveragePool(candidates, N)
    chosen = select_mass(pool, ranks, np.zeros(45), np.log(TOTAL), SIZE)
    tickets = candidates[chosen["selected_indices"]]
    return tickets[rerank(tickets, N)[0]]


def audit(tickets, name):
    counts = best_hit_counts(tickets, N, CUTOFFS)
    if name == "design":
        if (counts[-1, :3].sum() != 0 or not np.array_equal(counts[:, 4], 200*np.array(CUTOFFS))
                or not np.array_equal(counts[:, 5], CUTOFFS)):
            raise RuntimeError("Independent audit failed for 3+, 4+ or 5/5.")
    rows = []
    for k, row in zip(CUTOFFS, counts):
        rows.append(dict(policy=name, k=k, below3=int(row[:3].sum()), best3=int(row[3]),
                         best4=int(row[4]), best5=int(row[5]), p3plus=row[3:].sum()/TOTAL,
                         p4plus=row[4:].sum()/TOTAL, p5=row[5]/TOTAL))
    return rows


def exact_hits(tickets):
    """Count outcomes having at least one ticket with exactly j matching numbers."""
    counts = []
    for pos, table in _tables(N):
        hits = table[_colex(tickets[:, pos] - 1)]
        counts.append(np.bincount(hits.ravel(), minlength=TOTAL))
    fives = np.bincount(_colex(tickets - 1), minlength=TOTAL)
    fours = counts[1] - 5*fives
    threes = counts[0] - 4*fours - 10*fives
    if threes.min() < 0 or fours.min() < 0:
        raise RuntimeError("Invalid subset counts.")
    return dict(exact_3=int(np.count_nonzero(threes)), exact_4=int(np.count_nonzero(fours)),
                exact_5=int(np.count_nonzero(fives)), covered3=int(np.count_nonzero(counts[0])),
                covered4=int(np.count_nonzero(counts[1])))


def replay(draws):
    known, rows = KnownHistory(), []
    for i, row in enumerate(draws.itertuples(index=False)):
        if row.maximum == N and row.date <= pd.Timestamp("2026-09-05"):
            # Use only the known history. A proposed ticket can still match by chance.
            tickets = make_ranking(known.seen, SEED + i)
            hits = np.isin(tickets, row.combination).sum(axis=1)
            rows.append(dict(date=str(row.date.date()), best=int(hits.max()),
                             first_best=int(hits.argmax()+1), exact3=int((hits == 3).sum()),
                             exact4=int((hits == 4).sum()), exact5=int((hits == 5).sum())))
        known.append(row.combination)
    return known, pd.DataFrame(rows)


def run(draws, date, out):
    if (pd.isna(date) or date <= draws.date.iloc[-1] or maximum_on_date(date, load_schedule()) != N):
        raise ValueError("This design requires a 5/45 date after the last known result.")
    known, history = replay(draws)
    tickets = make_ranking(known.seen, SEED + len(draws))
    baseline = previous_list(known, len(draws))
    coverage = pd.DataFrame(audit(tickets, "design") + audit(baseline, "uniform"))
    ranking = pd.DataFrame(dict(position=np.arange(SIZE)+1, rank=ranks_from_combinations(tickets, N),
                                combination=[",".join(map(str, row)) for row in tickets],
                                date=str(date.date()), maximum=N))
    exact = {"design": exact_hits(tickets), "uniform": exact_hits(baseline)}
    for row in coverage[coverage.k == SIZE].itertuples():
        if (exact[row.policy]["covered3"] != TOTAL-row.below3
                or exact[row.policy]["covered4"] != row.best4+row.best5):
            raise RuntimeError("Independent subset counts disagree with best-match audit.")
    report = dict(records=len(draws), last_date=str(draws.date.iloc[-1].date()), date=str(date.date()),
                  data_sha256=fingerprint(draws), seed=SEED + len(draws), historical_sets=len(known.seen),
                  distinct_tickets=SIZE, possibilities=TOTAL, exhaustive=True, exact=exact,
                  current=coverage.iloc[len(CUTOFFS)-1].to_dict(),
                  baseline=coverage.iloc[-1].to_dict(), test_draws=len(history))
    out.mkdir(parents=True, exist_ok=True)
    from cover45_export import save_book
    save_book(tickets, coverage, report, history, out / "ranking.xlsx")
    for frame, key in ((ranking, "ranking"), (coverage, "coverage"), (history, "replay")):
        frame.to_csv(out / (key + ".csv"), index=False)
    write_json(out / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_cover45"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        draws = load_draws(args.data)
        date = draws.date.iloc[-1] + pd.Timedelta(days=7)
        print(run(draws, date, args.output))
