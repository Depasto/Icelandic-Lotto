"""Out-of-time diagnostics of signs in the frozen shared number scorer."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from hybrid_model import check_deadline, fingerprint, split_plan, write_json
from inversion_portfolio import compare_portfolios
from model import load_draws
from number_ranges import DEFAULT_SCHEDULE, load_schedule
from shared_data import FEATURES, build_features
from shared_experiment import _summary
from shared_model import _fit
from shared_network import log_prob


LABELS = dict(zip(FEATURES, (
    "Pozycja liczby w puli", "Ekspozycja", "Częstość w całej historii",
    "Częstość ważona w czasie", "Obecność w ostatniej piątce",
    "Współwystępowanie z ostatnią piątką", "Ostatni indeks", "Zmiana indeksu",
    "Kierunek zmiany indeksu", "Wielkość puli", "Nowość liczby",
), strict=True))


@dataclass
class Effects:
    # feature effects: [date, feature, number]. Log probability deltas: [date, feature].
    logits: np.ndarray
    effects: np.ndarray
    original: np.ndarray
    uniform: np.ndarray
    off: np.ndarray
    flip: np.ndarray

    @property
    def active(self):
        return np.linalg.norm(self.effects, axis=-1) > 1e-10

    def policies(self, feature):
        delta = self.effects[:, FEATURES.index(feature)]
        return {"network": self.logits, "neutral": self.logits - delta,
                "inverted": self.logits - 2 * delta, "uniform": np.zeros_like(self.logits)}


def training_reference(x, maxima):
    """Mean over eligible number rows in the training portion only."""
    valid = np.arange(45) < np.asarray(maxima)[:, None]
    values = x[valid]
    # Keep constants exact. Rounding a constant may create spurious changes.
    return np.where(np.ptp(values, axis=0) == 0, values[0], values.mean(axis=0))


def neutral_values(x, maxima, feature_names=FEATURES):
    """Absence of new numbers is the natural baseline for the rare indicator."""
    ref = training_reference(x, maxima)
    if "newly_eligible" in feature_names:
        ref[feature_names.index("newly_eligible")] = 0.0
    return ref


def feature_effects(net, x, maxima, reference):
    """Compute full and leave-one-feature-out scores before observing any answers."""
    scores = net.logits(x, maxima)
    effects = np.empty((len(x), x.shape[-1], 45))
    changed = x.copy()
    valid = np.arange(45) < maxima[:, None]
    for j in range(x.shape[-1]):
        changed[:, :, j] = valid * reference[j]
        effects[:, j] = scores - net.logits(changed, maxima)
        changed[:, :, j] = x[:, :, j]
    return scores, effects


def evaluate_features(net, x, maxima, targets, reference):
    """Intervene on one feature at a time without retraining or changing eligibility."""
    scores, effects = feature_effects(net, x, maxima, reference)
    original = log_prob(scores, maxima, targets)
    uniform = log_prob(np.zeros_like(scores), maxima, targets)
    off = np.empty((len(x), len(FEATURES)))
    flip = np.empty_like(off)
    for j in range(len(FEATURES)):
        delta = effects[:, j]
        # Compare probability distributions after separately normalizing all three.
        off[:, j] = log_prob(scores - delta, maxima, targets) - original
        flip[:, j] = log_prob(scores - 2 * delta, maxima, targets) - original
    return Effects(scores, effects, original, uniform, off, flip)


def _fold(x, maxima, targets, start, end, args, deadline):
    # The previously chosen network used one accepted optimizer step. We freeze
    # this setting to isolate inference-time changes to the existing scorer.
    net = _fit(x, maxima, targets, args.warmup, start, 1, args.threads, args.seed, deadline)
    train = slice(args.warmup, start)
    data = slice(start, end)
    ref = neutral_values(x[train], maxima[train])
    return evaluate_features(net, x[data], maxima[data], targets[data], ref), ref


def _block_lower(folds, seed, block=8, repeats=5000):
    """Exploratory one-sided percentile bounds, resampling dates jointly within folds."""
    rng = np.random.default_rng(seed)
    totals = np.zeros((repeats, len(FEATURES)))
    length = 0
    for fold in folds:
        gain = fold.flip - fold.off
        n = len(gain)
        length += n
        width = min(n, block)
        # Circular contiguous blocks retain short-range dependence. One vector of
        # indices for all features retains their dependence on the same outcome.
        full, extra = divmod(n, width)
        cumulative = np.vstack([np.zeros((1, gain.shape[1])), np.cumsum(np.vstack([gain, gain]), axis=0)])
        starts = rng.integers(n, size=(repeats, full))
        totals += (cumulative[starts + width] - cumulative[starts]).sum(axis=1)
        if extra:
            starts = rng.integers(n, size=repeats)
            totals += cumulative[starts + extra] - cumulative[starts]
    return np.quantile(totals / length, 0.05 / len(FEATURES), axis=0)


def validation_table(folds, seed):
    """Choose one stress-test feature before seeing any test outcomes."""
    lower = _block_lower(folds, seed)
    rows = []
    for j, name in enumerate(FEATURES):
        row = {"feature": name, "label": LABELS[name], "lower_flip_vs_off": lower[j]}
        supported = lower[j] > 0
        for i, fold in enumerate(folds, 1):
            off, flip = fold.off[:, j], fold.flip[:, j]
            row[f"fold{i}_off"] = off.mean()
            row[f"fold{i}_flip_vs_off"] = (flip - off).mean()
            row[f"fold{i}_flip_vs_uniform"] = (flip + fold.original - fold.uniform).mean()
            row[f"fold{i}_active"] = int(fold.active[:, j].sum())
            supported = (supported and row[f"fold{i}_active"] >= 8 and off.mean() > 0
                         and row[f"fold{i}_flip_vs_off"] > 0 and row[f"fold{i}_flip_vs_uniform"] > 0)
        row["eligible"] = bool(supported)
        rows.append(row)
    table = pd.DataFrame(rows)
    _append_metrics(table, folds, "validation")
    return table.sort_values("validation_off", ascending=False, kind="stable").reset_index(drop=True)


def _append_metrics(table, periods, prefix):
    order = [FEATURES.index(name) for name in table.feature]
    off = np.concatenate([p.off for p in periods])[:, order]
    flip = np.concatenate([p.flip for p in periods])[:, order]
    table[prefix + "_active"] = np.concatenate([p.active for p in periods])[:, order].sum(axis=0)
    table[prefix + "_off"] = off.mean(axis=0)
    table[prefix + "_flip"] = flip.mean(axis=0)
    table[prefix + "_flip_vs_off"] = (flip - off).mean(axis=0)


def _contexts(draws, start, periods):
    from feature_context import analyze_context

    effects = np.concatenate([p.effects for p in periods])
    gains = np.concatenate([-p.off for p in periods])
    flipped = np.concatenate([p.flip - p.off for p in periods])
    return analyze_context(draws, np.arange(start, start + len(gains)), effects, gains, flipped, LABELS)


def portfolio_scores(test, worst, previous_index):
    """Keep the original comparison separate from a post-hoc conditional check."""
    scores = test.policies(worst)
    lower = np.asarray(previous_index)[:, None] < 0.5
    pair = test.policies("pair_residual_with_previous")
    for mode in ("neutral", "inverted"):
        scores[f"pair_{mode}_lower"] = np.where(lower, pair[mode], test.logits)
    return scores


def diagnostic(draws, args, deadline=None):
    boundary, stop, windows = split_plan(draws, args)
    x, _ = build_features(draws.iloc[:stop])
    maxima = draws.maximum.to_numpy(dtype=int)[:stop]
    targets = np.asarray(list(draws.combination.iloc[:stop]), dtype=int)
    folds, references = [], []
    for start, end in windows:
        fold, ref = _fold(x, maxima, targets, start, end, args, deadline)
        folds.append(fold)
        references.append(ref)
    table = validation_table(folds, args.seed)
    worst = table.feature.iloc[0]
    validation = _contexts(draws, windows[0][0], folds)
    pair = validation["pairs"].sort_values("conflicts", ascending=False, kind="stable").iloc[0]
    report = {"worst_feature": worst, "eligible": bool(table.eligible.iloc[0]),
              "most_frequent_conflict": [pair.feature_a, pair.feature_b],
              "selection": "Largest mean log P(neutral) minus log P(original) across the two earlier periods. "
                           "Report the stress test even if inversion is unsupported. No change to deployment.",
              "screen": "Both periods must show neutral > original, inverted > neutral and inverted > uniform "
                        "in mean log probability, with at least 8 active dates each. Positive exploratory lower "
                        "percentile bound for inverted vs neutral across both periods, circular blocks of 8 dates "
                        "within each period, 5000 resamples, quantile 0.05/11.",
              "reference": "Training mean across eligible rows after warmup, except newly_eligible = 0 "
                           "(no new numbers). Replace one column at a time.",
              "conditional_check": "Exploratory after viewing the feature breakdown. Neutralize or invert "
                                   "pair_residual_with_previous only when the previous normalized rank < 0.5.",
              "iterations": 1, "warmup": args.warmup, "seed": args.seed, "windows": windows,
              "first_test": boundary, "stop_exclusive": stop, "test_data_sha256": fingerprint(draws.iloc[boundary:stop]),
              "tickets": args.tickets, "proposal_count": args.proposal_count}
    test, ref = _fold(x, maxima, targets, boundary, stop, args, deadline)
    references.append(ref)
    report["neutral_values"] = [dict(zip(FEATURES, values)) for values in references]
    _append_metrics(table, [test], "test")
    contexts = {"validation": validation, "test": _contexts(draws, boundary, [test])}
    previous = draws.normalized_rank.iloc[boundary - 1:stop - 1].to_numpy(dtype=float)
    return table, report, contexts, portfolio_scores(test, worst, previous)


def _portfolio_summary(frame):
    return {**_summary(frame), "ticket_counts": {
        str(k): int(frame[f"exact_{k}"].sum()) for k in (3, 4, 5)}}


def summarize_portfolios(frame):
    summaries = {}
    for policy, group in frame.groupby("policy"):
        summaries[policy] = {**_portfolio_summary(group), "by_pool": {
            str(pool): _portfolio_summary(subset) for pool, subset in group.groupby("maximum")}}
    hits = frame.pivot(index="index", columns="policy", values="best_hits") >= 4
    paired = {}
    for other in ("network", "neutral", "uniform"):
        paired[other] = {"both": int((hits.inverted & hits[other]).sum()),
                         "inverted_only": int((hits.inverted & ~hits[other]).sum()),
                         "other_only": int((~hits.inverted & hits[other]).sum()),
                         "neither": int((~hits.inverted & ~hits[other]).sum())}
    return summaries, paired


def run(args):
    from inversion_export import save_inversion_excel

    start = time.monotonic()
    deadline = start + args.max_total_seconds
    draws = load_draws(args.data, schedule=load_schedule(args.ranges))
    table, report, contexts, scores = diagnostic(draws, args, deadline)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    report["status"] = "incomplete"
    write_json(out / "report.json", report)
    table.to_csv(out / "features.csv", index=False)
    for name in contexts["test"]:
        data = pd.concat([frames[name].assign(period=key) for key, frames in contexts.items()])
        data.to_csv(out / f"{name}.csv", index=False)
    print(f"Największa poprawa po wyłączeniu w walidacji – {LABELS[report['worst_feature']]}. "
          f"Warunek odwrócenia spełniony – {report['eligible']}.", flush=True)
    check_deadline(deadline)
    frame = compare_portfolios(draws, report["first_test"], scores, args, deadline)
    report["portfolios"], report["paired_4plus"] = summarize_portfolios(frame)
    frame.to_csv(out / "portfolios.csv", index=False)
    save_inversion_excel(table, report, out / "diagnostics.xlsx", contexts)
    check_deadline(deadline)
    report.update(status="complete", elapsed_seconds=time.monotonic() - start)
    write_json(out / "report.json", report)
    for key, row in report["portfolios"].items():
        print(f"{key} 4+ {row['at_least_4_count']}/{row['samples']}")
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    p.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    p.add_argument("--output", type=Path, default=Path("artifacts/set_inversion"))
    p.add_argument("--test-start-date", default="2019-09-21")
    p.add_argument("--test-end-date", default="2026-09-05")
    p.add_argument("--warmup", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tickets", type=int, default=1000)
    p.add_argument("--proposal-count", type=int, default=4096)
    p.add_argument("--max-total-seconds", type=int, default=300)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not 1 <= args.tickets <= args.proposal_count or args.seed < 0 or min(args.threads, args.max_total_seconds) < 1:
        p.error("Invalid sizes, time budget or seed.")
    with threadpool_limits(limits=args.threads):
        return run(args)


if __name__ == "__main__":
    main()
