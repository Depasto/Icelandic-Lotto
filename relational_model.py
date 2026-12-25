"""Relational number/history network using the shared hybrid evaluation pipeline."""

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import hybrid_model
from model import load_draws
from number_ranges import load_schedule
from overlap_scoring import hits_to_points


SOURCE_FILES = (
    "relational_model.py", "relational_network.py", "relational_data.py",
    "hybrid_model.py", "autoregressive_network.py", "hybrid_selector.py",
    "set_data.py", "overlap_scoring.py", "ranking_export.py",
)


def architecture_metadata(args):
    import hashlib

    source_root = Path(__file__).parent
    return {
        "name": "RelationalSetNetwork", "featurizer": "RelationalFeaturizer",
        "description": "Learned number embeddings and within-combination relations, strictly causal history attention, autoregressive legal-combination decoder and auxiliary scalar index head",
        "record_features": 101,
        "feature_layout": {"0:97": "Centered number membership, availability, sorted numbers, normalized historical rank and pool",
                           "97": "Historical normalized-index change versus preceding dated actual draw",
                           "98": "Sign of that historical change: -1, 0, +1",
                           "99": "Whether a preceding actual draw exists",
                           "100": "Training-relative date"},
        "history_context": "All preceding observed records; no fixed recent window and no future target features",
        "direction_output": "Direction is implied by predicted normalized index versus previous actual normalized index; no separate learned three-class direction head.",
        "relation_encoder": "45 learned number embeddings; embedding mean and pair-product mean; combination tanh encoder",
        "history_attention": "Strictly causal normalized linear attention with positive keys/queries and learned values, followed by a residual tanh and shared multiscale pooling",
        "parameters": {"number_dim": args.number_dim, "key_dim": args.key_dim,
                       "latent": args.latent, "hidden": args.hidden},
        "shared_protocol": "Same proposal mixture, selectors, strategy grid, validation/test dates, baseline and export as hybrid_model.py",
        "source_sha256": {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
                          for name in SOURCE_FILES if (source_root / name).is_file()},
    }


def fit_model(draws, args, deadline=None):
    from relational_data import RelationalFeaturizer
    from relational_network import RelationalSetNetwork

    hybrid_model.check_deadline(deadline)
    featurizer = RelationalFeaturizer().fit(draws)
    prefixes = np.arange(args.warmup, len(draws))
    records = featurizer.transform(draws.iloc[:-1])
    targets = np.asarray(list(draws.combination.iloc[prefixes]), dtype=np.int64)
    maxima = draws.maximum.to_numpy()[prefixes]
    queries = np.asarray([featurizer.query(draws.date.iloc[index], int(maxima[position]), int(index))
                          for position, index in enumerate(prefixes)])
    seconds = args.max_seconds if deadline is None else min(args.max_seconds, deadline - time.monotonic())
    if seconds <= 0:
        raise TimeoutError("Total relational run time budget reached before fitting.")
    estimator = RelationalSetNetwork(latent=args.latent, hidden=args.hidden, number_dim=args.number_dim,
                                    key_dim=args.key_dim, l2=args.l2, index_loss_weight=args.index_loss_weight,
                                    max_iter=args.max_iter, max_seconds=seconds,
                                    threads=args.threads, seed=args.seed)
    estimator.fit(records, prefixes, queries, targets, maxima)
    return estimator, featurizer


def previous_hybrid_comparison(manifest, path=Path("artifacts/set_hybrid/report.json")):
    """Only compare the same actual heldout rows and ticket budget; report history identity."""
    path = Path(path)
    if not path.is_file():
        return None
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("status") != "trained" or not isinstance(old.get("test"), dict):
        return None
    if any(old.get("split", {}).get(key) != manifest["split"][key]
           for key in ("test_first_date", "test_last_date", "test_records")):
        return None
    if not manifest.get("test_data_sha256") or old.get("test_data_sha256") != manifest["test_data_sha256"]:
        return None
    if old["test"].get("ticket_count") != manifest["proposal_generation"]["ticket_count"]:
        return None
    return {
        "label": "Previous autoregressive hybrid network; frozen saved report, different history encoder",
        "source": str(path), "same_test_dates": True, "same_test_data_sha256": True,
        "same_full_history_data_sha256": old.get("data_sha256") == manifest.get("data_sha256"),
        "previous_data_sha256": old.get("data_sha256"),
        "previous_test_data_sha256": old.get("test_data_sha256"),
        "selected_strategy": old.get("selected_strategy"), "results": old["test"],
        "comparison_note": "Historical exploratory comparison; the previous saved model/artifacts are preserved. Current shared pipeline source may contain backward-compatible factory hooks added after that run.",
    }


def parser():
    result = hybrid_model.parser()
    result.description = __doc__
    result.set_defaults(output=Path("artifacts/set_relational"))
    result.add_argument("--number-dim", type=int, default=8, help="Wymiar uczonego osadzenia liczby.")
    result.add_argument("--key-dim", type=int, default=8, help="Wymiar kluczy i zapytań uwagi historii.")
    return result


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if (not 1 <= args.tickets <= args.proposal_count or args.seed < 0
            or min(args.max_iter, args.threads, args.latent, args.hidden, args.number_dim, args.key_dim) < 1):
        argument_parser.error("Wymagane dodatnie rozmiary, proposal-count>=tickets i seed>=0.")
    numeric = [args.max_seconds, args.evaluation_seconds, args.max_total_seconds,
               args.l2, args.index_loss_weight, args.coverage_weight]
    if not np.isfinite(numeric).all() or min(numeric[:3]) <= 0 or min(numeric[3:]) < 0:
        argument_parser.error("Niepoprawne limity czasu lub współczynniki regularyzacji.")
    try:
        hits_to_points([0], args.hit_points)
        if max(args.hit_points) <= 0:
            raise ValueError("Co najmniej jedna nagroda musi być dodatnia.")
        hybrid_model.strategies(args)
    except (ValueError, TypeError) as error:
        argument_parser.error(str(error))
    deadline = time.monotonic() + args.max_total_seconds
    with threadpool_limits(limits=args.threads):
        schedule = load_schedule(args.ranges)
        draws = load_draws(args.data, schedule=schedule)
        manifest = hybrid_model.prepare(draws, schedule, args, model_metadata=architecture_metadata(args))
        manifest["previous_hybrid_comparison"] = previous_hybrid_comparison(manifest)
        hybrid_model.write_json(args.output / "preparation.json", manifest)
        print(f"Sieć relacyjna: {len(draws)} rekordów, {manifest['split']['test_records']} w teście, "
              f"101 cech rekordu, {args.threads} wątki CPU.", flush=True)
        if not args.train:
            print(f"Trening nie został uruchomiony: {args.output / 'preparation.json'}", flush=True)
            return manifest
        try:
            report = hybrid_model.train(draws, schedule, args, manifest, deadline=deadline, fit_factory=fit_model)
        except TimeoutError as error:
            progress_file = args.output / "progress.json"
            progress = json.loads(progress_file.read_text()) if progress_file.exists() else None
            hybrid_model.write_json(args.output / "report.json", {**manifest, "status": "incomplete",
                                    "training_was_run": True, "error": str(error), "progress": progress})
            raise
        summary = report["test"]
        print(f"Ranking {args.tickets}: 4+ w {summary['at_least_4_count']}/{summary['samples']}, "
              f"3+ w {summary['at_least_3_count']}/{summary['samples']}, "
              f"5 w {summary['exact5_count']}/{summary['samples']}. Raport: {args.output / 'report.json'}", flush=True)
        return report


if __name__ == "__main__":
    main()
