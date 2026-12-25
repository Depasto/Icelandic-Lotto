"""Reproduce the conditional-gate checks on independent and rule-driven draws."""

from pathlib import Path

from threadpoolctl import threadpool_limits

from gated_experiment import evaluate
from hybrid_model import write_json
from synthetic_history import synthetic_draws


def controls():
    results = {"seed": 423, "model_seed": 42, "size": 1809,
               "rule": "Planted sets have weight exp(+K) below the previous index midpoint, "
                       "exp(-K) otherwise. K is the overlap with the previous set."}
    for condition in ("null", "planted"):
        draws = synthetic_draws(1809, condition == "planted", seed=results["seed"])
        metrics, _, _, summary, _ = evaluate(draws, [(723, 1084), (1084, 1446)], 1446, 1808,
                                             dict(warmup=64, threads=1, seed=results["model_seed"]))
        member = summary[(summary.feature == "previous_member") & (summary.context == "previous_half")]
        metrics["previous_member_gates"] = member[["period", "value", "mean_gate"]].to_dict("records")
        results[condition] = metrics
        print(condition, metrics["selected"]["policy"],
              {k: round(v["gain"], 6) for k, v in metrics["periods"]["test"]["log_scores"].items()})
    return results


if __name__ == "__main__":
    output = Path("artifacts/set_gated")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        write_json(output / "synthetic.json", controls())
