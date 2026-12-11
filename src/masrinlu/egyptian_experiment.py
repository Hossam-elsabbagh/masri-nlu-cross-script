"""Select an Egyptian pilot inference profile using development data."""

from pathlib import Path

import joblib

from masrinlu.baseline import predict, train
from masrinlu.data import save_json
from masrinlu.egyptian import apply_profile
from masrinlu.evaluation import evaluate, export


PROFILES = ("learned", "hybrid", "guided_slots", "guided_intent_and_slots")


def select_profile(bundle, dev):
    summaries = {}
    for profile in PROFILES:
        result = evaluate(
            dev, [apply_profile(bundle, row["text"], profile) for row in dev]
        )
        summaries[profile] = {
            "intent_accuracy": result["intent"]["accuracy"],
            "exact_entity_f1": result["slots"]["f1"],
            "joint_exact_match": result["joint_exact_match"],
        }
    winner = max(
        summaries,
        key=lambda name: (
            summaries[name]["joint_exact_match"],
            summaries[name]["exact_entity_f1"],
            summaries[name]["intent_accuracy"],
        ),
    )
    return winner, summaries


def run_egyptian_improved(fit, dev, test, *, development_only=False):
    bundle = train(fit, dev, "raw")
    winner, scores = select_profile(bundle, dev)
    root = Path("outputs/full/egyptian/improved")
    selection = {
        "selected_profile": winner,
        "selection_criteria": [
            "joint_exact_match",
            "exact_entity_f1",
            "intent_accuracy",
        ],
        "training_n": len(fit),
        "development_n": len(dev),
        "development_results": scores,
    }
    save_json(root / "selection.json", selection)
    for name, score in scores.items():
        print(f"{name}: development {score}")
    print(f"Selected from development: {winner}")
    if development_only:
        return
    bundle["egyptian_profile"] = winner
    model_path = root / "baseline.joblib"
    joblib.dump(bundle, model_path, compress=3)
    bundle = joblib.load(model_path)
    result = evaluate(test, [predict(bundle, row["text"], "egyptian") for row in test])
    result["configuration"] = selection | {"benchmark": "egyptian", "strategy": "raw"}
    export(root / "selected", result)
    print(
        f"Held-out test n={result['n']} intent={result['intent']['accuracy']:.4f} "
        f"slot_f1={result['slots']['f1']:.4f} joint={result['joint_exact_match']:.4f}"
    )
