import argparse
import importlib.metadata
import itertools
import platform
import time
from collections import Counter
from pathlib import Path

import joblib

from masrinlu.baseline import normalized_value, predict, train
from masrinlu.cross_script import draft_rows, export_review
from masrinlu.data import (
    check_splits,
    download_massive,
    load_json,
    prepare_massive,
    save_json,
)
from masrinlu.evaluation import evaluate, export
from masrinlu.text import detect_script


PROCESSED = Path("data/processed")
OUTPUTS = Path("outputs")
BENCHMARKS = ("massive", "egyptian")
STRATEGIES = ("raw", "normalized", "transliterated")


def prepare(benchmark):
    if benchmark == "massive":
        source, manifest = download_massive(Path("data/raw"))
        rows, audit = prepare_massive(source)
        inspection = manifest | audit
    else:
        rows = draft_rows()
        export_review(PROCESSED / "egyptian-review.csv", rows)
        inspection = {
            "examples": len(rows),
            "groups": len({row["semantic_group_id"] for row in rows}),
            "partitions": Counter(row["split"] for row in rows),
            "intents": Counter(row["intent"] for row in rows),
            "slots": Counter(
                slot["slot_label"] for row in rows for slot in row["slots"]
            ),
            "annotation_status": dict(
                Counter(row["annotation_status"] for row in rows)
            ),
            "reviewed": 0,
        }
    save_json(PROCESSED / f"{benchmark}.json", rows)
    save_json(OUTPUTS / f"{benchmark}-inspection.json", inspection)
    print(f"{benchmark}: {len(rows)} usable examples")


def partitions(benchmark, mode):
    rows = load_json(PROCESSED / f"{benchmark}.json")
    check_splits(rows)
    parts = [
        [row for row in rows if row["split"] == split]
        for split in ("train", "dev", "test")
    ]
    if benchmark == "massive" and mode == "quick":
        # A stable cohort per intent, for exercising the complete code path.
        limits = (4, 2, 2)
        for index, (part, limit) in enumerate(zip(parts, limits, strict=True)):
            counts = Counter()
            selected = []
            for row in part:
                label = row["intent"]
                if counts[label] < limit:
                    selected.append(row)
                    counts[label] += 1
            parts[index] = selected
    return parts


def run_baseline(benchmark, mode, strategy, train_script):
    start = time.perf_counter()
    fit, dev, test = partitions(benchmark, mode)
    if train_script == "arabic":
        fit = [row for row in fit if row["script_type"] == "arabic"]
        dev = [row for row in dev if row["script_type"] == "arabic"]
    bundle = train(fit, dev, strategy)
    name = strategy if train_script == "all" else f"{strategy}-{train_script}-only"
    output = OUTPUTS / mode / benchmark / name
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "baseline.joblib"
    joblib.dump(bundle, model_path, compress=3)
    bundle = joblib.load(model_path)
    metadata = {
        "strategy": strategy,
        "mode": mode,
        "benchmark": benchmark,
        "train_script": train_script,
        "train_n": len(fit),
        "dev_n": len(dev),
        "intent_labels": bundle["intent"].classes_.tolist(),
        "slot_labels": bundle["slot_labels"],
        "svm_c": bundle["best_c"],
        "validation_macro_f1_by_c": bundle["validation_macro_f1_by_c"],
        "python": platform.python_version(),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
    }
    for slot_method in ("rules", "learned"):
        guesses = [predict(bundle, row["text"], slot_method) for row in test]
        report = evaluate(test, guesses)
        report["configuration"] = metadata | {"slot_method": slot_method}
        export(output / slot_method, report)
        print(
            f"{benchmark} {name} {slot_method}: n={report['n']} "
            f"accuracy={report['intent']['accuracy']:.4f} "
            f"slot_f1={report['slots']['f1']:.4f} joint={report['joint_exact_match']:.4f}"
        )
    save_json(
        output / "run.json", metadata | {"elapsed_seconds": time.perf_counter() - start}
    )


def output_prediction(bundle, text, slot_method="learned"):
    intent, score, slots = predict(bundle, text, slot_method)
    script = detect_script(text)
    warnings = []
    if script in {"latin_uncertain", "unsupported"}:
        warnings.append("The writing system could not be classified with confidence.")
    for slot in slots:
        slot["normalized_value"] = normalized_value(slot["slot_label"], slot["text"])
        if slot["slot_label"].lower() == "time" and slot["normalized_value"] is None:
            warnings.append(f"Time {slot['text']!r} has no unambiguous clock value.")
    return {
        "intent": intent,
        "decision_score": score,
        "score_type": "uncalibrated_svm_margin" if score is not None else "intent_rule",
        "slots": slots,
        "script_type": script,
        "model": "Egyptian pilot"
        if slot_method == "egyptian"
        else "TF-IDF + Linear SVM",
        "preprocessing": bundle["strategy"],
        "slot_method": slot_method,
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(prog="masrinlu")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("prepare")
    data.add_argument("--benchmark", choices=(*BENCHMARKS, "all"), default="all")
    sub.add_parser("sources")
    improve = sub.add_parser("egyptian-improved")
    improve.add_argument("--development-only", action="store_true")
    review = sub.add_parser("validate-review")
    review.add_argument("file", type=Path)
    baseline = sub.add_parser("baseline")
    baseline.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    baseline.add_argument("--mode", choices=("quick", "full"), default="full")
    baseline.add_argument("--strategy", choices=STRATEGIES, default="normalized")
    baseline.add_argument("--train-script", choices=("all", "arabic"), default="all")
    pipeline = sub.add_parser("pipeline")
    pipeline.add_argument("--mode", choices=("quick", "full"), required=True)
    pipeline.add_argument("--transformers", action="store_true")
    transformer = sub.add_parser("transformer")
    transformer.add_argument("--model", choices=("camelbert", "xlmr"), required=True)
    transformer.add_argument("--benchmark", choices=BENCHMARKS, default="massive")
    transformer.add_argument("--mode", choices=("quick", "full"), default="quick")
    transformer.add_argument(
        "--config", type=Path, default=Path("configs/transformers.json")
    )
    inference = sub.add_parser("predict")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument(
        "--slot-method",
        choices=("learned", "rules", "hybrid", "egyptian"),
        default="learned",
    )
    inference.add_argument("text")
    args = parser.parse_args()
    if args.command == "sources":
        from masrinlu.sources import inspect_sources

        inspect_sources(OUTPUTS / "sources.json")
    elif args.command == "validate-review":
        from masrinlu.review import validate_review

        print(validate_review(args.file))
    elif args.command == "egyptian-improved":
        from masrinlu.egyptian_experiment import run_egyptian_improved

        run_egyptian_improved(
            *partitions("egyptian", "full"), development_only=args.development_only
        )
    elif args.command == "prepare":
        for benchmark in BENCHMARKS if args.benchmark == "all" else (args.benchmark,):
            prepare(benchmark)
    elif args.command == "baseline":
        if args.train_script == "arabic" and args.benchmark != "egyptian":
            parser.error("--train-script arabic requires --benchmark egyptian")
        run_baseline(args.benchmark, args.mode, args.strategy, args.train_script)
    elif args.command == "predict":
        import json
        import sys

        sys.stdout.reconfigure(encoding="utf-8")
        print(
            json.dumps(
                output_prediction(
                    joblib.load(args.model),
                    args.text,
                    args.slot_method,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "transformer":
        from masrinlu.transformer import run_transformer

        run_transformer(args.model, args.benchmark, args.mode, args.config)
    else:
        for benchmark in BENCHMARKS:
            prepare(benchmark)
        run_baseline("massive", args.mode, "normalized", "all")
        run_baseline("egyptian", args.mode, "raw", "all")
        if args.mode == "full":
            for benchmark, strategy, script in (
                ("massive", "raw", "all"),
                ("egyptian", "normalized", "all"),
                ("egyptian", "transliterated", "all"),
                ("egyptian", "raw", "arabic"),
            ):
                run_baseline(benchmark, args.mode, strategy, script)
        if args.mode == "full":
            from masrinlu.egyptian_experiment import run_egyptian_improved

            run_egyptian_improved(*partitions("egyptian", "full"))
        if args.transformers:
            from masrinlu.transformer import run_transformer

            for benchmark, model in itertools.product(
                BENCHMARKS, ("camelbert", "xlmr")
            ):
                run_transformer(
                    model, benchmark, args.mode, Path("configs/transformers.json")
                )


if __name__ == "__main__":
    main()
