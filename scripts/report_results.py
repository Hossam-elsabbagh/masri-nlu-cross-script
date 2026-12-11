import csv
from math import sqrt
from pathlib import Path

from masrinlu.data import load_json, save_json


OUTPUTS = Path("outputs")
DOCS = Path("docs")
LABELS = (
    "Study",
    "Experiment",
    "Slots",
    "Test N",
    "Intent accuracy",
    "Macro F1",
    "Entity F1",
    "Joint exact",
)


def percent(value):
    return f"{100 * value:.2f}%"


def table(headers, rows):
    items = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in items)


def summarise(study, experiment, method, record):
    return [
        study,
        experiment,
        method,
        record["n"],
        percent(record["intent"]["accuracy"]),
        percent(record["intent"]["macro avg"]["f1-score"]),
        percent(record["slots"]["f1"]),
        percent(record["joint_exact_match"]),
    ]


def dataset_chart(audit, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels = sorted(audit["intents"], key=audit["intents"].get)
    height = max(4, len(labels) * 0.21)
    fig, ax = plt.subplots(figsize=(9, height), layout="constrained")
    ax.barh(labels, [audit["intents"][label] for label in labels], color="#245480")
    ax.set(xlabel="Source utterances", ylabel="Intent")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def wilson_interval(accuracy, count):
    z = 1.959963984540054
    denominator = 1 + z**2 / count
    middle = (accuracy + z**2 / (2 * count)) / denominator
    radius = z * sqrt(accuracy * (1 - accuracy) / count + z**2 / (4 * count**2))
    return percent(middle - radius / denominator), percent(
        middle + radius / denominator
    )


def transformer_records(mode):
    suffix = "smoke" if mode == "quick" else "full"
    published = DOCS / f"transformer_{suffix}_results.json"
    records = {}
    if published.is_file():
        for name, record in load_json(published).items():
            first, second = name.split("/", 1)
            study = record["configuration"]["benchmark"]
            model = second if first == study else first
            records[f"{study}/{model}"] = record
    for path in (OUTPUTS / mode).glob("*/*/metrics.json"):
        study, model = path.parts[-3:-1]
        record = load_json(path)
        if record["configuration"]["mode"] == mode:
            records[f"{study}/{model}"] = record
    return [(name.split("/", 1), record) for name, record in sorted(records.items())]


def compare_study(title, candidates):
    if len(candidates) < 2:
        return ""
    observations = (
        ("intent accuracy", lambda run: run["intent"]["accuracy"]),
        ("exact entity F1", lambda run: run["slots"]["f1"]),
        ("joint exact match", lambda run: run["joint_exact_match"]),
    )
    grouped_leaders = {}
    for metric, value in observations:
        best = max(value(record) for record in candidates.values())
        leaders = [name for name, result in candidates.items() if value(result) == best]
        grouped_leaders.setdefault(" and ".join(leaders), []).append(
            f"{metric} ({percent(best)})"
        )
    summaries = [
        f"{leader} led "
        + (", ".join(metrics[:-1]) + " and " if len(metrics) > 1 else "")
        + metrics[-1]
        for leader, metrics in grouped_leaders.items()
    ]
    return f"For {title}, " + ". ".join(summaries) + "."


def collect():
    runs, pilot_by_script, errors, smokes, paired, full_transformers = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    uncertainty = ""
    pilot_reference = None
    pilot_selected = None
    transformer_by_script = []
    transformer_epochs = []
    study_candidates = {"egyptian": {}, "massive": {}}
    sources = {
        name: load_json(OUTPUTS / f"{name}-inspection.json")
        for name in ("massive", "egyptian")
    }
    for path in sorted((OUTPUTS / "full").glob("*/*/*/metrics.json")):
        study, experiment, method = path.parts[-4:-1]
        result = load_json(path)
        runs.append(summarise(study, experiment, method, result))
        if (study, experiment, method) == ("egyptian", "raw", "learned"):
            pilot_reference = result
        if (study, experiment, method) == ("egyptian", "improved", "selected"):
            pilot_selected = result
            study_candidates["egyptian"]["the guided profile"] = result
        if study == "egyptian" and method in {"learned", "selected"}:
            for script, scores in result["by_script"].items():
                pilot_by_script.append(summarise(script, experiment, method, scores))
            group = result["paired"]
            paired.append(
                [
                    experiment,
                    group["groups"],
                    percent(group["intent_consistency"]),
                    percent(group["all_variants_jointly_correct"]),
                ]
            )
        if (study, experiment, method) == ("massive", "normalized", "learned"):
            study_candidates["massive"]["the normalized baseline"] = result
            lower, upper = wilson_interval(result["intent"]["accuracy"], result["n"])
            uncertainty = (
                f"The normalized MASSIVE baseline's intent accuracy has a 95% Wilson interval "
                f"of {lower} to {upper} under an independent-utterance approximation."
            )
        if (study, experiment, method) in (
            ("massive", "normalized", "learned"),
            ("egyptian", "improved", "selected"),
            ("egyptian", "raw", "learned"),
        ):
            labels = result["error_categories"]
            errors.append(
                f"- {study.capitalize()} {experiment}/{method} ({result['n']} examples) had "
                f"{labels.get('slots_only', 0)} slot-only errors, "
                f"{labels.get('intent_only', 0)} intent-only errors, and "
                f"{labels.get('both', 0)} examples with both types of error."
            )
    for (study, model), result in transformer_records("quick"):
        smokes.append(
            [
                study,
                model,
                result["n"],
                result["configuration"]["device"],
                result["configuration"]["revision"],
            ]
        )
    for (study, model), metrics in transformer_records("full"):
        model_title = {"camelbert": "CAMeLBERT-DA", "xlmr": "XLM-R"}.get(model, model)
        study_candidates[study][model_title] = metrics
        full_transformers.append(summarise(study, model, "BIO", metrics))
        if study == "egyptian":
            transformer_by_script.extend(
                summarise(script, model, "BIO", result)
                for script, result in metrics["by_script"].items()
            )
        config = metrics["configuration"]
        if "intent_epochs_completed" in config and "slots_epochs_completed" in config:
            transformer_epochs.append(
                (
                    study,
                    model,
                    config["intent_epochs_completed"],
                    config["intent_best_epoch"],
                    config["slots_epochs_completed"],
                    config["slots_best_epoch"],
                    config["device"],
                )
            )
    if not runs:
        raise FileNotFoundError(
            "Run the full baseline pipeline before building the report"
        )
    manifest_path = DOCS / "source_manifest.json"
    if (OUTPUTS / "sources.json").is_file():
        sources["supplementary"] = load_json(OUTPUTS / "sources.json")
    elif manifest_path.is_file():
        published_manifest = load_json(manifest_path)
        if "supplementary" in published_manifest:
            sources["supplementary"] = published_manifest["supplementary"]
    save_json(manifest_path, sources)
    dataset_chart(sources["egyptian"], OUTPUTS / "egyptian-intents.png")
    dataset_chart(sources["massive"], OUTPUTS / "massive-intents.png")
    massive, pilot = sources["massive"], sources["egyptian"]

    intro = (
        f"MASSIVE contributed {sum(massive['source_partitions'].values()):,} valid source rows across "
        f"{len(massive['intents'])} intent labels and {len(massive['slots'])} observed slot labels. "
        f"Removing {sum(massive['excluded_cross_split_duplicates'].values()):,} normalized text "
        f"duplicates from development and training left "
        f"{sum(massive['effective_partitions'].values()):,} rows. "
        f"The Egyptian pilot contained {pilot['examples']} generated examples from "
        f"{pilot['groups']} semantic groups, with {pilot['reviewed']} human-reviewed examples."
    )
    status = "Full transformer comparisons are unreported."
    if full_transformers:
        status = (
            f"Completed full transformer runs ({len(full_transformers)} of 4)\n\n"
            + table(LABELS, full_transformers)
        )
    if smokes:
        status += "\n\nCompleted transformer smoke checks (frozen encoder, two steps per head)\n\n"
        status += table(
            ("Study", "Model", "Test N", "Device", "Model revision"), smokes
        )
    else:
        status += " No completed transformer smoke artifact was available at report generation."
    pilot_change = ""
    development_table = ""
    if pilot_selected and pilot_reference:
        pilot_change = (
            "The Egyptian intent-and-slot profile selected on development improved exact entity F1 "
            f"from {percent(pilot_reference['slots']['f1'])} to {percent(pilot_selected['slots']['f1'])} "
            f"and joint exact match from {percent(pilot_reference['joint_exact_match'])} "
            f"to {percent(pilot_selected['joint_exact_match'])} on the same "
            f"{pilot_selected['n']} held-out utterances. "
            "The result measures this generated pilot."
        )
        development = pilot_selected["configuration"]["development_results"]
        development_table = table(
            ("Profile", "Intent accuracy", "Entity F1", "Joint exact"),
            [
                (
                    name,
                    percent(score["intent_accuracy"]),
                    percent(score["exact_entity_f1"]),
                    percent(score["joint_exact_match"]),
                )
                for name, score in development.items()
            ],
        )
    detail_transformers = ""
    if transformer_by_script:
        detail_transformers += "\n\n### Full Egyptian transformer results by script\n\n"
        detail_transformers += table(("Script", *LABELS[1:]), transformer_by_script)
    if transformer_epochs:
        detail_transformers += "\n\n### Full training and checkpoint selection\n\n"
        detail_transformers += table(
            (
                "Study",
                "Model",
                "Intent epochs",
                "Best intent epoch",
                "Slot epochs",
                "Best slot epoch",
                "Device",
            ),
            transformer_epochs,
        )
    comparisons = "\n\n".join(
        summary
        for study, label in (
            ("massive", "MASSIVE Arabic"),
            ("egyptian", "the Egyptian pilot"),
        )
        if (summary := compare_study(label, study_candidates[study]))
    )
    error_text = "\n".join(errors)
    full_table = table(LABELS, runs)
    detail = table(("Script", *LABELS[1:]), pilot_by_script)
    (DOCS / "results.md").write_text(
        "# Recorded results\n\n"
        + intro
        + "\n\n## Full baseline runs\n\n"
        + full_table
        + "\n\n## Egyptian pilot by script\n\n"
        + detail
        + "\n\nEach script contains nine generated held-out examples.\n\n"
        + table(
            (
                "Experiment",
                "Groups",
                "Intent agreement",
                "All variants jointly correct",
            ),
            paired,
        )
        + "\n\n"
        + uncertainty
        + "\n\n"
        + (
            "## Egyptian development selection\n\n"
            + pilot_change
            + "\n\n"
            + development_table
            + "\n\n"
            if development_table
            else ""
        )
        + "## Exact-match errors\n\n"
        + error_text
        + "\n\n"
        + "## Transformer verification\n\n"
        + status
        + detail_transformers
        + (
            "\n\n### Comparison of measured runs\n\n" + comparisons
            if comparisons
            else ""
        )
        + "\n",
        encoding="utf-8",
    )
    with (DOCS / "baseline_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(LABELS)
        writer.writerows(runs)
    template = (DOCS / "academic_report_template.md").read_text(encoding="utf-8")
    main = [
        row
        for row in runs
        if row[0] == "massive"
        and row[2] == "learned"
        or row[0] == "egyptian"
        and row[1] in {"raw", "raw-arabic-only", "improved"}
    ]
    report = template.replace(
        "{{RESULTS}}",
        "\n\n".join(
            x
            for x in (intro, table(LABELS, main), uncertainty, pilot_change, status)
            if x
        ),
    )
    report = report.replace("{{COMPARISONS}}", comparisons)
    report = report.replace("{{ERRORS}}", error_text)
    (DOCS / "academic_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    collect()
