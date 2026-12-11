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
    sources = {
        name: load_json(OUTPUTS / f"{name}-inspection.json")
        for name in ("massive", "egyptian")
    }
    for path in sorted((OUTPUTS / "full").glob("*/*/*/metrics.json")):
        study, experiment, method = path.parts[-4:-1]
        result = load_json(path)
        runs.append(summarise(study, experiment, method, result))
        if study == "egyptian" and method == "learned":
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
            lower, upper = wilson_interval(result["intent"]["accuracy"], result["n"])
            uncertainty = (
                f"The normalized MASSIVE baseline's intent accuracy has a 95% Wilson interval "
                f"of {lower} to {upper} under an independent-utterance approximation."
            )
        if (study, experiment, method) in (
            ("massive", "normalized", "learned"),
            ("egyptian", "raw", "learned"),
        ):
            labels = result["error_categories"]
            errors.append(
                f"- {study.capitalize()} ({result['n']} examples) had "
                f"{labels.get('slots_only', 0)} slot-only errors, "
                f"{labels.get('intent_only', 0)} intent-only errors, and "
                f"{labels.get('both', 0)} examples with both types of error."
            )
    for path in sorted((OUTPUTS / "quick").glob("*/*/metrics.json")):
        study, model = path.parts[-3:-1]
        result = load_json(path)
        smokes.append(
            [
                study,
                model,
                result["n"],
                result["configuration"]["device"],
                result["configuration"]["revision"],
            ]
        )
    for path in sorted((OUTPUTS / "full").glob("*/*/metrics.json")):
        study, model = path.parts[-3:-1]
        full_transformers.append(summarise(study, model, "BIO", load_json(path)))
    if not runs:
        raise FileNotFoundError(
            "Run the full baseline pipeline before building the report"
        )
    if (OUTPUTS / "sources.json").is_file():
        sources["supplementary"] = load_json(OUTPUTS / "sources.json")
    save_json(DOCS / "source_manifest.json", sources)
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
        status = "Full transformer runs\n\n" + table(LABELS, full_transformers)
    if smokes:
        status += "\n\nCompleted transformer smoke checks (frozen encoder, two steps per head)\n\n"
        status += table(
            ("Study", "Model", "Test N", "Device", "Model revision"), smokes
        )
    else:
        status += " No completed transformer smoke artifact was available at report generation."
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
        + "## Exact-match errors\n\n"
        + error_text
        + "\n\n"
        + "## Transformer verification\n\n"
        + status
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
        and row[1] in {"raw", "raw-arabic-only"}
    ]
    report = template.replace(
        "{{RESULTS}}", "\n\n".join((intro, table(LABELS, main), uncertainty, status))
    )
    report = report.replace("{{ERRORS}}", error_text)
    (DOCS / "academic_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    collect()
