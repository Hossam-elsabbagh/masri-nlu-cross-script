import csv
from collections import Counter, defaultdict

from sklearn.metrics import classification_report, confusion_matrix

from masrinlu.data import save_json
from masrinlu.text import span_key


def prf(tp, fp, fn):
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "support": tp + fn,
    }


def score(rows, predictions, *, details=True):
    truth, guesses, errors = [], [], []
    counts = defaultdict(Counter)
    joint = slots_exact = 0
    categories = Counter()
    for row, (predicted_intent, _, predicted_slots) in zip(
        rows, predictions, strict=True
    ):
        truth.append(row["intent"])
        guesses.append(predicted_intent)
        gold = {span_key(slot) for slot in row["slots"]}
        pred = {span_key(slot) for slot in predicted_slots}
        for key, spans in (
            ("tp", gold & pred),
            ("fp", pred - gold),
            ("fn", gold - pred),
        ):
            for _, _, label in spans:
                counts[label][key] += 1
        equal_slots = gold == pred
        equal_intent = row["intent"] == predicted_intent
        slots_exact += equal_slots
        joint += equal_slots and equal_intent
        category = (
            "correct"
            if equal_intent and equal_slots
            else "slots_only"
            if equal_intent
            else "intent_only"
            if equal_slots
            else "both"
        )
        categories[category] += 1
        if category != "correct" and len(errors) < 30:
            errors.append(
                {
                    "id": row["example_id"],
                    "text": row["text"],
                    "error": category,
                    "gold_intent": row["intent"],
                    "predicted_intent": predicted_intent,
                    "gold_slots": sorted(gold),
                    "predicted_slots": sorted(pred),
                }
            )
    labels = sorted(set(truth + guesses))
    sums = sum(counts.values(), Counter())
    result = {
        "n": len(rows),
        "intent": classification_report(
            truth, guesses, output_dict=True, zero_division=0
        ),
        "slots": prf(sums["tp"], sums["fp"], sums["fn"]),
        "slot_exact_match": slots_exact / len(rows),
        "joint_exact_match": joint / len(rows),
        "error_categories": categories,
    }
    if details:
        result.update(
            confusion_labels=labels,
            confusion_matrix=confusion_matrix(truth, guesses, labels=labels).tolist(),
            per_slot={
                label: prf(c["tp"], c["fp"], c["fn"])
                for label, c in sorted(counts.items())
            },
            errors=errors,
        )
    return result


def evaluate(rows, predictions):
    result = score(rows, predictions)
    groups, by_script = defaultdict(list), defaultdict(list)
    for row, prediction in zip(rows, predictions, strict=True):
        by_script[row["script_type"]].append((row, prediction))
        groups[row["semantic_group_id"]].append((row, prediction))
    result["by_script"] = {
        script: score(*zip(*items), details=False)
        for script, items in by_script.items()
    }
    paired = [items for items in groups.values() if len(items) > 1]
    if paired:
        consistent = sum(
            len({prediction[0] for _, prediction in items}) == 1 for items in paired
        )
        correct = sum(
            all(
                prediction[0] == row["intent"]
                and {span_key(s) for s in prediction[2]}
                == {span_key(s) for s in row["slots"]}
                for row, prediction in items
            )
            for items in paired
        )
        result["paired"] = {
            "groups": len(paired),
            "intent_consistency": consistent / len(paired),
            "all_variants_jointly_correct": correct / len(paired),
        }
    if "arabic" in result["by_script"]:
        reference = result["by_script"]["arabic"]["intent"]["accuracy"]
        result["intent_accuracy_delta_from_arabic"] = {
            script: {
                "absolute": item["intent"]["accuracy"] - reference,
                "relative": (item["intent"]["accuracy"] - reference) / reference
                if reference
                else None,
            }
            for script, item in result["by_script"].items()
        }
    return result


def export(output, result):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "metrics.json", result)
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["partition", "n", "accuracy", "macro_f1", "slot_f1", "joint_em"]
        )
        for name, row in {"all": result, **result["by_script"]}.items():
            writer.writerow(
                [
                    name,
                    row["n"],
                    row["intent"]["accuracy"],
                    row["intent"]["macro avg"]["f1-score"],
                    row["slots"]["f1"],
                    row["joint_exact_match"],
                ]
            )
    labels = result["confusion_labels"]
    size = max(6, len(labels) / 4)
    fig, ax = plt.subplots(figsize=(size, size), layout="constrained")
    image = ax.imshow(result["confusion_matrix"], cmap="Blues")
    fig.colorbar(image, ax=ax, label="Examples")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set(xlabel="Predicted intent", ylabel="Reference intent")
    fig.savefig(output / "confusion.png", dpi=140)
    plt.close(fig)
