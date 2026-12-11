import csv
import json
from collections import Counter, defaultdict

from masrinlu.cross_script import FAMILIES, SCRIPTS
from masrinlu.data import check_splits


SLOT_LABELS = {"DATE", "TIME", "TASK", "EVENT", "DURATION", "RECIPIENT", "LOCATION"}
STATUSES = {"draft", "automatically_generated", "reviewed", "adjudicated"}
REQUIRED = {
    "example_id",
    "semantic_group_id",
    "text",
    "script_type",
    "intent",
    "slots",
    "source",
    "origin_type",
    "annotation_status",
    "reviewer_id",
    "split",
    "notes",
    "family_id",
}


def validate_review(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing review columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Reviewer CSV is empty")
    families, groups = defaultdict(set), defaultdict(list)
    for line_number, row in enumerate(rows, start=2):
        try:
            row["slots"] = json.loads(row["slots"])
            invalid = (
                not row["family_id"].strip()
                or not row["source"].strip()
                or not row["origin_type"].strip()
                or row["script_type"] not in SCRIPTS
                or row["intent"] not in FAMILIES
                or row["annotation_status"] not in STATUSES
                or not isinstance(row["slots"], list)
                or any(slot["slot_label"] not in SLOT_LABELS for slot in row["slots"])
            )
            if invalid:
                raise ValueError("Invalid ontology, script, or provenance field")
            if (
                row["annotation_status"] in {"reviewed", "adjudicated"}
                and not row["reviewer_id"].strip()
            ):
                raise ValueError("Reviewed records require a reviewer pseudonym")
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Review CSV row {line_number}: {error}") from error
        families[row["family_id"]].add(row["split"])
        groups[row["semantic_group_id"]].append(row)
    if any(len(splits) != 1 for splits in families.values()):
        raise ValueError("Template family crosses partitions")
    check_splits(rows)
    for group_id, group in groups.items():
        if len({row["intent"] for row in group}) != 1:
            raise ValueError(f"Conflicting intents within group {group_id}")
        if len({row["script_type"] for row in group}) != len(group):
            raise ValueError(f"Duplicate script within group {group_id}")
    return {
        "examples": len(rows),
        "groups": len(groups),
        "declared_statuses": Counter(row["annotation_status"] for row in rows),
    }
