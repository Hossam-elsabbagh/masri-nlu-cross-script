import csv

import pytest

from masrinlu.cross_script import draft_rows, export_review
from masrinlu.review import validate_review


def test_review_csv_round_trip(tmp_path):
    path = tmp_path / "review.csv"
    export_review(path, draft_rows()[:3])
    assert validate_review(path) == {
        "examples": 3,
        "groups": 1,
        "declared_statuses": {"automatically_generated": 3},
    }


def test_reviewed_status_requires_a_reviewer(tmp_path):
    path = tmp_path / "review.csv"
    export_review(path, draft_rows()[:3])
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["annotation_status"] = "reviewed"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="reviewer pseudonym"):
        validate_review(path)
