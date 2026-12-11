import json
from collections import defaultdict

import joblib
import pytest

from masrinlu.baseline import normalized_value, rule_slots, train
from masrinlu.cli import output_prediction
from masrinlu.cross_script import SCRIPTS, draft_rows, export_review
from masrinlu.data import check_splits, parse_massive, prepare_massive, validate
from masrinlu.evaluation import evaluate
from masrinlu.text import align_tokens, decode_bio, detect_script, normalize, preprocess


@pytest.fixture(scope="module")
def egyptian():
    return draft_rows()


def sample(text="فكرني غدا", annotated="فكرني [date : غدا]"):
    return {
        "id": "10",
        "utt": text,
        "annot_utt": annotated,
        "intent": "calendar_set",
        "partition": "train",
    }


def test_source_parse():
    row = parse_massive(sample())
    assert row["intent"] == "calendar_set"
    assert row["slots"] == [
        {"text": "غدا", "character_start": 6, "character_end": 9, "slot_label": "date"}
    ]


def test_source_bad_annotation():
    with pytest.raises(ValueError, match="align"):
        parse_massive(sample(annotated="فكرني [date : اليوم]"))


def test_source_audit_keeps_test(tmp_path):
    path = tmp_path / "ar-SA.jsonl"
    training = sample()
    test = sample() | {"id": "11", "partition": "test"}
    missing = sample() | {"id": "12", "utt": ""}
    path.write_text(
        "\n".join(json.dumps(row) for row in (training, test, missing)),
        encoding="utf-8",
    )
    rows, report = prepare_massive(path)
    assert [row["example_id"] for row in rows] == ["11"]
    assert report["excluded_cross_split_duplicates"] == {"train": 1}
    assert report["missing_records"] == 1


def test_arabic_normalization():
    assert normalize("  إِلـى   ٦، ۷! ") == "الي 6، 7!"


def test_conservative_transliteration():
    assert (
        preprocess("fakarni meeting el sa3a 6", "transliterated")
        == "فكرني meeting el ساعة 6"
    )
    assert preprocess("MP3 X5", "transliterated") == "MP3 X5"


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("فكرني بكرة", "arabic"),
        ("فكرني بالـmeeting", "code_switched"),
        ("fakarni bokra el sa3a", "arabizi"),
        ("take a bus", "latin_uncertain"),
        ("123!", "unsupported"),
    ],
)
def test_script_detection(text, script):
    assert detect_script(text) == script


def test_alignment_and_bio():
    row = parse_massive(sample("في مكتبة البلد", "في [place : مكتبة البلد]"))
    offsets = [(0, 0), (0, 2), (3, 6), (6, 8), (9, 14), (0, 0)]
    tags = align_tokens(offsets, row["slots"])
    assert tags == [None, "O", "B-place", "I-place", "I-place", None]
    assert decode_bio(row["text"], offsets, tags) == row["slots"]


def test_invalid_spans():
    row = parse_massive(sample())
    row["slots"][0]["character_end"] = 7
    with pytest.raises(ValueError, match="slot"):
        validate(row)


def test_all_variants_and_families_stay_together(egyptian):
    by_group = defaultdict(list)
    by_family = defaultdict(set)
    for row in egyptian:
        by_group[row["semantic_group_id"]].append(row)
        by_family[row["family_id"]].add(row["split"])
    for rows in by_group.values():
        assert {row["script_type"] for row in rows} == set(SCRIPTS)
        assert len({row["split"] for row in rows}) == 1
        assert len({row["intent"] for row in rows}) == 1
        assert all(
            row["annotation_status"] == "automatically_generated" for row in rows
        )
    assert all(len(splits) == 1 for splits in by_family.values())
    check_splits(egyptian)


def test_leakage_is_rejected(egyptian):
    original = egyptian[0]
    mirrored = original | {"example_id": "x", "split": "test"}
    with pytest.raises(ValueError, match="group overlap"):
        check_splits([original, mirrored])
    mirrored["semantic_group_id"] = "new"
    with pytest.raises(ValueError, match="text overlap"):
        check_splits([original, mirrored])


def test_annotation_export(egyptian, tmp_path):
    target = tmp_path / "review.csv"
    export_review(target, egyptian[:3])
    contents = target.read_text(encoding="utf-8-sig")
    assert "reviewer_id" in contents
    assert contents.count("automatically_generated") == 3


def test_metric_exactness():
    row = parse_massive(sample())
    result = evaluate([row], [(row["intent"], 1, row["slots"])])
    assert result["slots"]["f1"] == result["joint_exact_match"] == 1
    wrong = [{**row["slots"][0], "character_end": 8}]
    result = evaluate([row], [(row["intent"], 1, wrong)])
    assert result["slots"]["f1"] == result["joint_exact_match"] == 0
    assert result["intent"]["accuracy"] == 1


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("٦ مساءً", "18:00"),
        ("12 AM", "00:00"),
        ("18:30", "18:30"),
        ("6", None),
        ("6:30", None),
        ("25:00", None),
        ("6:99 PM", None),
    ],
)
def test_time_values(text, value):
    assert normalized_value("TIME", text) == value


def test_temporal_rules_offsets():
    text = "فكرني بكرة الساعة ٦ مساءً وبعدها 30 minutes"
    slots = rule_slots(text, ["DATE", "TIME", "DURATION"])
    assert [slot["text"] for slot in slots] == ["بكرة", "٦ مساءً", "30 minutes"]
    for slot in slots:
        assert text[slot["character_start"] : slot["character_end"]] == slot["text"]


@pytest.fixture(scope="module")
def fitted(egyptian):
    labels = {"CREATE_REMINDER", "DRAFT_EMAIL"}
    fit, dev = (
        [row for row in egyptian if row["split"] == part and row["intent"] in labels]
        for part in ("train", "dev")
    )
    return train(fit, dev, "raw")


def test_train_serialize_infer(fitted, tmp_path):
    location = tmp_path / "baseline.joblib"
    joblib.dump(fitted, location)
    bundle = joblib.load(location)
    text = "فكرني بالـmeeting بكرة at 6 PM"
    result = output_prediction(bundle, text)
    assert result["intent"] == "CREATE_REMINDER"
    assert result["script_type"] == "code_switched"
    assert json.loads(json.dumps(result)) == result
    for slot in result["slots"]:
        assert text[slot["character_start"] : slot["character_end"]] == slot["text"]


@pytest.mark.parametrize("text", ["", "  ", None, 12, "a" * 2001])
def test_malformed_input(fitted, text):
    with pytest.raises(ValueError):
        output_prediction(fitted, text)
