import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from masrinlu.text import entity, normalize, span_key


MASSIVE = "AmazonScience/massive"
REVISION = "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740"
ARCHIVE = (
    "https://amazon-massive-nlu-dataset.s3.amazonaws.com/"
    "amazon-massive-dataset-1.1.tar.gz"
)
PARTITIONS = {"train", "dev", "test"}
ANNOTATION = re.compile(r"\[([a-z_]+)\s*:\s*([^\[\]]*?)\s*\]")


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def download_massive(root):
    from huggingface_hub import HfApi, hf_hub_download

    root.mkdir(parents=True, exist_ok=True)
    dataset = HfApi().dataset_info(MASSIVE, revision=REVISION, timeout=30)
    files = [item.rfilename for item in dataset.siblings]
    arabic_file = next((name for name in files if name.endswith("/ar-SA.jsonl")), None)
    target = root / "ar-SA.jsonl"
    source = ARCHIVE
    if arabic_file:
        source = f"https://huggingface.co/datasets/{MASSIVE}/resolve/{REVISION}/{arabic_file}"
    if not target.exists():
        if arabic_file:
            downloaded = hf_hub_download(
                MASSIVE,
                arabic_file,
                repo_type="dataset",
                revision=REVISION,
            )
            payload = Path(downloaded).read_bytes()
        else:
            with urlopen(ARCHIVE, timeout=90) as response:
                with tarfile.open(fileobj=response, mode="r|gz") as archive:
                    for member in archive:
                        if member.isfile() and member.name.endswith(
                            "/data/ar-SA.jsonl"
                        ):
                            payload = archive.extractfile(member).read()
                            break
                    else:
                        raise ValueError(
                            "Arabic subset missing from the official archive"
                        )
        temp = target.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(target)
    return target, {
        "repository": MASSIVE,
        "revision": dataset.sha,
        "source": source,
        "license": "CC-BY-4.0",
        "locale": "ar-SA",
        "status": "downloaded",
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def parse_massive(row):
    text = row["utt"]
    annotated = row["annot_utt"]
    reconstructed = ANNOTATION.sub(lambda match: match[2], annotated)
    if "".join(reconstructed.split()) != "".join(text.split()):
        raise ValueError("Annotated text does not align with utterance")
    positions = [index for index, char in enumerate(text) if not char.isspace()]
    prefix = 0
    previous_end = 0
    slots = []
    for match in ANNOTATION.finditer(annotated):
        prefix += sum(
            not char.isspace() for char in annotated[previous_end : match.start()]
        )
        length = sum(not char.isspace() for char in match[2])
        if not length:
            raise ValueError("Empty source slot")
        slots.append(
            entity(
                text, positions[prefix], positions[prefix + length - 1] + 1, match[1]
            )
        )
        prefix += length
        previous_end = match.end()
    result = {
        "example_id": str(row["id"]),
        "semantic_group_id": str(row["id"]),
        "text": text,
        "script_type": "massive_ar_sa",
        "intent": row["intent"],
        "slots": slots,
        "split": row["partition"],
        "source": MASSIVE,
        "origin_type": "official",
        "annotation_status": "source_gold",
    }
    validate(result)
    return result


def validate(row):
    if not all(
        isinstance(row.get(key), str) and row[key].strip()
        for key in ("example_id", "semantic_group_id", "text", "intent")
    ):
        raise ValueError("Required text or label is missing")
    if row["split"] not in PARTITIONS:
        raise ValueError("Invalid partition")
    text = row["text"]
    boundary = 0
    for slot in sorted(row["slots"], key=span_key):
        start, end, label = span_key(slot)
        if not (
            boundary <= start < end <= len(text)
            and label
            and slot["text"] == text[start:end]
        ):
            raise ValueError("Invalid or overlapping slot annotation")
        boundary = end


def check_splits(rows):
    owners = {}
    seen_ids = set()
    for row in rows:
        validate(row)
        if row["example_id"] in seen_ids:
            raise ValueError("Duplicate example ID")
        seen_ids.add(row["example_id"])
        for key in (
            ("group", row["semantic_group_id"]),
            ("text", normalize(row["text"]).casefold()),
        ):
            if owners.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Cross-partition {key[0]} overlap")


def prepare_massive(path):
    rows, missing, malformed, schema = [], 0, Counter(), set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            source = json.loads(line)
            schema.update(source)
            if any(
                not source.get(key)
                for key in ("utt", "annot_utt", "intent", "partition")
            ):
                missing += 1
                continue
            rows.append(parse_massive(source))
        except (KeyError, ValueError, TypeError, IndexError) as error:
            malformed[type(error).__name__] += 1
    if not rows:
        raise ValueError("No valid MASSIVE records")
    # Preserve official held-out membership and audit overlapping normalized strings.
    priority = {"test": 0, "dev": 1, "train": 2}
    owners = {}
    removed = Counter()
    retained = []
    for row in sorted(rows, key=lambda value: priority[value["split"]]):
        text = normalize(row["text"]).casefold()
        if owners.setdefault(text, row["split"]) == row["split"]:
            retained.append(row)
        else:
            removed[row["split"]] += 1
    check_splits(retained)
    return retained, {
        "schema": sorted(schema),
        "missing_records": missing,
        "malformed_records": malformed,
        "source_partitions": Counter(row["split"] for row in rows),
        "excluded_cross_split_duplicates": removed,
        "effective_partitions": Counter(row["split"] for row in retained),
        "intents": Counter(row["intent"] for row in rows),
        "slots": Counter(slot["slot_label"] for row in rows for slot in row["slots"]),
    }
