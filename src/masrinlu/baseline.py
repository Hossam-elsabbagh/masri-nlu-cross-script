import re
from collections import defaultdict

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from masrinlu.text import align_tokens, decode_bio, entity, normalize, preprocess


WORDS = re.compile(r"\w+(?:[\u064b-\u065f\u0670]+\w*)*|[^\w\s]", re.UNICODE)
DATES = r"بكرة|بكره|غد[اًا]?|النهاردة|اليوم|tomorrow|today|bokra|bukra"
TIME = (
    r"(?P<hour>[0-9٠-٩۰-۹]{1,2})(?::(?P<minute>[0-9٠-٩۰-۹]{2}))?"
    r"(?:\s*(?P<period>am|pm|صباح[اًًا]*|مساء[ًًا]*|saba7an|masa2an))?"
)
TEMPORAL = {
    "date": re.compile(rf"(?<!\w)(?:{DATES})(?!\w)", re.I),
    "time": re.compile(rf"(?<!\w){TIME}(?!\w)", re.I),
    "duration": re.compile(
        r"\b[0-9٠-٩۰-۹]+\s*(?:دقيق[ةه]|دقائق|ساع[ةه]|ساعات|minutes?|hours?)\b",
        re.I,
    ),
}


def normalized_value(label, value):
    if label.lower() == "date":
        standard = normalize(value).lower()
        if standard in {"بكرة", "بكره", "غدا", "bokra", "bukra", "tomorrow"}:
            return "tomorrow"
        if standard in {"النهاردة", "اليوم", "today"}:
            return "today"
    if label.lower() == "time":
        match = re.fullmatch(TIME, normalize(value).lower())
        if match:
            hour, minute = int(match["hour"]), int(match["minute"] or 0)
            period = match["period"]
            if period is not None and 1 <= hour <= 12 and minute < 60:
                pm = period.startswith("مساء") or period in {"pm", "masa2an"}
                return f"{hour % 12 + 12 * pm:02}:{minute:02}"
            if period is None and (hour == 0 or 13 <= hour <= 23) and minute < 60:
                return f"{hour:02}:{minute:02}"
    return None


def rule_slots(text, labels):
    labels = {label.lower(): label for label in labels}
    slots = []
    for name in ("duration", "date", "time"):
        if name not in labels:
            continue
        for match in TEMPORAL[name].finditer(text):
            start, end = match.span()
            if (
                name == "time"
                and match["period"] is None
                and not (
                    match["minute"]
                    or re.search(
                        r"(?:الساع[ةه]|sa3a|at)\s*$",
                        text[:start],
                        re.I,
                    )
                )
            ):
                continue
            if any(
                start < s["character_end"] and end > s["character_start"] for s in slots
            ):
                continue
            slots.append(entity(text, start, end, labels[name]))
    return sorted(slots, key=lambda slot: slot["character_start"])


def tokens(text):
    return [match.span() for match in WORDS.finditer(text)]


def token_features(text, offsets):
    words = [normalize(text[a:b]).casefold() for a, b in offsets]
    features = []
    for index, word in enumerate(words):
        row = {
            "word": word,
            "prefix": word[:3],
            "suffix": word[-3:],
            "digits": word.isdecimal(),
            "first": index == 0,
            "last": index == len(words) - 1,
        }
        for delta in (-2, -1, 1, 2):
            neighbour = index + delta
            row[f"context{delta}"] = (
                words[neighbour] if 0 <= neighbour < len(words) else ""
            )
        features.append(row)
    return features


def train(train_rows, dev_rows, strategy):
    train_text = [preprocess(row["text"], strategy) for row in train_rows]
    dev_text = [preprocess(row["text"], strategy) for row in dev_rows]
    train_labels = [row["intent"] for row in train_rows]
    dev_labels = [row["intent"] for row in dev_rows]
    candidates = {}
    best_model = None
    best_score = -1
    best_c = None
    for strength in (0.3, 1.0, 3.0):
        model = make_pipeline(
            FeatureUnion(
                [
                    (
                        "word",
                        TfidfVectorizer(
                            ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"
                        ),
                    ),
                    (
                        "char",
                        TfidfVectorizer(
                            analyzer="char", ngram_range=(2, 5), sublinear_tf=True
                        ),
                    ),
                ]
            ),
            LinearSVC(C=strength, random_state=42),
        )
        model.fit(train_text, train_labels)
        score = f1_score(
            dev_labels, model.predict(dev_text), average="macro", zero_division=0
        )
        candidates[strength] = score
        if score > best_score:
            best_model, best_score, best_c = model, score, strength
    features, gold = [], []
    aligned = defaultdict(int)
    for row in train_rows:
        offsets = tokens(row["text"])
        features.extend(token_features(row["text"], offsets))
        gold.extend(align_tokens(offsets, row["slots"]))
        for slot in row["slots"]:
            aligned[slot["slot_label"]] += 1
    slot_model = None
    if len(set(gold)) > 1:
        slot_model = make_pipeline(DictVectorizer(), LinearSVC(random_state=42))
        slot_model.fit(features, gold)
    return {
        "intent": best_model,
        "slots": slot_model,
        "strategy": strategy,
        "validation_macro_f1_by_c": candidates,
        "best_c": best_c,
        "slot_labels": sorted(aligned),
    }


def predict(bundle, text, slot_method="learned"):
    if slot_method == "egyptian":
        from masrinlu.egyptian import apply_profile

        if "egyptian_profile" not in bundle:
            raise ValueError(
                "Load the Egyptian pilot artifact to use its selected profile"
            )
        return apply_profile(bundle, text, bundle["egyptian_profile"])
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a nonempty text request")
    if len(text) > 2000:
        raise ValueError("The request exceeds 2,000 characters")
    intent_model = bundle["intent"]
    prepared = preprocess(text, bundle["strategy"])
    intent = str(intent_model.predict([prepared])[0])
    scores = intent_model.decision_function([prepared])[0]
    margin = (
        abs(float(scores)) if getattr(scores, "ndim", 0) == 0 else float(max(scores))
    )
    offsets = tokens(text)
    if slot_method == "rules":
        slots = rule_slots(text, bundle["slot_labels"])
    elif offsets and bundle["slots"] is not None:
        tags = bundle["slots"].predict(token_features(text, offsets))
        slots = decode_bio(text, offsets, tags)
    else:
        slots = []
    if slot_method == "hybrid":
        temporal = rule_slots(text, bundle["slot_labels"])
        slots = [
            slot
            for slot in slots
            if not any(
                slot["character_start"] < rule["character_end"]
                and slot["character_end"] > rule["character_start"]
                for rule in temporal
            )
        ] + temporal
        slots.sort(key=lambda value: value["character_start"])
    return intent, margin, slots
