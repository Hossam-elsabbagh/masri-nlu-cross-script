import re
import unicodedata


DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
LETTERS = str.maketrans("أإآٱى", "ااااي")
ARABIC = re.compile(r"[\u0620-\u063f\u0641-\u064a\u066e-\u06d3]")
LATIN = re.compile(r"[A-Za-z]")
ARABIZI = {
    "fakarni": "فكرني",
    "fakkarni": "فكرني",
    "bokra": "بكرة",
    "bukra": "بكرة",
    "elnharda": "النهاردة",
    "sa3a": "ساعة",
    "masa2an": "مساء",
    "saba7an": "صباحا",
    "e3mel": "اعمل",
    "7aded": "حدد",
    "5alas": "خلاص",
    "6alab": "طلب",
    "8ayar": "غير",
    "9aba7": "صباح",
    "emsa7": "امسح",
}


def normalize(text):
    text = text.translate(DIGITS).translate(LETTERS)
    return " ".join(
        "".join(
            char
            for char in text
            if char != "ـ"
            and not (
                unicodedata.category(char) == "Mn"
                and "ARABIC" in unicodedata.name(char, "")
            )
        ).split()
    )


def preprocess(text, strategy):
    if strategy == "raw":
        return text
    if strategy == "normalized":
        return normalize(text)
    if strategy == "transliterated":
        return normalize(
            re.sub(
                r"\b[a-zA-Z][a-zA-Z0-9]*\b",
                lambda match: ARABIZI.get(match[0].casefold(), match[0]),
                text,
            )
        )
    raise ValueError(f"Unknown preprocessing strategy {strategy!r}")


def detect_script(text):
    arabic, latin = ARABIC.search(text), LATIN.search(text)
    if arabic and latin:
        return "code_switched"
    if arabic:
        return "arabic"
    if latin:
        words = set(re.findall(r"\b[a-z][a-z0-9]*\b", text.lower()))
        if words & ARABIZI.keys() or re.search(r"[a-z][2356789][a-z]", text.lower()):
            return "arabizi"
        return "latin_uncertain"
    return "unsupported"


def entity(text, start, end, label):
    return {
        "character_start": start,
        "character_end": end,
        "slot_label": label,
        "text": text[start:end],
    }


def span_key(slot):
    return slot["character_start"], slot["character_end"], slot["slot_label"]


def align_tokens(offsets, slots):
    tags = []
    previous = None
    for start, end in offsets:
        if start == end:
            tags.append(None)
            continue
        matches = [
            span_key(s)
            for s in slots
            if start < s["character_end"] and end > s["character_start"]
        ]
        match = matches[0] if len(matches) == 1 else None
        tags.append(("I-" if previous == match else "B-") + match[2] if match else "O")
        previous = match
    return tags


def decode_bio(text, offsets, tags):
    slots = []
    current = None
    for (start, end), tag in zip(offsets, tags, strict=True):
        if end <= start:
            continue
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            continue
        if not tag or tag == "O":
            current = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "I" and current is not None and current["slot_label"] == label:
            current.update(
                character_end=end, text=text[current["character_start"] : end]
            )
        else:
            current = entity(text, start, end, label)
            slots.append(current)
    return slots
