"""Rule-guided span recovery for the Egyptian task ontology."""

import re

from masrinlu.baseline import rule_slots
from masrinlu.text import entity


def phrase(words):
    return re.compile(rf"(?<!\w)(?:{words})(?!\w)", re.IGNORECASE)


REMINDER = phrase(
    r"(?:ال)?(?:تذكير|تنبيه)|reminder|alert|tanbeh|tazkeer|فك[ّ]?رني|fak+k?arni"
)
CALENDAR = phrase(r"(?:ال)?(?:تقويم|حدث|ميعاد|معاد|موعد)|calendar|event|ma3ad|mi3ad")
TASK = phrase(r"(?:ال)?(?:مهام|مهم[ةه])|tasks?|to[- ]do")
MAIL = phrase(r"(?:ال)?(?:[اإ]يميل|بريد|رسال[ةه])|emails?|e-mail")
EDIT = phrase(
    r"غي[ّ]?ر|أ?ج[ّ]?ل|عد[ّ]?ل|انقل|خلي|بد[ّ]?ل|reschedule|update|change|move|"
    r"[g8]ay+[ae]r|ag+el|3ad+el|en2el|khal+y"
)
CANCEL = phrase(
    r"امسح|الغي|[اأ]لغ[ىي]|شيل|احذف|حذف|cancel|remove|delete|emsa7|elghi|sheel|e7zef"
)
DONE = phrase(
    r"خلص(?:ت|نا)?|مكتمل[ةه]?|علم|صح|done|complet(?:e|ed)|check|"
    r"(?:kh|5)ala[9s]t|(?:kh|5)el[9s]et|3al+em"
)
CREATE = phrase(
    r"حط|ضيف|أضيف|زود|اكتب|سجل(?:لي)?|رتب(?:لي)?|اعمل|جهز|صغ|عايز|محتاج|"
    r"create|add|set|new|7ot|deef|zawed|ekteb|sagel(?:ly)?|ratteb(?:ly)?|"
    r"e3mel|gahhez|seegh|3ayez|me7tag"
)
INQUIRY = phrase(
    r"الجو|مطاعم|موسيقى|سعر|تذكرة|كام|إيه|ايه|weather|restaurant|music|"
    r"se3r|kam|eh|ticket|price|how much"
)
DAY_NAMES = (
    r"السبت|الأحد|الاحد|الأثنين|الإثنين|الاثنين|الاتنين|التلات|الثلاثاء|"
    r"لل(?:سبت|أحد|احد|اتنين|اثنين|تلات|ثلاثاء|أربعاء|اربع|خميس|جمعة)|"
    r"الأربعاء|الاربعاء|الأربع|الاربع|الخميس|الجمعة|"
    r"بكرة|بكره|غدا|غدًا|النهارده|النهاردة|اليوم|"
    r"el\s*(?:sabt|a7ad|etneen|talat|arba3|5amees|khamees|gom3a|gom3ah)|"
    r"elnharda|bokra|bukra|today|tomorrow|saturday|sunday|monday|tuesday|"
    r"wednesday|thursday|friday"
)
DATE = re.compile(rf"(?<!\w)(?:[لب]ـ*)?(?P<value>{DAY_NAMES})(?!\w)", re.IGNORECASE)
TIME_CUE = phrase(r"(?:ال)?ساع[ةه]|el\s+sa3a|(?:el)?sa3a|at")
LOCATION_CUE = phrase(r"في|بداخل|في داخل|داخل|in|at|fe|fi")
TOPIC = phrase(r"عن|بخصوص|حول|about|regarding|3an|bekhosoos")
OWNER = phrase(r"بتاع(?:ه)?|خاص ب|bta3|bta3et")
SCOPE_STOP = phrase(
    r"(?:و)?خلي[هه]|يبقى|الجديد|جديد|خلاص|النهائي|w\s+khaleeh|yeb2a|el\s+gedeed|"
    r"yom|يوم|ليوم|لهذا اليوم|"
    r"(?:في|من|إلى|الي|على|لـ?)\s*(?:الـ?)?(?:calendar|list|tasks?|تقويم|قائمة|ليستة|مهام)|"
    r"(?:fel|lel|men\s+el|fe\s+el)\s+(?:calendar|tasks?|list|to[- ]do list)|"
    r"كـ?\s*(?:مهمة|new task)|كمهمة|ka\s+new task|"
    r"إنها|انها|انه|إنه|enaha|enoh|إنهاء|مكتملة|completed|done|سجلها|sagelha|"
    r"عشان\s+(?:خلصت|انتهت)|3ashan\s+(?:5elset|khala9t)"
)
LEAD = phrase(
    r"(?:ال)?(?:تذكير|تنبيه|مهمة|حدث|معاد|ميعاد|موعد|تاريخ|مسودة|بريد|رسال[ةه]|[اإ]يميل)|"
    r"reminder|alert|tanbeh|task|event|ma3ad|date|draft|email|e-mail|"
    r"(?:في|للـ|لـ|لل|إلى)\s*(?:الـ?)?(?:تقويم|مهام|قائمة المهام|calendar|task list)|"
    r"(?:fel|lel)\s+(?:calendar|tasks?|task list|to[- ]do list)|"
    r"اسمه|اسمها|esm[oh]a?|esmoh|بتاع|bta3|عشان|3ashan|على|3ala|"
    r"صح|check|قدام|oddam|2odam|عن|3an|bel|be|le"
)
ATTACHED = re.compile(r"(?:بالـ(?=[A-Za-z])|ب(?=ال|[A-Za-z])|[بل]ـ+)")
SEPARATORS = " \t\r\n،,؛;:!؟?."


def detect_intent(text):
    """Return a cue-based intent only when the request contains a domain or action cue."""
    if REMINDER.search(text):
        if CANCEL.search(text):
            return "DELETE_REMINDER"
        if EDIT.search(text):
            return "UPDATE_REMINDER"
        return "CREATE_REMINDER"
    if MAIL.search(text):
        if CREATE.search(text) or TOPIC.search(text):
            return "DRAFT_EMAIL"
    if CALENDAR.search(text):
        if EDIT.search(text):
            return "UPDATE_EVENT"
        if CREATE.search(text):
            return "CREATE_EVENT"
    if TASK.search(text) or DONE.match(text.lstrip()):
        if DONE.search(text):
            return "COMPLETE_TASK"
        if CREATE.search(text):
            return "CREATE_TASK"
    date = DATE.search(text)
    if date and CREATE.search(text) and LOCATION_CUE.search(text, date.end()):
        return "CREATE_EVENT"
    if INQUIRY.search(text):
        return "OUT_OF_SCOPE"
    return None


SLOTS_BY_INTENT = {
    "CREATE_REMINDER": {"TASK", "DATE", "TIME"},
    "UPDATE_REMINDER": {"TASK", "DATE", "TIME"},
    "DELETE_REMINDER": {"TASK"},
    "CREATE_TASK": {"TASK"},
    "COMPLETE_TASK": {"TASK"},
    "CREATE_EVENT": {"EVENT", "DATE", "TIME", "LOCATION"},
    "UPDATE_EVENT": {"EVENT", "DATE", "TIME", "LOCATION"},
    "DRAFT_EMAIL": {"RECIPIENT", "TASK"},
    "OUT_OF_SCOPE": set(),
}


def trim(text, start, end, label):
    value = text[start:end]
    skipped = len(value) - len(value.lstrip(SEPARATORS))
    value = value.strip(SEPARATORS)
    start += skipped
    return entity(text, start, start + len(value), label) if value else None


def title_start(text):
    start = len(text) - len(text.lstrip(SEPARATORS))
    action = next(
        (
            match
            for cue in (CREATE, EDIT, CANCEL, DONE, REMINDER)
            if (match := cue.match(text, start))
        ),
        None,
    )
    if not action:
        return None
    start = action.end()
    while start < len(text):
        start = len(text) - len(text[start:].lstrip(SEPARATORS))
        lead = LEAD.match(text, start)
        if not lead:
            break
        start = lead.end()
    prefix = ATTACHED.match(text, start)
    return prefix.end() if prefix else start


def structure_slots(text, intent, learned):
    allowed = SLOTS_BY_INTENT.get(intent)
    if allowed is None:
        return learned
    spans = {}
    dates = list(DATE.finditer(text)) if "DATE" in allowed else []
    if dates:
        first = dates[0]
        spans["DATE"] = entity(text, *first.span("value"), "DATE")
    times = rule_slots(text, {"TIME"} & allowed)
    if times:
        spans["TIME"] = times[0]

    if intent == "DRAFT_EMAIL":
        mail = MAIL.search(text)
        topic = TOPIC.search(text, mail.end()) if mail else None
        if mail and topic:
            start = mail.end()
            while lead := LEAD.match(
                text, len(text) - len(text[start:].lstrip(SEPARATORS))
            ):
                start = lead.end()
            tail = text[start : topic.start()]
            to = re.match(r"\s*(?:لـ*|to\b|le\b)", tail, re.IGNORECASE)
            recipient = trim(
                text, start + (to.end() if to else 0), topic.start(), "RECIPIENT"
            )
            subject = trim(text, topic.end(), len(text), "TASK")
            for slot in (recipient, subject):
                if slot:
                    spans[slot["slot_label"]] = slot

    start = title_start(text) if intent != "DRAFT_EMAIL" else None
    title = "EVENT" if "EVENT" in allowed else "TASK"
    if start is not None and title in allowed:
        boundaries = [
            slot["character_start"]
            for slot in spans.values()
            if slot["character_start"] > start
        ]
        boundaries.extend(
            match.start()
            for cue in (SCOPE_STOP, TIME_CUE)
            if (match := cue.search(text, start)) and match.start() > start
        )
        if dates and dates[0].start() > start:
            boundaries.append(dates[0].start())
            holder = LOCATION_CUE.search(text, dates[0].end())
            if holder and "LOCATION" in allowed:
                location = trim(text, holder.end(), len(text), "LOCATION")
                if location:
                    spans["LOCATION"] = location
        stop = min(boundaries, default=len(text))
        extra = OWNER.match(text, start)
        if extra and extra.end() < stop:
            start = extra.end()
        primary = trim(text, start, stop, title)
        if primary:
            spans[title] = primary

    for slot in learned:
        label = slot["slot_label"]
        if label not in allowed or label in spans:
            continue
        if not any(
            slot["character_start"] < other["character_end"]
            and slot["character_end"] > other["character_start"]
            for other in spans.values()
        ):
            spans[label] = slot
    return sorted(spans.values(), key=lambda slot: slot["character_start"])


def apply_profile(bundle, text, profile):
    from masrinlu.baseline import predict

    if profile in {"learned", "hybrid"}:
        return predict(bundle, text, profile)
    intent, margin, learned = predict(bundle, text, "learned")
    if profile == "guided_intent_and_slots":
        cue_intent = detect_intent(text)
        if cue_intent and cue_intent != intent:
            intent, margin = cue_intent, None
    return intent, margin, structure_slots(text, intent, learned)
