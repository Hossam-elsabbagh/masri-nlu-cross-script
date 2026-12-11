import csv
import re

from masrinlu.data import check_splits
from masrinlu.text import entity


SCRIPTS = ("arabic", "code_switched", "arabizi")
FAMILIES = {
    "CREATE_REMINDER": (
        (
            "فكرني ب{TASK} {DATE} الساعة {TIME}",
            "فكرني بالـ{TASK} {DATE} at {TIME}",
            "fakarni bel {TASK} {DATE} el sa3a {TIME}",
        ),
        (
            "حط تذكير عشان {TASK} {DATE} {TIME}",
            "حط reminder عشان {TASK} {DATE} {TIME}",
            "7ot reminder 3ashan {TASK} {DATE} {TIME}",
        ),
        (
            "عايز تنبيه عن {TASK} {DATE} الساعة {TIME}",
            "عايز alert عن {TASK} {DATE} at {TIME}",
            "3ayez tanbeh 3an {TASK} {DATE} el sa3a {TIME}",
        ),
        (
            "سجللي تذكير ب{TASK} {DATE} الساعة {TIME}",
            "سجللي reminder ب{TASK} {DATE} at {TIME}",
            "sagelly reminder be {TASK} {DATE} at {TIME}",
        ),
        (
            "ممكن تفتكرلي {TASK} {DATE} {TIME}",
            "ممكن تفكرني بالـ{TASK} {DATE} {TIME}",
            "momken tefakkarni bel {TASK} {DATE} {TIME}",
        ),
    ),
    "UPDATE_REMINDER": (
        (
            "غير معاد تذكير {TASK} ل{DATE} الساعة {TIME}",
            "غير reminder بتاع {TASK} لـ{DATE} at {TIME}",
            "8ayar ma3ad reminder {TASK} le {DATE} at {TIME}",
        ),
        (
            "أجل تذكير {TASK} ل{DATE} {TIME}",
            "أجل reminder بتاع {TASK} ل{DATE} {TIME}",
            "aggel reminder {TASK} le {DATE} {TIME}",
        ),
        (
            "عدل التنبيه على {TASK} وخليه {DATE} {TIME}",
            "عدل alert على {TASK} وخليه {DATE} {TIME}",
            "3addel alert 3ala {TASK} w khaleeh {DATE} {TIME}",
        ),
        (
            "خلي تذكير {TASK} يبقى {DATE} الساعة {TIME}",
            "خلي reminder {TASK} يبقى {DATE} at {TIME}",
            "khally reminder {TASK} yeb2a {DATE} at {TIME}",
        ),
        (
            "انقل تذكير {TASK} ل{DATE} {TIME}",
            "انقل reminder {TASK} ل{DATE} {TIME}",
            "en2el reminder {TASK} le {DATE} {TIME}",
        ),
    ),
    "DELETE_REMINDER": (
        (
            "امسح تذكير {TASK}",
            "امسح reminder بتاع {TASK}",
            "emsa7 reminder bta3 {TASK}",
        ),
        (
            "الغي التنبيه بتاع {TASK}",
            "الغي alert بتاع {TASK}",
            "elghi alert bta3 {TASK}",
        ),
        (
            "شيل التذكير عن {TASK}",
            "شيل reminder عن {TASK}",
            "sheel reminder 3an {TASK}",
        ),
        (
            "احذف تذكير {TASK} من القائمة",
            "احذف reminder {TASK} من الليستة",
            "e7zef reminder {TASK} men el list",
        ),
        (
            "مش عايز التذكير بتاع {TASK} خلاص",
            "مش عايز reminder بتاع {TASK} خلاص",
            "mesh 3ayez reminder {TASK} 5alas",
        ),
    ),
    "CREATE_TASK": (
        (
            "حط {TASK} في قائمة المهام",
            "حط {TASK} في task list",
            "7ot {TASK} fel task list",
        ),
        ("زود مهمة {TASK}", "زود task اسمها {TASK}", "zawed task esmha {TASK}"),
        (
            "اكتب في المهام {TASK}",
            "اكتب في to-do list {TASK}",
            "ekteb fel to-do list {TASK}",
        ),
        ("سجل {TASK} كمهمة جديدة", "سجل {TASK} كـnew task", "sagel {TASK} ka new task"),
        (
            "ضيف مهمة للقائمة اسمها {TASK}",
            "ضيف للـtask list حاجة اسمها {TASK}",
            "deef lel task list 7aga esmha {TASK}",
        ),
    ),
    "COMPLETE_TASK": (
        (
            "علم على {TASK} إنها خلصت",
            "علم على {TASK} إنها done",
            "3allem 3ala {TASK} enaha done",
        ),
        (
            "خلي مهمة {TASK} مكتملة",
            "خلي task {TASK} completed",
            "khally task {TASK} completed",
        ),
        (
            "خلصت مهمة {TASK} سجلها",
            "خلصت task {TASK} سجلها",
            "khala9t task {TASK} sagelha",
        ),
        (
            "حط صح قدام {TASK} في المهام",
            "حط check قدام {TASK} في الـtasks",
            "7ot check oddam {TASK} fel tasks",
        ),
        (
            "اقفل مهمة {TASK} عشان خلصت",
            "اقفل task {TASK} عشان خلصت",
            "e2fel task {TASK} 3ashan 5elset",
        ),
    ),
    "CREATE_EVENT": (
        (
            "ضيف {EVENT} للتقويم يوم {DATE} في {LOCATION}",
            "ضيف {EVENT} للـcalendar يوم {DATE} في {LOCATION}",
            "deef {EVENT} lel calendar yom {DATE} fe {LOCATION}",
        ),
        (
            "حط ميعاد {EVENT} {DATE} في {LOCATION}",
            "حط event {EVENT} {DATE} في {LOCATION}",
            "7ot event {EVENT} {DATE} fe {LOCATION}",
        ),
        (
            "اعمل حدث اسمه {EVENT} يوم {DATE} في {LOCATION}",
            "اعمل event اسمه {EVENT} يوم {DATE} في {LOCATION}",
            "e3mel event esmo {EVENT} yom {DATE} fe {LOCATION}",
        ),
        (
            "سجل في التقويم {EVENT} {DATE} في {LOCATION}",
            "سجل في calendar {EVENT} {DATE} في {LOCATION}",
            "sagel fel calendar {EVENT} {DATE} fe {LOCATION}",
        ),
        (
            "رتبلي {EVENT} يوم {DATE} في {LOCATION}",
            "رتبلي event {EVENT} يوم {DATE} في {LOCATION}",
            "rattebly event {EVENT} yom {DATE} fe {LOCATION}",
        ),
    ),
    "UPDATE_EVENT": (
        (
            "غير ميعاد {EVENT} وخليه {DATE}",
            "غير event {EVENT} وخليه {DATE}",
            "8ayar event {EVENT} w khaleeh {DATE}",
        ),
        (
            "أجل الحدث {EVENT} ل{DATE}",
            "أجل event {EVENT} ل{DATE}",
            "aggel event {EVENT} le {DATE}",
        ),
        (
            "انقل {EVENT} في التقويم ليوم {DATE}",
            "انقل {EVENT} في calendar ليوم {DATE}",
            "en2el {EVENT} fel calendar le yom {DATE}",
        ),
        (
            "عدل تاريخ {EVENT} في التقويم ل{DATE}",
            "عدل date بتاع {EVENT} ل{DATE}",
            "3addel date bta3 {EVENT} le {DATE}",
        ),
        (
            "خلي ميعاد {EVENT} الجديد {DATE}",
            "خلي موعد event {EVENT} الجديد {DATE}",
            "khally ma3ad event {EVENT} el gedeed {DATE}",
        ),
    ),
    "DRAFT_EMAIL": (
        (
            "اكتب مسودة إيميل ل{RECIPIENT} عن {TASK}",
            "اكتب draft email لـ{RECIPIENT} عن {TASK}",
            "ekteb draft email le {RECIPIENT} 3an {TASK}",
        ),
        (
            "جهز بريد ل{RECIPIENT} بخصوص {TASK}",
            "جهز email لـ{RECIPIENT} بخصوص {TASK}",
            "gahhez email le {RECIPIENT} bekhosoos {TASK}",
        ),
        (
            "اعمل مسودة رسالة ل{RECIPIENT} عن {TASK}",
            "اعمل email draft لـ{RECIPIENT} عن {TASK}",
            "e3mel email draft le {RECIPIENT} 3an {TASK}",
        ),
        (
            "صغ إيميل ل{RECIPIENT} عن {TASK}",
            "صغ email لـ{RECIPIENT} عن {TASK}",
            "seegh email le {RECIPIENT} 3an {TASK}",
        ),
        (
            "محتاج رسالة بريد ل{RECIPIENT} بخصوص {TASK}",
            "محتاج email لـ{RECIPIENT} بخصوص {TASK}",
            "me7tag email le {RECIPIENT} bekhosoos {TASK}",
        ),
    ),
    "OUT_OF_SCOPE": (
        (
            "الجو أخباره إيه في {PLACE}",
            "عامل إيه الـweather في {PLACE}",
            "el weather 3amel eh fe {PLACE}",
        ),
        (
            "فيه مطاعم كويسة في {PLACE}",
            "فيه restaurant كويس في {PLACE}",
            "feeh restaurant kwayyes fe {PLACE}",
        ),
        (
            "ممكن تشغل موسيقى من {PLACE}",
            "ممكن تشغل music من {PLACE}",
            "momken teshaghal music men {PLACE}",
        ),
        (
            "سعر تذكرة السفر ل{PLACE} كام",
            "سعر ticket السفر ل{PLACE} كام",
            "se3r ticket el safar le {PLACE} kam",
        ),
        (
            "إيه أحسن أماكن للخروج في {PLACE}",
            "إيه أحسن spots للخروج في {PLACE}",
            "eh a7san spots lel khoroug fe {PLACE}",
        ),
    ),
}

# Values are original examples. Development and test use disjoint lexical values.
VALUES = {
    "TASK": (
        ("المذاكرة", "studying", "el mozakra"),
        ("المشتريات", "groceries", "el moshtarayat"),
        ("تنضيف البيت", "cleaning", "tandeef el beet"),
        ("تجديد الاشتراك", "subscription renewal", "tagdeed el eshterak"),
        ("استلام الطلب", "pickup", "estelam el talab"),
        ("تصليح العربية", "car repair", "taslee7 el 3arabeya"),
        ("حجز القطر", "train booking", "7agz el a6r"),
        ("تجهيز الشنطة", "packing", "tageez el shanta"),
        ("الدفع الإلكتروني", "online payment", "el daf3 el electrony"),
        ("المكالمة", "phone call", "el mokalma"),
        ("تسليم المشروع", "project submission", "tasleem el mashroo3"),
        ("التمرين", "workout", "el tamreen"),
        ("تجهيز الفطار", "breakfast prep", "tageez el fe6ar"),
        ("قراءة التقرير", "report reading", "erayet el ta2reer"),
        ("الاجتماع", "meeting", "meeting"),
        ("الفحص الطبي", "checkup", "el fa7s el teby"),
        ("ترتيب المكتب", "desk cleanup", "tarteeb el maktab"),
        ("شراء الهدية", "gift shopping", "shera2 el hedeya"),
    ),
    "EVENT": (
        ("عيد الميلاد", "birthday party", "3eed el meelad"),
        ("الورشة", "workshop", "el warsha"),
        ("المحاضرة", "lecture", "el mo7adra"),
        ("الجلسة", "session", "el galsa"),
        ("المعرض", "exhibition", "el ma3rad"),
        ("الندوة", "seminar", "el nadwa"),
        ("البروفة", "rehearsal", "el brofa"),
        ("الاحتفال", "celebration", "el e7tefal"),
        ("العشا", "dinner", "el 3asha"),
    ),
    "LOCATION": (
        ("البيت", "home", "el beet"),
        ("الجامعة", "campus", "el gam3a"),
        ("المكتب", "the office", "el maktab"),
        ("المكتبة", "the library", "el maktaba"),
        ("النادي", "the club", "el nady"),
        ("الحديقة", "the park", "el 7adee2a"),
        ("المتحف", "the museum", "el mat7af"),
        ("المركز", "the center", "el markaz"),
        ("المعمل", "the lab", "el ma3mal"),
    ),
    "RECIPIENT": (
        ("أحمد", "Ahmed", "A7mad"),
        ("سارة", "Sara", "Sara"),
        ("نور", "Nour", "Nour"),
        ("علي", "Ali", "3aly"),
        ("مريم", "Mariam", "Mariam"),
        ("يوسف", "Youssef", "Youssef"),
        ("عمر", "Omar", "3omar"),
        ("بسمة", "Basma", "Basma"),
        ("هنا", "Hana", "Hana"),
    ),
    "DATE": (
        ("السبت", "السبت", "el sabt"),
        ("الأحد", "الأحد", "el a7ad"),
        ("الاتنين", "الاتنين", "el etneen"),
        ("التلات", "التلات", "el talat"),
        ("الأربع", "الأربع", "el arba3"),
        ("الخميس", "الخميس", "el 5amees"),
        ("الجمعة", "الجمعة", "el gom3a"),
        ("النهاردة", "النهاردة", "elnharda"),
        ("بكرة", "بكرة", "bokra"),
    ),
    "TIME": (
        ("١ مساءً", "1 PM", "1 masa2an"),
        ("٢ مساءً", "2 PM", "2 masa2an"),
        ("٣ مساءً", "3 PM", "3 masa2an"),
        ("٤ مساءً", "4 PM", "4 masa2an"),
        ("٥ مساءً", "5 PM", "5 masa2an"),
        ("٧ صباحًا", "7 AM", "7 saba7an"),
        ("٨ صباحًا", "8 AM", "8 saba7an"),
        ("٩ صباحًا", "9 AM", "9 saba7an"),
        ("٦ مساءً", "6 PM", "6 masa2an"),
    ),
    "PLACE": (
        ("القاهرة", "Cairo", "el 2ahera"),
        ("إسكندرية", "Alexandria", "eskendereya"),
        ("الجيزة", "Giza", "el geeza"),
        ("أسوان", "Aswan", "aswan"),
        ("الأقصر", "Luxor", "el o2sor"),
        ("طنطا", "Tanta", "6an6a"),
        ("المنصورة", "Mansoura", "el mansoura"),
        ("دمياط", "Damietta", "domya6"),
        ("السويس", "Suez", "el sewes"),
    ),
}
PATTERN = re.compile(r"\{([A-Z]+)\}")


def draft_rows():
    rows = []
    for intent, families in FAMILIES.items():
        for family, scripts in enumerate(families):
            split = ("train", "train", "train", "dev", "test")[family]
            indices = {"train": (0, 6), "dev": (6, 8), "test": (8, 9)}
            lower, upper = indices[split]
            family_ids = f"{intent}-{family}"
            slots_in_pattern = set(PATTERN.findall(scripts[0]))
            for sample in range(9):
                values = {
                    name: VALUES[name][
                        (
                            lower
                            + (sample + sample // 6 * (index + 1)) % (upper - lower)
                            + (
                                9
                                if name == "TASK" and (sample >= 6 or split != "train")
                                else 0
                            )
                        )
                    ]
                    for index, name in enumerate(sorted(slots_in_pattern))
                }
                pattern_values = tuple(values.values())
                if not pattern_values:
                    continue
                group = f"{family_ids}-{sample}"
                for script_index, (script, pattern) in enumerate(
                    zip(SCRIPTS, scripts, strict=True)
                ):
                    text, cursor, spans = "", 0, []
                    for match in PATTERN.finditer(pattern):
                        name = match[1]
                        text += pattern[cursor : match.start()]
                        start = len(text)
                        text += values[name][script_index]
                        if name != "PLACE":
                            spans.append(entity(text, start, len(text), name))
                        cursor = match.end()
                    text += pattern[cursor:]
                    rows.append(
                        {
                            "example_id": f"{group}-{script}",
                            "semantic_group_id": group,
                            "family_id": family_ids,
                            "text": text,
                            "script_type": script,
                            "intent": intent,
                            "slots": spans,
                            "source": "MasriNLU",
                            "origin_type": "template_generated",
                            "split": split,
                            "annotation_status": "automatically_generated",
                            "reviewer_id": None,
                            "notes": "",
                        }
                    )
    # Retain one triplet per distinct representation bundle within each family.
    seen, kept = set(), []
    for start in range(0, len(rows), len(SCRIPTS)):
        group = rows[start : start + len(SCRIPTS)]
        key = tuple(row["text"] for row in group)
        if key not in seen:
            seen.add(key)
            kept.extend(group)
    check_splits(kept)
    return kept


def export_review(path, rows):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = (
            "example_id",
            "semantic_group_id",
            "family_id",
            "text",
            "script_type",
            "intent",
            "slots",
            "source",
            "origin_type",
            "split",
            "annotation_status",
            "reviewer_id",
            "notes",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {**row, "slots": json.dumps(row["slots"], ensure_ascii=False)}
            )
