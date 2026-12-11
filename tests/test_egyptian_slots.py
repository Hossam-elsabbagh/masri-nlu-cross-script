from masrinlu.egyptian import detect_intent, structure_slots
from masrinlu.text import entity


def extract(text, intent):
    spans = structure_slots(text, intent, [])
    assert all(
        text[s["character_start"] : s["character_end"]] == s["text"] for s in spans
    )
    return {span["slot_label"]: span["text"] for span in spans}


def test_fused_prepositions_and_weekdays():
    text = "أجل تذكير إرسال الفاتورة للخميس الساعة ١٠ صباحًا"
    assert detect_intent(text) == "UPDATE_REMINDER"
    assert extract(text, "UPDATE_REMINDER") == {
        "TASK": "إرسال الفاتورة",
        "DATE": "للخميس",
        "TIME": "١٠ صباحًا",
    }


def test_arabizi_title_keeps_internal_articles():
    text = "fakarni bel el tagroba el sa3ba el khamees at 4 PM"
    assert extract(text, "CREATE_REMINDER") == {
        "TASK": "el tagroba el sa3ba",
        "DATE": "el khamees",
        "TIME": "4 PM",
    }


def test_email_recipient_original_characters():
    text = "جهز email لـDana عن ordering a new monitor"
    assert detect_intent(text) == "DRAFT_EMAIL"
    assert extract(text, "DRAFT_EMAIL") == {
        "RECIPIENT": "Dana",
        "TASK": "ordering a new monitor",
    }


def test_out_of_scope_ignores_task_slots():
    text = "سعر التذكرة بكرة كام"
    assert detect_intent(text) == "OUT_OF_SCOPE"
    assert structure_slots(text, "OUT_OF_SCOPE", [entity(text, 12, 16, "DATE")]) == []
