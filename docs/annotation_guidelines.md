# Annotation guidelines

## Intent labels

| Label | Use when the request asks to |
| --- | --- |
| CREATE_REMINDER | Set a new reminder for an activity |
| UPDATE_REMINDER | Modify the time or date of an existing reminder |
| DELETE_REMINDER | Remove an existing reminder |
| CREATE_TASK | Add a to-do item to a list |
| COMPLETE_TASK | Mark an existing to-do item as complete |
| CREATE_EVENT | Add an event to a calendar |
| UPDATE_EVENT | Reschedule an existing event |
| DRAFT_EMAIL | Prepare an email draft for a recipient |
| OUT_OF_SCOPE | Perform an action outside this ontology |

## Slot labels and offsets

**TASK** is the activity or email subject. **DATE** is a day or relative date. **TIME** is the clock expression, including a written AM or PM marker. **EVENT** is the event name. **LOCATION** is the event location. **RECIPIENT** is the addressee. **DURATION** is reserved for elapsed time and has no labeled support in the generated pilot.

Select the shortest complete substring that carries the value. Exclude syntactic cues such as “at” or “الساعة” and unrelated punctuation. Preserve pronunciation numerals and spelling in Arabizi. Index Unicode code points in the original string using zero-based half-open intervals `[character_start, character_end)`. Save the verbatim text beside the offsets. Split or re-author examples with ambiguous intent, overlapping spans, or incompatible meanings across variants.

## Review procedure

Run data preparation and copy `data/processed/egyptian-review.csv` to a private working file. A reviewer checks the intent, script label, meaning consistency, and each raw span. Corrections should preserve the group and family keys. Mark accepted rows `reviewed` with a reviewer pseudonym. An independent reviewer adjudicates disagreements and records the resolution in `notes`. Keep generated, reviewed, and independently authored results distinct. Held-out examples authored by people should receive new family identifiers and undergo the same leakage check.

The current generator assigns `automatically_generated` and an empty reviewer field. The experimental pipeline measures the generated cohort only.

Validate the working file with `python -m masrinlu.cli validate-review data/processed/egyptian-review.csv`. This checks declared status, ontology, offsets, and split integrity. Review quality still depends on the human adjudication process.
