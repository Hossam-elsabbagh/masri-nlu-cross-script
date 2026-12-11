# Recorded results

MASSIVE contributed 16,521 valid source rows across 60 intent labels and 55 observed slot labels. Removing 687 normalized text duplicates from development and training left 15,834 rows. The Egyptian pilot contained 813 generated examples from 271 semantic groups, with 0 human-reviewed examples.

## Full baseline runs

| Study | Experiment | Slots | Test N | Intent accuracy | Macro F1 | Entity F1 | Joint exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| egyptian | normalized | learned | 27 | 81.48% | 80.69% | 36.59% | 7.41% |
| egyptian | normalized | rules | 27 | 81.48% | 80.69% | 50.00% | 7.41% |
| egyptian | raw | learned | 27 | 81.48% | 80.69% | 36.59% | 7.41% |
| egyptian | raw | rules | 27 | 81.48% | 80.69% | 50.00% | 7.41% |
| egyptian | raw-arabic-only | learned | 27 | 48.15% | 48.89% | 12.31% | 11.11% |
| egyptian | raw-arabic-only | rules | 27 | 48.15% | 48.89% | 50.00% | 11.11% |
| egyptian | transliterated | learned | 27 | 81.48% | 80.69% | 36.59% | 7.41% |
| egyptian | transliterated | rules | 27 | 81.48% | 80.69% | 50.00% | 7.41% |
| massive | normalized | learned | 2974 | 78.95% | 73.78% | 65.95% | 52.45% |
| massive | normalized | rules | 2974 | 78.95% | 73.78% | 12.40% | 25.82% |
| massive | raw | learned | 2974 | 78.14% | 72.50% | 65.95% | 51.58% |
| massive | raw | rules | 2974 | 78.14% | 72.50% | 12.40% | 25.42% |

## Egyptian pilot by script

| Script | Experiment | Slots | Test N | Intent accuracy | Macro F1 | Entity F1 | Joint exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arabic | normalized | learned | 9 | 77.78% | 70.37% | 36.36% | 11.11% |
| code_switched | normalized | learned | 9 | 88.89% | 85.19% | 34.48% | 11.11% |
| arabizi | normalized | learned | 9 | 77.78% | 70.37% | 38.71% | 0.00% |
| arabic | raw | learned | 9 | 77.78% | 70.37% | 36.36% | 11.11% |
| code_switched | raw | learned | 9 | 88.89% | 85.19% | 34.48% | 11.11% |
| arabizi | raw | learned | 9 | 77.78% | 70.37% | 38.71% | 0.00% |
| arabic | raw-arabic-only | learned | 9 | 77.78% | 70.37% | 32.00% | 11.11% |
| code_switched | raw-arabic-only | learned | 9 | 55.56% | 48.15% | 0.00% | 11.11% |
| arabizi | raw-arabic-only | learned | 9 | 11.11% | 2.22% | 0.00% | 11.11% |
| arabic | transliterated | learned | 9 | 77.78% | 70.37% | 36.36% | 11.11% |
| code_switched | transliterated | learned | 9 | 88.89% | 85.19% | 34.48% | 11.11% |
| arabizi | transliterated | learned | 9 | 77.78% | 70.37% | 38.71% | 0.00% |

Each script contains nine generated held-out examples.

| Experiment | Groups | Intent agreement | All variants jointly correct |
| --- | --- | --- | --- |
| normalized | 9 | 55.56% | 0.00% |
| raw | 9 | 55.56% | 0.00% |
| raw-arabic-only | 9 | 11.11% | 11.11% |
| transliterated | 9 | 55.56% | 0.00% |

The normalized MASSIVE baseline's intent accuracy has a 95% Wilson interval of 77.45% to 80.38% under an independent-utterance approximation.

## Exact-match errors

- Egyptian (27 examples) had 20 slot-only errors, 0 intent-only errors, and 5 examples with both types of error.
- Massive (2974 examples) had 788 slot-only errors, 341 intent-only errors, and 285 examples with both types of error.

## Transformer verification

Full transformer comparisons are unreported.

Completed transformer smoke checks (frozen encoder, two steps per head)

| Study | Model | Test N | Device | Model revision |
| --- | --- | --- | --- | --- |
| egyptian | camelbert | 18 | cpu | 231698eab9ebf0ae7b518a64277b81b2fe829f2d |
| egyptian | xlmr | 18 | cpu | e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 |
| massive | camelbert | 18 | cpu | 231698eab9ebf0ae7b518a64277b81b2fe829f2d |
| massive | xlmr | 18 | cpu | e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 |
