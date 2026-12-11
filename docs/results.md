# Recorded results

MASSIVE contributed 16,521 valid source rows across 60 intent labels and 55 observed slot labels. Removing 687 normalized text duplicates from development and training left 15,834 rows. The Egyptian pilot contained 813 generated examples from 271 semantic groups, with 0 human-reviewed examples.

## Full baseline runs

| Study | Experiment | Slots | Test N | Intent accuracy | Macro F1 | Entity F1 | Joint exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| egyptian | improved | selected | 27 | 85.19% | 81.75% | 73.33% | 51.85% |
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
| arabic | improved | selected | 9 | 77.78% | 74.07% | 74.07% | 55.56% |
| code_switched | improved | selected | 9 | 88.89% | 85.19% | 77.42% | 55.56% |
| arabizi | improved | selected | 9 | 88.89% | 85.19% | 68.75% | 44.44% |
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
| improved | 9 | 88.89% | 44.44% |
| normalized | 9 | 55.56% | 0.00% |
| raw | 9 | 55.56% | 0.00% |
| raw-arabic-only | 9 | 11.11% | 11.11% |
| transliterated | 9 | 55.56% | 0.00% |

The normalized MASSIVE baseline's intent accuracy has a 95% Wilson interval of 77.45% to 80.38% under an independent-utterance approximation.

## Egyptian development selection

The Egyptian intent-and-slot profile selected on development improved exact entity F1 from 36.59% to 73.33% and joint exact match from 7.41% to 51.85% on the same 27 held-out utterances. The result measures this generated pilot.

| Profile | Intent accuracy | Entity F1 | Joint exact |
| --- | --- | --- | --- |
| learned | 45.24% | 31.83% | 0.00% |
| hybrid | 45.24% | 37.68% | 2.38% |
| guided_slots | 45.24% | 89.34% | 42.86% |
| guided_intent_and_slots | 85.71% | 93.06% | 83.33% |

## Exact-match errors

- Egyptian improved/selected (27 examples) had 9 slot-only errors, 0 intent-only errors, and 4 examples with both types of error.
- Egyptian raw/learned (27 examples) had 20 slot-only errors, 0 intent-only errors, and 5 examples with both types of error.
- Massive normalized/learned (2974 examples) had 788 slot-only errors, 341 intent-only errors, and 285 examples with both types of error.

## Transformer verification

Completed full transformer runs (3 of 4)

| Study | Experiment | Slots | Test N | Intent accuracy | Macro F1 | Entity F1 | Joint exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| egyptian | camelbert | BIO | 27 | 66.67% | 62.06% | 33.03% | 11.11% |
| egyptian | xlmr | BIO | 27 | 66.67% | 61.67% | 55.10% | 25.93% |
| massive | camelbert | BIO | 2974 | 80.13% | 72.32% | 66.95% | 55.88% |

Completed transformer smoke checks (frozen encoder, two steps per head)

| Study | Model | Test N | Device | Model revision |
| --- | --- | --- | --- | --- |
| camelbert | egyptian | 18 | cpu | 231698eab9ebf0ae7b518a64277b81b2fe829f2d |
| camelbert | massive | 18 | cpu | 231698eab9ebf0ae7b518a64277b81b2fe829f2d |
| egyptian | camelbert | 18 | cpu | 231698eab9ebf0ae7b518a64277b81b2fe829f2d |
| egyptian | xlmr | 18 | cpu | e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 |
| massive | camelbert | 18 | cpu | 231698eab9ebf0ae7b518a64277b81b2fe829f2d |
| massive | xlmr | 18 | cpu | e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 |
| xlmr | egyptian | 18 | cpu | e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 |
| xlmr | massive | 18 | cpu | e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 |

### Full Egyptian transformer results by script

| Script | Experiment | Slots | Test N | Intent accuracy | Macro F1 | Entity F1 | Joint exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arabic | camelbert | BIO | 9 | 77.78% | 70.37% | 57.14% | 22.22% |
| code_switched | camelbert | BIO | 9 | 77.78% | 70.37% | 27.03% | 11.11% |
| arabizi | camelbert | BIO | 9 | 44.44% | 33.33% | 22.73% | 0.00% |
| arabic | xlmr | BIO | 9 | 55.56% | 44.44% | 54.55% | 22.22% |
| code_switched | xlmr | BIO | 9 | 77.78% | 70.37% | 78.79% | 55.56% |
| arabizi | xlmr | BIO | 9 | 66.67% | 55.56% | 31.25% | 0.00% |

### Full training and checkpoint selection

| Study | Model | Intent epochs | Best intent epoch | Slot epochs | Best slot epoch | Device |
| --- | --- | --- | --- | --- | --- | --- |
| egyptian | camelbert | 5.0 | 5.0 | 5.0 | 4.0 | cpu |
| egyptian | xlmr | 5.0 | 5.0 | 5.0 | 5.0 | cpu |
| massive | camelbert | 5.0 | 4.0 | 5.0 | 3.0 | cpu |

### Comparison of measured runs

For MASSIVE Arabic, CAMeLBERT-DA led intent accuracy at 80.13%, CAMeLBERT-DA led exact entity F1 at 66.95%, and CAMeLBERT-DA led joint exact match at 55.88%.

For the Egyptian pilot, the guided profile led intent accuracy at 85.19%, the guided profile led exact entity F1 at 73.33%, and the guided profile led joint exact match at 51.85%.
