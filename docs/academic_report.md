# MasriNLU

## Robust Intent Recognition and Slot Extraction Across Egyptian Arabic, Arabizi, and Code-Switched Text

Hossam Elsabbagh and Mohamed Ahmed

DSAI 353 | Natural Language Processing

### Abstract

We evaluate the joint prediction of intent and character spans in Arabic virtual-assistant utterances and a parallel pilot of Egyptian Arabic requests. The study combines an original-label MASSIVE benchmark with grouped Egyptian variants written in Arabic script, mixed Arabic and English, and Arabizi. Word and character TF-IDF with a linear SVM establishes the intent baseline. Temporal rules and a learned BIO tagger provide complementary extraction baselines. The template-generated pilot measures sensitivity to representation on a small set of held-out request families.

### Introduction

Virtual-assistant requests require a system to identify the user’s goal and extract arguments such as times, locations, and requested activities. Egyptian Arabic speakers can represent comparable requests in different scripts and may substitute English words within Arabic text. A model trained on conventional Arabic input may encounter a different sequence of tokens when these surface forms change.

### Problem statement

Given a request, predict a closed-set intent and return a set of labeled, half-open character intervals. Each interval refers to the original input. Relative dates and clock times are normalized only when explicitly supported by the text.

### Research questions

1. How reliable is a lightweight intent and slot baseline on official MASSIVE Arabic data?
2. How much do intent accuracy and exact span recovery change across three Egyptian writing styles?
3. How do normalization, conservative Arabizi conversion, and an Arabic-only training condition affect the pilot?

### Related work

FitzGerald et al. introduced MASSIVE as a localized multilingual intent and slot benchmark. Inoue et al. investigated how Arabic pretraining varieties and training scale affect downstream performance. Conneau et al. introduced XLM-R and examined multilingual transfer at scale. The two backbones in this repository support comparable intent and token classification experiments.

### Dataset description

The official `ar-SA` slice provides labeled virtual-assistant examples. The Egyptian pilot contains original template-generated requests with paired representations. The project keeps the original and custom ontologies separate. ArE-CSTD metadata were checked and its corpus text withheld because of inconsistent terms. Nile-Chat sampling required authenticated access.

### Data preprocessing

MASSIVE inline annotations are aligned to the original utterance by comparing non-whitespace characters. Unreconstructable records are counted and excluded. The normalization ablation folds selected Arabic letters and digits, strips Arabic combining marks and tatweel, and collapses whitespace. The Arabizi ablation replaces known lexical forms while preserving unknown text. Slot extraction works from raw text to preserve offsets.

### Annotation methodology

The pilot expands original templates with typed slot values. Each semantic group contains three offset-annotated variants. Template families and held-out value pools are partitioned before fitting and normalized text duplicates are audited. All automatic labels await human review. The reviewer CSV carries original offsets, status, and reviewer and notes fields.

### Model architectures

The intent baseline concatenates word-level and character-level TF-IDF representations and fits a linear SVM. The slot baselines use temporal rules and a contextual BIO tagger with a linear SVM. The improved Egyptian profile combines the SVM with domain and action cues and extracts exact spans using temporal landmarks, clitic handling, and intent-specific slot roles. The transformer implementation trains separate sequence-classification and token-classification heads over CAMeLBERT-DA or XLM-R. Token offsets determine BIO alignment, and special tokens are ignored in the loss.

### Experimental setup

Model selection uses development macro F1 for the baseline and validation loss for full transformer runs. MASSIVE uses its official partitions with cross-partition duplicates removed from lower-priority partitions. The Egyptian controlled run limits training and validation to Arabic script and evaluates all three styles. The Egyptian improvement profiles were selected by development joint exact match, with exact entity F1 and intent accuracy as tie-breakers. Full transformer runs fine-tune both task models on all fit examples and reload the best development-loss checkpoints. Smoke checks use frozen encoders and two steps per head.

### Evaluation metrics

Intent evaluation records accuracy, macro precision, recall and F1, weighted F1, per-class metrics, and confusion counts. An entity match requires the exact start, end, and type. Joint exact match requires the correct intent and every gold slot with no extra slots. Paired consistency records how often the predicted intent agrees across all variants. The group-level joint rate also requires every interpretation in a group to match.

### Results

MASSIVE contributed 16,521 valid source rows across 60 intent labels and 55 observed slot labels. Removing 687 normalized text duplicates from development and training left 15,834 rows. The Egyptian pilot contained 813 generated examples from 271 semantic groups, with 0 human-reviewed examples.

| Study | Experiment | Slots | Test N | Intent accuracy | Macro F1 | Entity F1 | Joint exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| egyptian | improved | selected | 27 | 85.19% | 81.75% | 73.33% | 51.85% |
| egyptian | raw | learned | 27 | 81.48% | 80.69% | 36.59% | 7.41% |
| egyptian | raw | rules | 27 | 81.48% | 80.69% | 50.00% | 7.41% |
| egyptian | raw-arabic-only | learned | 27 | 48.15% | 48.89% | 12.31% | 11.11% |
| egyptian | raw-arabic-only | rules | 27 | 48.15% | 48.89% | 50.00% | 11.11% |
| massive | normalized | learned | 2974 | 78.95% | 73.78% | 65.95% | 52.45% |
| massive | raw | learned | 2974 | 78.14% | 72.50% | 65.95% | 51.58% |

The normalized MASSIVE baseline's intent accuracy has a 95% Wilson interval of 77.45% to 80.38% under an independent-utterance approximation.

The Egyptian intent-and-slot profile selected on development improved exact entity F1 from 36.59% to 73.33% and joint exact match from 7.41% to 51.85% on the same 27 held-out utterances. The result measures this generated pilot.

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

### Comparative analysis

For MASSIVE Arabic, CAMeLBERT-DA led intent accuracy at 80.13%, CAMeLBERT-DA led exact entity F1 at 66.95%, and CAMeLBERT-DA led joint exact match at 55.88%.

For the Egyptian pilot, the guided profile led intent accuracy at 85.19%, the guided profile led exact entity F1 at 73.33%, and the guided profile led joint exact match at 51.85%.

The MASSIVE run estimates performance on retained official test examples within the source locale. The Egyptian runs compare script effects within nine matched test groups. A single example changes each script’s accuracy by over eleven percentage points. Comparisons across the two tasks also reflect differences in the ontology, annotation source, sample size, and difficulty.

### Error analysis

- Egyptian improved/selected (27 examples) had 9 slot-only errors, 0 intent-only errors, and 4 examples with both types of error.
- Egyptian raw/learned (27 examples) had 20 slot-only errors, 0 intent-only errors, and 5 examples with both types of error.
- Massive normalized/learned (2974 examples) had 788 slot-only errors, 341 intent-only errors, and 285 examples with both types of error.

### Limitations

The cross-script data rely on controlled templates and deterministic labels. Human-authored evaluation, spelling diversity, and independent annotation checks remain outstanding. Related meanings can still occur across distinct templates. The lexicon covers only selected Arabizi spellings. Temporal rules handle a subset of possible expressions, and time normalization is limited to cases with an unambiguous clock value.

### Ethical considerations

Training and evidence are restricted to permitted resources. The repository excludes student identifiers, downloaded corpora, and pretrained weights. The demonstration is local by default. An uncertain date, intent, or span should be checked before a reminder or calendar action is executed.

### Conclusion

The baseline supports exact-span evaluation on MASSIVE and paired comparison on the Egyptian pilot. The joint metric exposes errors that intent accuracy alone misses. Independent annotation and a naturally written Egyptian benchmark are needed to estimate reliability across everyday writing styles.

### References

1. FitzGerald et al. (2022). MASSIVE. https://arxiv.org/abs/2204.08582
2. Inoue et al. (2021). The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models. https://arxiv.org/abs/2103.06678
3. Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. https://arxiv.org/abs/1911.02116
4. Amazon Science. MASSIVE dataset card. https://huggingface.co/datasets/AmazonScience/massive
