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

{{RESULTS}}

### Comparative analysis

{{COMPARISONS}}

The MASSIVE run estimates performance on retained official test examples within the source locale. The Egyptian runs compare script effects within nine matched test groups. A single example changes each script’s accuracy by over eleven percentage points. Comparisons across the two tasks also reflect differences in the ontology, annotation source, sample size, and difficulty.

### Error analysis

{{ERRORS}}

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
