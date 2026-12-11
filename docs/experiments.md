# Experiment matrix

| Experiment | Fit and development inputs | Held-out evaluation |
| --- | --- | --- |
| MASSIVE surface-form ablation | Raw or normalized official Arabic | Retained official test |
| Egyptian representation ablation | All three scripts, raw, Arabic normalization, or dictionary transliteration | Identical held-out triplets for each condition |
| Egyptian script transfer | Arabic variants only | Arabic, code-switched, and Arabizi variants |
| CAMeLBERT-DA and XLM-R smoke checks | Small real labeled subsets, two steps per head with frozen base | Tiny held-out subsets and checkpoint reload |
| Full transformer comparison | All training rows and validation-loss selection | Same test cohorts as the baseline |

The lexicon transliteration experiment changes only intent preprocessing. The BIO and rule-based slot pipelines operate on raw text, so their within-cohort results are repeated across intent preprocessing conditions. Full transformer runs are optional in the CLI and their status is recorded in the [results](results.md).

## Egyptian slot improvement

The follow-up experiment compares four profiles on the existing development split. They use the same intent baseline and original code-point offsets. The guided variants detect calendar and time landmarks, trim syntactic cues around entities, and restrict output roles by intent. The intent-guided variant can use a domain and action cue when one is recognized, with the SVM as its fallback. Rule-based intent overrides carry no SVM margin.

Selection prioritizes development joint exact match, followed by exact entity F1 and intent accuracy. The selected profile is evaluated on the original held-out split to measure improvement against the previous report. The cohort is generated, previously benchmarked, and small, with nine underlying requests and no independent human review. This comparison measures the known pilot rather than an external estimate of robustness.
