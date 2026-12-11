# Experiment matrix

| Experiment | Fit and development inputs | Held-out evaluation |
| --- | --- | --- |
| MASSIVE surface-form ablation | Raw or normalized official Arabic | Retained official test |
| Egyptian representation ablation | All three scripts, raw, Arabic normalization, or dictionary transliteration | Identical held-out triplets for each condition |
| Egyptian script transfer | Arabic variants only | Arabic, code-switched, and Arabizi variants |
| CAMeLBERT-DA and XLM-R smoke checks | Small real labeled subsets, two steps per head with frozen base | Tiny held-out subsets and checkpoint reload |
| Full transformer comparison | All training rows and validation-loss selection | Same test cohorts as the baseline |

The lexicon transliteration experiment changes only intent preprocessing. The BIO and rule-based slot pipelines operate on raw text, so their within-cohort results are repeated across intent preprocessing conditions. Full transformer runs are optional in the CLI and their status is recorded in the [results](results.md).
