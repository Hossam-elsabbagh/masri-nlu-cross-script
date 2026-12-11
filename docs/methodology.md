# Methodology

## MASSIVE source benchmark

Use release 1.1 and the `ar-SA` locale. Parse each bracketed source span and map its non-whitespace character sequence to the original utterance. Keep the official intent and entity labels and retain test membership. Discard exact normalized duplicates from lower-priority partitions and report the count. Train with the fit partition and choose the regularization parameter using development macro F1.

## Egyptian pilot

Expand each template family into groups of semantically paired requests. Use three renderings per group. Fill named placeholders before computing spans. Reserve one family per intent for development and a different family for test. Hold out lexical value pools for development and test and enforce normalized string separation. Nine held-out semantic groups yield nine test utterances per script.

## Interpretation

Compare classifiers within each benchmark. Report specimen counts with each result and use micro entity F1 over exact character spans. Joint match treats any extra, missing, mistyped, or misaligned slot as an error. Cross-script consistency can be high when predictions agree on a wrong intent, so report agreement beside all-variants joint success. The absence of independent annotations limits claims about natural writing styles.
