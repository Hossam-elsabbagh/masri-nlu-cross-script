# Dataset card

| Source | Locale and schema | Access and license |
| --- | --- | --- |
| [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) | `ar-SA`, JSONL including `utt`, `annot_utt`, `intent`, `scenario`, and `partition` | CC BY 4.0. Hub revision `ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740` provides the legacy loader. Download falls back to the official 1.1 release archive and retains only the requested locale. |
| [ArE-CSTD](https://huggingface.co/datasets/SDAIANCAI/Ar-En-Code-Switching-Textual-Dataset) | Egyptian train and test text files verified present at `549c4d8ffeaad7d295d35101d8f95291a3b823c0` | Card metadata lists CC BY-SA 4.0 and prose specifies noncommercial use. Metadata only pending clarification. |
| [Nile-Chat Arabizi-Egypt](https://huggingface.co/datasets/UBC-NLP/nilechat-arabizi-egy) | Three Parquet shards present at `6d32974953e55eacc3f010b19533f01b9aa0ce50` | Gated, CC BY-NC 4.0. The bounded sampling request returned HTTP 401. |
| MasriNLU Egyptian pilot | UTF-8 template-generated records and parallel script variants with Python character offsets | Original draft material. Human reviewer count is zero. |

MASSIVE Arabic is a localized Saudi Arabic benchmark. Intent and slot names are carried through from the original source without mapping them to the Egyptian pilot. The original partition memberships are retained for included examples. When normalized text occurs across partitions, test takes priority, followed by development. The audit records every excluded lower-priority record and malformed annotation.

The Egyptian pilot contains 813 examples from 271 distinct template-value requests. Each group has Arabic, code-switched, and Arabizi variants. Whole template families stay together and development and test use held-out value pools. A normalized text check catches exact overlap across partitions. This protocol does not certify that all semantic paraphrases are separated.

The code-switching and Arabizi sources contain no task-specific supervision used by these experiments. The results therefore make no claims about performance on their utterances. See [results](results.md) for the recorded dataset counts.
