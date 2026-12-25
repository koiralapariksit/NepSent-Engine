# Dataset provenance and collection protocol

## Public demo

The [demo](https://koiralapariksit.github.io/NepSent-Engine/) uses [Sagar32's Nepali Devanagari sentiment dataset](https://huggingface.co/datasets/Sagar32/NepaliDevanagariSentimentAnalysis/tree/077a05bae91e99012b8d96b8da02dda83bab4a91). The card lists MIT and classes negative, neutral and positive. The annotation process and source independence have not been verified. The [benchmark](benchmark.py) checks the downloaded CSV digest, extracts Devanagari runs, groups equal inputs and drops groups with conflicting labels. The recorded 92,562 rows yielded 73,660 training examples and 18,415 test examples with seed 42. The 487-row difference includes all reductions combined.

## Other artifacts

- `examples/smoke.jsonl` contains nine authored functional examples, excluded from the benchmark.
- The historical `data/04_annotated_dataset.jsonl` has 109 rows, 31 unique sentence strings, nine sentence groups shared across the historical partitions and 14 with conflicting labels. These are exact string counts. Legacy tools include simulators. Treat old outputs as unverified and keep them out of current model comparisons.
- The legacy annotation guide uses 1 for positive and 2 for neutral. The active schema reverses those values. Only convert known legacy sources.

## Proposed multi-domain study

The remaining sections describe the intended collection and annotation procedure. They do not certify that the public demo or historical files satisfy those requirements.

## 1. Dataset Description

- **Dataset Name:** NepSent Multi-Domain Nepali Sentiment Dataset
- **Language:** Nepali (`ne` / `nep_Deva`)
- **Primary Script:** Devanagari Unicode (U+0900–U+097F) with code-mixed English/Roman terms
- **Domains Represented:**
  1. `news_politics`: Formal Nepali news journalism (Ratopati, Setopati, OnlineKhabar)
  2. `ecommerce_reviews`: Consumer product and merchant reviews (Daraz Nepal)
  3. `social_media`: Public conversational sentiment (Twitter/X Nepali discourse)
- **Annotation Schema:** Ordinal 3-class (`schema_version: 2.0-ordinal`)
  - `0`: Negative
  - `1`: Neutral
  - `2`: Positive

---

## 2. Data Curation & Preprocessing

### 2.1 Unicode Normalization
All collected texts undergo canonical Unicode Form C (NFC) normalization.
- **Conjunct Preservation:** Essential Devanagari zero-width joiners (ZWJ `\u200D` and ZWNJ `\u200C`) required for ligatures and eyelash-ra are strictly preserved.
- **Invisible Whitespace Stripping:** Non-semantic invisible characters (BOM `\uFEFF`, zero-width space `\u200B`, left-to-right/right-to-left marks `\u200E`/`\u200F`, soft hyphens `\u00AD`) are systematically purged.

### 2.2 Boundary Segmentation & Filtering
- **Sentence Segmentation:** Tokenized along Nepali punctuation delimiters (Purna Viram `।`, Deergha Viram `॥`, question marks `?`, exclamation marks `!`) without dropping trailing sentences.
- **Length Constraints:** Inclusive character boundaries: $15 \le \text{length} \le 350$. Sentences below 15 characters lack sufficient contextual sentiment; sentences exceeding 350 characters represent multi-clause paragraphs requiring document-level decomposition.
- **Devanagari Ratio:** Sentences must satisfy $\text{Devanagari characters} / \text{non-whitespace characters} \ge 0.70$. Sentences with lower ratios are excluded to prevent English/Hindi noise while permitting natural code-mixed loanwords (e.g., "delivery", "mobile").

### 2.3 De-Duplication & Leakage Prevention
- **Exact Deduplication:** Canonical text strings are hashed via deterministic SHA-256. Exact duplicates across different URLs or collection epochs are merged into a single canonical entry with aggregated provenance counts.
- **Near-Duplicate Detection:** Character 3-gram Jaccard similarity is computed across candidate sentences. Texts exhibiting Jaccard overlap $\ge 0.85$ are flagged and removed to prevent templated review spam.
- **Hindi Contamination Flagger:** Text tokens are cross-referenced against high-frequency Hindi-exclusive function words (`है`, `हैं`, `था`, `थी`, `क्योंकि`, `लेकिन`, `नहीं`, `किया`). Matches are flagged and dropped.

---

## 3. Human Annotation Process

- **Annotator Qualifications:** Native Nepali speakers fluent in Devanagari script and contemporary Nepali socio-political discourse.
- **Double-Blind Protocol:** Sentences are decoupled from metadata, stripped of source identifiers, randomized, and distributed to annotators independently.
- **Guidelines:** Annotators strictly adhere to [`docs/ANNOTATION_GUIDELINES.md`](docs/ANNOTATION_GUIDELINES.md).
- **Agreement Metrics:** Quality is audited using unweighted Cohen's $\kappa$ and linear weighted Cohen's $\kappa_w$ to ensure ordinal consistency ($0 \leftrightarrow 2$ mismatches are penalized with weight 2).
- **Adjudication:** Discordant annotator pairs are reviewed by a third senior linguist to reach final consensus.

---

## 4. Partitioning and overlap checks

The CLI targets 80/10/10 by default. The Python splitter defaults to 70/15/15. Small strata can change realized proportions. Report actual supports, review missing classes and treat 80 examples per class as a warning threshold. Grouping protects against identical normalized text. Check paraphrases, shared authors, sources and time periods separately.

## 5. Licensing & Ethical Considerations

The code is MIT licensed. Review permission for each source independently. Remove personal information before sharing. The ingestion module does not provide automated privacy clearance.
