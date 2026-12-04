# Frozen primary results — QUEST+Variants

Version: QUEST_Variants_20261204_v1

11,854 test queries per arm; 361,646 documents; seed 42; 2,000 optimizer updates. Original QUEST is a separate conditional secondary evaluation.

## RQ evidence

- **RQ1:** `analysis/retrieval_results.csv` — C below A and above B for all five overall retrieval metrics.

- **RQ2:** `analysis/logic_results.csv` — C reduces full-corpus VR relative to B but remains worse than A.

- **RQ3:** `analysis/operator_results.csv` — C exceeds B for all 20 comparisons on four targeted templates; non-targeted results are mixed.

- **AND diagnostic:** `analysis/and_diagnostic.csv` — Unequal insufficient-evidence coverage prevents interpreting confirmed partial matches as a comprehensive violation rate.

- **Case analysis:** `analysis/diagnostic_examples.json` — 24 post-hoc strata, 20 distinct query IDs; descriptive illustrations, not a representative sample or causal evidence.

## Overall retrieval (%)

| Metric | A | B | C | C−A (pp) | C−B (pp) |
|---|---:|---:|---:|---:|---:|
| precision@1 | 15.91 | 9.08 | 10.35 | -5.56 | +1.27 |
| recall@5 | 4.64 | 2.36 | 2.83 | -1.80 | +0.47 |
| recall@20 | 10.31 | 5.45 | 6.49 | -3.82 | +1.04 |
| recall@100 | 21.50 | 12.11 | 14.68 | -6.82 | +2.57 |
| recall@1000 | 49.87 | 32.02 | 38.16 | -11.71 | +6.14 |

## Logical consistency — VR (%)

| Template | Eligible n | A | B | C |
|---|---:|---:|---:|---:|
| NOT | 3838 | 16.88 | 30.17 | 24.54 |
| AND_NOT | 326 | 10.43 | 28.22 | 18.40 |
| NEGATION_POOLED | 4164 | 16.38 | 30.02 | 24.06 |

## Scope and limitations

Single seed; descriptive comparisons, no statistical-significance or causal claim. A is the matched final LogiCoL baseline, not the original published score or earlier reproduction run. VR uses eligible queries with evidence ranks from full-corpus evaluation, not exhaustive relevance judgments. Do not tune on test. Preserve primary results even if secondary QUEST results differ.

Large rank files and checkpoints remain in their original directories; expected fingerprints and paths are in freeze_manifest.json. Rank SHA-256 values were independently checked by the earlier D audit and Drive metadata; this freeze checks local rank sizes and provenance but does not rehash large files or re-run inference. Checkpoints are referenced by prior verified fingerprints and existence, not rehashed here.

Use the CSVs as the canonical numerical source. This snapshot is versioned by convention, not a Drive write lock. For changes create a separate version; do not overwrite this package.
