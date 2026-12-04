# LogiCoL on QUEST + Variants

The primary experiment compares three frozen retrievers: A (matched LogiCoL baseline, no additional mined negatives), B (semantic hard negatives), and C (logic-aware hard negatives). The main test uses 11,854 QUEST+Variants queries and 361,646 documents. The final comparison uses seed 42 and 2,000 optimizer updates per arm.

[Team project](https://drive.google.com/drive/folders/15DxRZB7RDcUft0Y8SWFs0U5zA_vzbo9w) · [Notebooks](https://drive.google.com/drive/folders/1xysbVnODIO49Xrk1lRWpTX97OYFcUD-p) · [Team code](https://drive.google.com/drive/folders/1bzWC81k3jbAzcGvnR6zPjeHH4Y-gR14g) · [Original LogiCoL implementation](https://github.com/yanzhen4/LogiCoL) · [Authors’ dataset folder](https://drive.google.com/drive/folders/1W_8PrA7CibJ4MuI41H4xnS5KAXfQ0Z9D?usp=drive_link)

## Start here

- To read the paper results, open the [frozen primary results](https://drive.google.com/drive/folders/1APoYAn6NjEDLDrf_QP-rq1bMWr8Fr8Of). No GPU or retraining is needed.
- To check the trained models and evaluator on a small validation sample, follow the GPU validation procedure below.
- To recompute the paper tables from saved ranks, follow the CPU analysis procedure below.

## Set up Colab

Open the team project in your own Google account. The historical notebooks use `/content/drive/MyDrive/Advanced_NLP_LogiCoL` after mounting Drive. Select a T4 GPU for training or model-based evaluation; select CPU for saved-result analysis. Read access to the data, prepared features, environment snapshot, code, manifests and checkpoints is required. For any operation that writes results, use an isolated writable project copy (or separate output destinations with all path-dependent settings updated consistently). A Drive shortcut is not an isolated copy. Do not overwrite the shared approved validation, test, training or freeze files. If using an alternate project root, update the hard-coded paths consistently before running.

The environment restore cell uses the Phase 2 snapshot. Recorded versions include Python 3.11.17, PyTorch 2.3.0+cu121, Transformers 4.40.1 and Lightning 2.4.0. Keep the project’s directory layout. The authors’ dataset download supplies the original data. The prepared validation subset, trained models and frozen settings are in the team project.

## Small validation check

Open [LogiCoL_Unified_Evaluation.ipynb](https://colab.research.google.com/drive/18kGmJ8DroUEqT5fQxrbESB0UbiuVu319) in an isolated writable project copy. Use the saved checkpoints and run the sections in one Colab session.

| Section | Action | Expected result |
| --- | --- | --- |
| 14.1 | Run Evaluation Preflight and mount Drive when prompted. | `PREFLIGHT INVENTORY PASSED` |
| 14.2 | Read the saved Arm A recovery report, then restore the GPU environment. | The report shows 67 documents, one reused chunk and two new chunks; environment `READY`. |
| 14.3–14.5 | Run temporary-workspace setup, read the export format and write `logic.py`, `run_eval.py` and `fixture_checks.py`. | Three scripts in the session workspace. |
| 14.6 | Run **Validation verification** once. | For each arm: `PASSED`, `query_count=7`, `documents=1000`, `metric_checks=192`, `test_queries_used=0`. |
| 14.7 | Verify output hashes, matched query evidence and corpus inventory. | `VALIDATION HANDOFF: PASSED`, `Official metric comparisons: 576`, `Test evaluation authorized: False`. |

Stop after 14.7. Leave `DOCUMENT_ARM = None`. In one recorded T4 session the three validation workers took 3.61 minutes combined, plus setup and handoff time. This is a small compatibility check, not the final test.

**Confirm access.** Open `handoff.json` in the printed handoff folder under `reports/phase3/final/unified_evaluation/<code hash>/`. Open `A/validate/verification.json`, `ranks.jsonl`, `metrics.json` and `official.json` (also available for B and C). Report the folder, whether the account could open the files, and whether §14.1–14.7 were actually rerun, rather than relying on saved notebook outputs.

## Final training

All arms use [LogiCoL_Phase3_Hard_Negatives.ipynb](https://colab.research.google.com/drive/1_TTJbwGz0dKCPllQ4RSyTemDwO270CN-), section 13. The shared settings are seed 42, 2,000 optimizer updates and a checkpoint every 250 steps. Use the step-2,000 model for evaluation.

| Arm | Hard negatives | How to run |
| --- | --- | --- |
| A | No additional mined negatives | 13.A.1 restores the environment. 13.A.2 trains or resumes. 13.A.3 verifies. |
| B | Semantic selection in `phase3_training/selections/semantic_train_rows_AUDITED.json` | Inspect 13.B.1. If complete, verify in 13.B.4. Otherwise restore in 13.B.2, train or resume in 13.B.3, then verify in 13.B.4. |
| C | Logic-aware selection in `phase3_training/selections/logic_aware_train_rows_AUDITED.json` | In a fresh session restore with 13.A.1. Under Training C, run the runtime and GPU checks, then the final cell containing `ARM = "C"`. Check completion and Drive verification. |

B and C each use five negatives for each of 1,554 targeted queries. Recorded T4 training-cell times were 114.04 minutes for B and 113.99 minutes for C. The cells inspect saved run state. Use an isolated copy with fresh run destinations for a from-scratch run.

| Resource | Location relative to project root |
| --- | --- |
| Frozen protocol and run matrix | `reports/phase3/final/final_experiment_config.json` and `reports/phase3/final/run_matrix.csv` |
| Training runner and input settings | `reports/phase3/final/train_final_resumable.py` and `reports/phase3/pilot/pilot_config.json` |
| Validation subset manifest | `reports/phase3/pilot/validation/pilot_validation_manifest.json` |
| Trained checkpoint | `reports/phase3/final/runs/<arm>/final_<arm>_seed42_steps2000_v1/final_model.ckpt` (replace both occurrences of `<arm>` with A, B or C) |

## Full QUEST+Variants evaluation

[LogiCoL_Unified_Evaluation2.ipynb](https://colab.research.google.com/drive/1sTC1k5DhYegn0ODA5Ff91RBwpQbFFwU-) records the actual full test execution. It includes member-specific paths under `MyDrive/LogiCoL_A_cache`; it is a run record, not a portable one-click evaluator. For a new run, adapt the output roots and any dependent cache/release paths in an isolated copy and check the preflight before continuing. Do not overwrite or regenerate the original release or handoff in the shared results directory.

| Section | Purpose |
| --- | --- |
| 15.1 | Inventory required inputs and caches. |
| 15.2 / 15.2B | Restore the environment and approved evaluator (including workspace setup and the script cells in 14.3/14.5). |
| 15.3 / 15.3B / 15.3C | Prepare or reuse document embeddings and set the test-stage paths. Reuse only caches matching the checkpoint, evaluator, corpus and encoding settings. Do not copy into the canonical shared output. |
| 15.4 | Verify the three full-corpus caches. |
| 15.5 | Check and record dataset-specific test authorization. Do not bypass the gate; a new run needs a valid release for its own handoff and cache manifest. |
| 15.6 | Run authorized test evaluation for A/B/C with the frozen checkpoints. Each arm evaluates 11,854 queries against 361,646 documents. |
| 15.7 | Verify saved test outputs, matching evidence and hashes; collect result tables. |

The recorded three-arm test took 69.49 minutes after document encoding. A fresh full-corpus encoding is substantially more expensive. Do not retrain or tune hyperparameters using test results.

Canonical saved evaluator output: [unified evaluation directory](https://drive.google.com/drive/folders/1cfXsrvA8TXC2t8J39CIxLnADv9zz_aFL). Approved evaluator code hash: `298e07b87fbc2337c2ce52e9bf9377c04d85a8e6666a6a527db20ca17e7f4752`. Each `<arm>/test/` contains `ranks.jsonl`, `metrics.json` and `verification.json`. `handoff.json`, `test_release.json`, `full_document_caches.json` and `test_results/p3_16_results_manifest.json` document provenance. Historical absolute paths may refer to the original execution location; use the recorded hashes to verify relocated files.

## Recompute paper tables from saved ranks (CPU)

Open [Analysis.ipynb](https://colab.research.google.com/drive/1rqcFoWH7_LPpXWttYg0i6G6cOlqsBLIg) with Drive mounted. Run A (inventory), both B code cells (functions and synthetic checks), and C (validation analysis). Run D.0 (test artifact preflight) before enabling `TEST_READY = True` in D (final test analysis). D reads about 2.51 GiB of rank files, verifies identities and hashes, and recomputes the metrics. Run E for diagnostic examples and F for the primary results freeze. Use a separate destination/version for a new freeze; do not overwrite v1. These steps use existing predictions, not model inference. If a fresh notebook lacks the later D.0/E/F cells, use the final saved team copy before proceeding.

Recorded CPU times: C 5.46 s; D.0 10.61 s; D 133.14 s; E 102.61 s; F 15.29 s. Actual runtimes depend on Drive throughput.

## Final frozen primary results

**[QUEST_Variants_20261204_v1](https://drive.google.com/drive/folders/1APoYAn6NjEDLDrf_QP-rq1bMWr8Fr8Of)** is the canonical source for the paper and presentation. Freeze manifest SHA-256: `402c44642ecbf8f0f44d80b394a0703df6df0c3dacbc9d0932483cd5c6e47d04`.

| Evidence | File relative to the frozen folder |
| --- | --- |
| RQ1: overall retrieval | `analysis/retrieval_results.csv` |
| RQ2: full-corpus Violation Rate on eligible negation queries | `analysis/logic_results.csv` |
| RQ3: seven query templates | `analysis/operator_results.csv` |
| AND annotation diagnostic | `analysis/and_diagnostic.csv` |
| Post-hoc diagnostic examples | `analysis/diagnostic_examples.json` |
| Analysis provenance and checksums | `analysis/analysis_manifest.json` |
| Frozen settings | `protocol/final_experiment_config.json`, `protocol/run_matrix.csv` |
| RQ mapping and integrity | `rq_evidence.json`, `freeze_manifest.json` |

The freeze contains 24 files. Large rank files, checkpoints and document caches remain in the referenced source locations. Do not edit the frozen snapshot; use a new version if a correction is necessary. The freeze is a versioned checksum record, not a Drive permission lock.

The primary results show that C improves over B on all five overall retrieval metrics and both eligible negation templates, but does not outperform A on those overall metrics or Violation Rate. The results are descriptive for a single seed. AND partial-match counts have incomplete annotation coverage, and diagnostic examples are post-hoc rather than representative or causal evidence.

## Original QUEST (secondary evaluation)

The secondary evaluation is complete. The same three frozen checkpoints were evaluated on 1,727 original QUEST test queries against 325,427 documents. Arm A achieved the highest Recall@1000 (72.28%), followed by C (64.03%) and B (57.32%). No NOT or AND_NOT queries had the single-condition annotation evidence needed to calculate Violation Rate, so VR is undefined for all three arms.

The [original QUEST results and manifest](https://drive.google.com/drive/folders/1HshaCCm2SZEpUdGHMga7w-JGUadf8sDM) are separate from the primary QUEST+Variants freeze. The [secondary evaluation notebook](https://colab.research.google.com/drive/1Gl49KFt3Txf2fQDgf9m1Qsvjvq1zoWIZ) records the validation and embedding-reuse checks. The reference evaluator agreed on all 192 validation metric comparisons per arm. The original QUEST documents were matched to identical content in the primary corpus, so interpret this evaluation in light of the overlap.
