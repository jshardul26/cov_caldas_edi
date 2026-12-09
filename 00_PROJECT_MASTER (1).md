# PROJECT MASTER TRACKER — Multimodal Healthcare Deep Learning Project

**Purpose of this file:** this is the single source of truth for the project. Re-upload it (and the other numbered files) at the start of any new chat/session — with any AI or teammate — to resume exactly where work left off. Update the checkboxes and the "Decisions Log" every time a phase finishes, and nothing else needs to be re-explained.

**Team:** 4 students, 3rd year AI/ML · **Original deadline:** ~60% by Monday, Sept 28, 2026 (superseded — confirm current deadline with the team) · **Last updated:** Sun Dec 6, 2026 · **Current scope: Stage 1 (COVID detection, Cov-Caldas) only — Stage 2 (severity) is on hold by team decision** · **Hardware:** 1× RTX 4050 laptop GPU

---

## 0. STATUS AT A GLANCE

| # | Phase | Owner (see §5) | Status | File |
|---|-------|-----------------|--------|------|
| 0 | Dataset & literature research, project freeze | All / Member 4 | 🟢 FINAL for Stage 2 (RICORD) — Stage 1 dataset changed, see §4 pivot entries | `01_RESEARCH_dataset_literature.md` |
| 1 | Dataset acquisition + verification script | Member 1 | 🟢 DONE for Stage 2 (RICORD-1c) · 🟢 DONE for Stage 1 (Cov-Caldas MIDS, ~12 GB, 4,468 images verified; PNG count on disk re-confirmed 2026-12-06) | `data/raw/`, `src/data_verification/` |
| 2 | Data audit + leakage-safe preprocessing + frozen split | Member 1 | 🟢 DONE for Stage 2 (RICORD-1c) · 🟢 DONE for Stage 1 (Cov-Caldas frozen patient-level split; frontal-only table, age-matched and AP/PA evaluation sets built) | `src/data_processing/`, `data/processed/` |
| 3 | EDA | Member 1 | 🟢 DONE for Cov-Caldas, plus a scanner/acquisition audit that found a severe confound (see §4, 2026-12-05/06) | `src/eda/`, `reports/eda/` |
| 4 | ML baselines (LogReg, RF, XGBoost on metadata) | Member 3 | 🟢 DONE for Stage 1 — test AUC 0.881 / 0.939 / 0.919 (valid; age explains most of it) | `src/models/baselines/` |
| 5 | Image-only CNN (transfer learning) | Member 2 | 🟡 Trained twice (ResNet-18): legacy test AUC 1.0000 everywhere; lung-masked test AUC 0.9969 (age-matched 0.9897). Both still shortcut-dominated, NOT valid evidence of COVID detection — see §4, 2026-12-06 | `src/models/cnn/` |
| 6 | Metadata-only MLP | Member 3 | 🟢 DONE for Stage 1 — val AUC ≈ 0.89 (valid baseline); code is `src/models/train_stage1_dl.py --model mlp` | `src/models/mlp/` |
| 7 | Multimodal fusion — Stage 1 (detection) + Stage 2 (severity) | Member 4 | 🟡 Stage 1 code exists (`train_stage1_dl.py --model fusion`), not yet run · ⏸ Stage 2 on hold | `src/models/fusion/` |
| 8 | Evaluation + ablation + explainability (both stages) | Members 3 & 4 | 🟡 Evaluation sets + shortcut/leakage audit done; plots, Grad-CAM, SHAP, ablation table not yet run | `src/evaluation/`, `reports/` |
| 9 | Streamlit app + paper draft | Member 4 + all | 🟡 App and paper-draft skeleton exist on branch (untested / placeholders); paper must be reframed as a shortcut audit (see §4) | `app/` |

**Legend:** ⬜ not started · 🟡 in progress / blocked on a decision · 🟢 done

**Original Monday target (Sept 28):** Phases 0–5 done. Superseded — current work is Stage 1 only; see §3 for what remains. **Where the code lives:** Anushka's branch `stage1-codex-implementation` (Codex-generated Stage 1 pipeline, commit `af5cd60`, code only, nothing trained) plus fixes `052d62c`; newer files from the 2026-12-05/06 work are local and not yet pushed (listed in §4).

---

## 1. TOTAL SCOPE OF THE PROJECT (unchanged from original brief, now COVID-specific)

1. ~~Freeze a scientifically defensible disease + dataset pair~~ → **Frozen: COVID-19, two-stage task (see §4).**
2. Verify datasets first-hand (sample counts, metadata completeness, license, linkage) — no fabricated stats.
3. Literature review with a genuine, non-overclaimed research gap.
4. Leakage-safe, **patient-level** preprocessing pipeline for images + metadata, across **two source datasets**.
5. EDA with class balance / missingness / patient distribution reporting, **including cross-dataset domain-shift checks**.
6. ML baselines: Logistic Regression, Random Forest, XGBoost on metadata.
7. DL: CNN/transfer-learning image branch; MLP metadata branch.
8. Multimodal fusion architecture — **two heads**: Stage 1 (COVID positive vs. negative) and Stage 2 (severity, positives only).
9. Ablation study: image-only vs. metadata-only vs. fused, **for each stage**.
10. Full evaluation suite: ROC-AUC, PR-AUC, F1, recall, specificity, precision, confusion matrix, calibration — **per stage**.
11. Explainability: Grad-CAM (image branch), SHAP (metadata branch).
12. External/cross-dataset validation where feasible.
13. Reproducibility: seeds, saved checkpoints, config files, requirements.txt, no hardcoded local paths.
14. Streamlit demo app (upload image + metadata → prediction + probability + Grad-CAM + SHAP), with a visible "not a clinical diagnostic tool" disclaimer.
15. Research paper draft mapped to the 20-section structure (abstract → references).
16. Four clearly divided team roles with shared/overlapping checkpoints so the team doesn't fracture into 4 disconnected projects.

## 2. DONE SO FAR

- [x] Audited the originally proposed dataset (`ieee8023/covid-chestxray-dataset`) and confirmed it is too small/sparse for a defensible primary dataset (see file 01).
- [x] Searched and verified dataset candidates against feasibility criteria — no fabricated numbers, every stat has a source (see file 01).
- [x] Confirmed **RICORD does not have a matched chest X-ray negative release** (RICORD-1b is CT-only negatives) — verified directly from TCIA pages.
- [x] **Final dataset decision locked (see §4):** MIDRC-RICORD-1c (COVID-positive + severity) + NIH ChestX-ray14 "No Finding" subset (negative), two-stage architecture.
- [x] Verified join keys for both datasets (see file 01 §I).
- [x] Stage 1 on Cov-Caldas: data verified, frozen split built, frontal-only table, age-matched and AP/PA evaluation sets, metadata baselines, metadata MLP and image CNN all run end to end on the RTX 4050 (2026-12-05).
- [x] Found and diagnosed that the CNN's AUC of 1.0000 is shortcut learning (scanner / acquisition footprint), and measured how much each preprocessing step removes it (see §4).
- [x] Built a standardized image pipeline and a lung-masked pipeline (+ leakage-check scripts) to reduce the shortcut; first measurements recorded in §4.

## 3. REMAINING WORK

*(Stage 1 only. Stage 2 / RICORD-1c is on hold by team decision; the old RICORD download task is therefore not active.)*

- [ ] **Team decision on the scanner confound** (see §4, 2026-12-05/06): the released Cov-Caldas MIDS images are almost perfectly split by scanner (AGFA ≈ all negatives, GE ≈ all positives). The paper's authors used GE-only images. Check whether the other Figshare versions (DICOM `XNAT 1–3`, `NPY Processed`, `Tables`) contain the GE negatives the MIDS release lacks; ~35 GiB free on D:, nothing further downloaded yet.
- [x] Train the image CNN on lung-masked images — done 2026-12-06: test AUC still ≈ 0.99 (see §4), so the lung mask alone does not remove the shortcut. Next candidates: a blur/downscale robustness test of the saved masked checkpoint (does AUC collapse when fine texture is removed?) and the GE-only data question above. Legacy-run outputs remain in `models_legacy_backup/` and `reports_legacy_backup/`.
- [ ] Run Stage 1 fusion (`train_stage1_dl.py --model fusion`), `plot_model_evaluation.py`, `gradcam_cnn.py`; build the image-only vs metadata-only vs fusion ablation table (report every image result next to the shortcut caveat).
- [ ] Optional diagnostics: occlusion test on the CNN; handle ~93 negatives that only segment when inverted (possible polarity cue); 12 fully blank images (3 neg, 9 pos).
- [ ] Commit and push the new files to the shared branch (list in §4); do **not** commit `data/processed/lung_masks_v2/`, `models_legacy_backup/`, `reports_legacy_backup/` or machine-specific CSV paths. Tell Anushka what changed.
- [ ] Reframe the paper draft (`reports/paper/STAGE1_PAPER_DRAFT.md`) as a shortcut/confound audit of Cov-Caldas unless the GE-only route works; fill baseline numbers; write Limitations (scanner, age, view, time-period confounds).
- [ ] Update this file after each of the items above.

## 4. DECISIONS LOG

- **2026-09-26** — Original direction (COVID-19 severity via `ieee8023/covid-chestxray-dataset`) audited and found too small/sparse → pivot proposed (melanoma/ISIC 2020), awaiting confirmation.
- **2026-09-27** — **Melanoma pivot rejected. Confirmed staying with COVID-19.**
- **2026-09-27** — Verified RICORD-1c contents directly from TCIA collection page: 361 patients, 998 CXRs, 12.27 GB, CC BY-NC 4.0, immediate access. Clinical XLSX fields: MRN, Age, Study Date, Exam Description, Sex, Study UID, Image Count, Modality, Testing Result, Specimen Source. Annotation labels: Typical/Indeterminate/Atypical/Negative appearance + Mild/Moderate/Severe airspace disease grading.
- **2026-09-27** — Confirmed RICORD-1c is COVID-positive only; RICORD-1b (the negative counterpart) is CT-only, not usable for a CXR negative class.
- **2026-09-27** — **Decided: two-stage hierarchical architecture.** Stage 1 = COVID detection (positive vs. negative). Stage 2 = severity grading (positives only, RICORD-1c labels).
- **2026-09-27** — **Decided: negative class source = NIH ChestX-ray14, "No Finding" label, ~1,000-image random sample** (matched roughly to RICORD-1c's 998 positives). Chosen over POLCOVID (unverified registration turnaround) and BIMCV (heavy engineering/format risk).
- **2026-09-27** — Confirmed join keys: RICORD-1c uses MRN (patient) + Study UID (study), embedded in both the clinical XLSX and DICOM headers. ChestX-ray14 uses `Patient ID` + `Image Index` (filename) in `Data_Entry_2017_v2020.csv`.
- **2026-09-27** — **Flagged limitation to carry into the paper:** Stage 1 combines two datasets from different countries/hospitals/scanners — genuine domain-shift risk that must be reported, not hidden. Planned check: train a metadata-only (age/sex/view) classifier on Stage 1 labels — if it separates classes suspiciously well, that's the domain-shift signal, and it goes in Limitations.
- **2026-09-27** — Considered switching to BIMCV-COVID19+ / BIMCV-COVID19- (same-source, same hospitals — would have eliminated the domain-shift issue above). **Rejected: team's laptop has under 50 GB free disk space**, and BIMCV's real download size (even its smaller "original release," excluding the ~400–600 GB "Extension") was never confirmed to fit that budget. Not worth the risk given real hardware constraints.
- **2026-09-27** — **FINAL, LOCKED — dataset question closed, no further branching:** RICORD-1c (12.27 GB) + ChestX-ray14 "No Finding" ~1,000-image sample (a few hundred MB). Combined footprint under 15 GB — comfortably fits under 50 GB free with room left for checkpoints/augmented data. The domain-shift limitation stands and is handled via disclosure + the metadata-only sanity check, not via dataset choice. Do not revisit this without a genuinely new constraint (e.g. the mitigation check failing badly in Phase 8).
- **2026-09-27** — **Important conceptual clarification for the write-up:** RICORD-1c and ChestX-ray14 contain entirely different, unrelated people (different hospitals/countries/years) — patient-ID matching only works *within* each dataset (confirms an image belongs to its own dataset's correct metadata row), never *across* the two. Every image is correctly paired with its own true metadata; the actual risk is that the Positive/Negative label is perfectly confounded with which dataset an image came from, so the model could partly learn "which scanner/hospital" instead of purely "COVID or not." This is not a bug — it's the same domain-shift risk already logged above, restated precisely so it's described correctly in the Methodology/Limitations sections. Mitigation unchanged: the metadata-only (age/sex/view) sanity-check classifier.
- **2026-09-27** — Considered an alternative same-source Indian dataset (Mendeley DOI `10.17632/4n66brtp4j.1`, 3 UP/Rajasthan hospitals, K.G.M.U. Lucknow has COVID+/abnormal/healthy from the same hospital). **Not adopted**: only 799 images total (smaller than current pick), and no confirmed per-patient metadata CSV was found — would likely break the metadata branch entirely. Noted as a possible Phase 8 robustness/generalization check (train on RICORD+ChestX-ray14, spot-test on this Indian same-source set), not as a replacement.
- **2026-09-27** — **Phase 1 data acquisition complete.** RICORD-1c: manifest `MIDRC-RICORD-1c-manifest-Jan-2021` downloaded via NBIA Data Retriever, 1,257 DICOM files verified on disk, `annotations.json` (from `midrc-ricord-1c-da-other-json.zip`) and `clinical.xlsx` (renamed from `MIDRC-RICORD-1c-Clinical-Data-Jan-13-2021-.xlsx`) both in place. ChestX-ray14: `Data_Entry_2017_v2020.csv` filtered to `No Finding` (60,361 matching rows), reproducibly sampled to exactly 1,000 rows with fixed seed=42, saved as `metadata.csv`; exactly 1,000 corresponding PNGs downloaded via `Image Index`. **Next action: run `phase1/verify_join.py` against this real data before Phase 2 starts.**
- **2026-09-27** — **Join keys confirmed with real data, verified value-level (not just column names):** DICOM `StudyInstanceUID` matches `Anon Study UID` in the clinical XLSX **exactly** — this is the primary join key. DICOM `PatientID` (e.g. `MIDRC-RICORD-1C-419639-000002`) requires stripping the literal prefix `MIDRC-RICORD-1C-` to match `Anon MRN` (e.g. `419639-000002`) — confirmed transform, now built into `verify_join.py`.
- **2026-09-27** — **Correction: `annotations.json`'s top-level `studies` list is NOT the severity/appearance labels** — it's just a `StudyInstanceUID` + sequence-number index. The real Typical/Indeterminate/Atypical and Mild/Moderate/Severe labels are expected in a sibling `annotations` list inside the same `datasets[0]` object, decoded via `labelGroups`. `verify_join.py` updated to locate and decode this — **pending confirmation from an actual run** before Stage 2 label extraction can be built.
- **2026-09-27** — **CONFIRMED on real data, PHASE 1 CLOSED.** The `annotations` list (5,440 entries) holds the real labels; `labelGroups` decodes to all 8 expected categories (Typical/Indeterminate/Atypical Appearance, Negative for Pneumonia, Mild/Moderate/Severe Opacities, Invalid Study). Each study links to its labels via `StudyInstanceUID` — the same field already confirmed to exact-match `Anon Study UID` in the clinical XLSX. Full join chain now verified end-to-end: DICOM ←→ clinical metadata ←→ severity/appearance labels. **Phase 1 is done. Next: Phase 2 — build the per-image label table and the frozen patient-level split.**
- **2026-09-27** — **Restructured folders from `phaseN/` to a conventional ML repo layout**: `data/raw/`, `data/processed/`, `src/data_verification/`, `src/data_processing/`, `src/eda/`, `src/models/{baselines,cnn,mlp,fusion}/`, `src/evaluation/`, `models/checkpoints/`, `reports/{eda,figures}/`, `app/`. All existing scripts (`verify_join.py`, `build_labels_and_split.py`) updated with new relative paths. See `restructure.ps1` for the exact commands used to migrate already-downloaded data. File-location column above updated to match.
- **2026-09-27** — **PHASE 2 COMPLETE.** `build_labels_and_split.py` run successfully on real data. Final counts: 2,257 total images (1,257 RICORD + 1,000 ChestX-ray14), 1,301 unique patients (361 + 940). **Frozen split**: train 1,589 images / 910 patients (901 positive, 688 negative), val 331 images / 195 patients (180 positive, 151 negative), test 337 images / 196 patients (176 positive, 161 negative). Zero patient overlap across splits, confirmed by assertion in the script. Class balance holds at ~57% positive across all three splits. **This split is FROZEN per project rules — do not regenerate without full team review.**
- **2026-09-27** — **Minor open item, not blocking:** the script reported 1,001 RICORD studies with a decoded label, vs. 998 studies on the official TCIA page — a 3-study discrepancy (possible duplicate `StudyInstanceUID` entries in `annotations.json`, or labels attached to studies outside the official 998, e.g. ones later marked invalid/removed). Does not affect the frozen split or image counts, which all check out exactly. Worth one sentence in the paper's data-description section; not worth blocking Phase 3 over.
- **2026-09-27** — Confirmed for the team: "Negative for Pneumonia" in RICORD's labels does **not** mean COVID-negative — every RICORD patient is COVID-positive (that's the Stage 1 label). It's one of RICORD's 4 official appearance categories, describing whether *that specific chest X-ray* shows pneumonia-pattern findings, since COVID-19 itself causes viral pneumonia. A COVID+ patient can have a clean-looking X-ray (early/mild case) — hence 246 of 1,257 images correctly got no severity grade (severity only applies when pneumonia findings are present).
- **2026-09-27** — **PHASE 3 (EDA) COMPLETE — domain-shift risk now measured, not just theoretical.** Age: RICORD (positive) mean 57.6 (std 15.9) vs. ChestX-ray14 (negative) mean 44.4 (std 17.5) — a 13-year gap between classes. Sex: RICORD 65% male vs. ChestX-ray14 56% male. **This confirms the confound flagged since the dataset decision was made** — must be reported plainly in Limitations, and the metadata-only sanity-check classifier (already planned) becomes even more important given this concrete gap.
- **2026-09-27** — **Two open items from EDA, to resolve before Phase 4/5:** (1) implausible age outliers found — RICORD min age 0 (inclusion criteria required ≥18, so this is almost certainly a de-identification artifact, not a real patient), ChestX-ray14 min age 2 — needs a manual check on how many rows are affected and whether to treat as missing. (2) Severe per-patient image-count imbalance in RICORD — 25 patients have far more images than the 1.73 average (max 34 for one patient) — plausible (sicker patients get more serial X-rays) but a real modeling consideration: decided to use per-patient inverse-frequency sample weighting at training time (Phase 7) rather than drop any images, or document as a limitation if time is short.
- **2026-09-28 — MAJOR PIVOT, evidence-driven, superseding the RICORD+ChestX-ray14 Stage 1 decision.** A quick Stage 1 sanity run (CNN vs. metadata-only baseline) reportedly returned CNN test AUC ≈0.9999 alongside a metadata-only (age/sex) AUC of only ≈0.69, with near-zero training loss within 1–2 epochs — a textbook shortcut-learning signature (see DeGrave et al. 2021, *Nature Machine Intelligence*; Maguolo & Nanni 2021, *Information Fusion*), confirming the domain-shift risk logged since the original dataset decision was not just theoretical but severe enough to invalidate the two-source Stage 1 pairing.
- **2026-09-28** — **New Stage 1 dataset adopted: Cov-Caldas** (Alzate-Grisales et al., 2022, *Scientific Data*, DOI `10.1038/s41597-022-01576-z`). Verified independently (not just taken on the strength of the source that surfaced it): collected in direct collaboration with a single hospital — S.E.S. Hospital Universitario de Caldas, Manizales, Colombia — for **both** COVID-positive and negative images (genuinely same-source, unlike the prior pairing). 7,307 images total: 3,077 positive, 4,230 negative. Format: MIDS (Medical Imaging Data Structure, a BIDS-derived standard for medical imaging — expected to include a `participants.tsv`/`participants.json` sidecar with patient ID, age, sex, but this needs confirming against the actual extracted files, not assumed). License: CC BY-NC-ND 4.0 (non-commercial, no-derivatives — fine for an academic project). Downloaded via Figshare (Positive MIDS + Negative MIDS archives) but **not yet extracted** as of this entry.
- **2026-09-28** — **Stage 2 (severity) is unaffected by this pivot** — it only ever used RICORD-1c alone (no cross-source pairing, so no domain-shift risk there to begin with). Cov-Caldas's abstract does not mention severity/disease-extent labels, so Stage 2 continues to rely on RICORD-1c exclusively. **Open question to resolve immediately: is RICORD-1c's raw data (`data/raw/ricord/`) still on disk, or was it deleted along with the old Stage 1 pairing?** If deleted, it needs re-downloading before Phase 7 (Stage 2) — a small, bounded task (12.27 GB, already verified once), not a major setback.
- **2026-09-28** — **Status reset for Stage 1 only:** Phases 1–5 as previously completed (data acquisition, join verification, split, EDA) applied to RICORD+ChestX-ray14 and are now superseded for the detection task. Cov-Caldas needs its own Phase 1 (extraction + verification: locate patient ID field, confirm same-source claim structurally, confirm metadata schema) before Phase 2 (frozen split) can be rebuilt for Stage 1.
- **2026-09-28** — **Cov-Caldas extracted and verified structurally.** Confirmed MIDS/BIDS layout: `sub-<ID>/ses-<ID>/...`, with `participants.tsv` (tab-separated; columns: `participant`, `modality_dicom`, `body_parts`, `age`, `gender`) at each class's MIDS root — this is the patient ID + demographics source, playing the same role RICORD's `clinical.xlsx` did. **Real image counts on disk: 1,507 positive + 2,961 negative = 4,468 total** — noticeably below the paper's reported 3,077/4,230 (7,307 total).
- **2026-09-28** — **Investigated and resolved the image-count gap: NOT a corrupted/incomplete download.** Zip file sizes (Positive 6,627.78 MB, Negative 5,312.23 MB ≈ 12 GB combined) are consistent with 4,468 images at typical CXR file size (~10-13 GB expected) — NOT consistent with the full 7,307 claimed in the paper (~18-20 GB expected). Conclusion: the public MIDS release is a smaller, already-filtered subset of what the hospital originally collected (paper's own stated "selection and anonymization process" before public release), same pattern as RICORD's 2-study removal. **4,468 is the real, final, working dataset size — no re-download needed.** Also explains why session-folder counts (3,844 positive + 6,159 negative) vastly exceed image counts: most sessions were recorded but not released with images.
- **2026-09-28** — Some `participants.tsv` rows have `age`/`gender` = `"None"` (metadata withheld for those subjects, not an error) — filtered out before building the usable table, same treatment as RICORD's implausible age-0 rows. `src/data_verification/verify_cov_caldas.py` written to do this filtering, link participants to their actual PNGs (skipping participants with usable metadata but zero released images), and output a verified per-image table. **Not yet run — next action.**
- **2026-09-28** — **PHASE 1 COMPLETE for Cov-Caldas (Stage 1).** Caught and fixed a real bug: pandas auto-converts the literal text `"None"` to `NaN` on read, so an initial `!= "None"` string check silently filtered nothing. Fixed with `pd.isna()` and added an assertion proving zero missing age/sex reach the final table (not assumed). **Final verified numbers: 4,468 total usable images, 1,438 total usable patients — 1,507 images / 309 patients positive, 2,961 images / 1,129 patients negative** (a 22:78 class split — notably more imbalanced than the old RICORD+ChestX-ray14 pairing's ~57:43, worth accounting for in Phase 2's split and any class-weighting decisions). Saved to `src/data_processing/cov_caldas_verified_table.csv`. **Next: Phase 2 — frozen patient-level split for Cov-Caldas.**
- **2026-09-28** — **Class imbalance (22:78) plan decided:** class-weighted loss (`pos_weight`/`class_weight`, ~3.5x for positive) as the primary fix — free, standard, do this. Weighted per-patient sampling (combined with RICORD's existing per-patient weighting plan) as a secondary complement if time allows in Phase 7. Heavier augmentation on positive class only if results come back biased after the above. **Explicitly rejected: adding RICORD's positive images into Cov-Caldas's positive class** — would reintroduce the exact cross-source shortcut-learning risk the Cov-Caldas pivot was meant to eliminate. Cov-Caldas Stage 1 stays fully self-contained.
- **2026-09-28** — **PHASE 2 COMPLETE for Cov-Caldas.** `build_cov_caldas_split.py` fixed to stratify by class at the patient level (an earlier version only shuffled patients randomly, risking a val/test split with too few positive patients by chance) before running. **Frozen split, verified**: train 3,092 images / 1,006 patients (1,009 positive, 2,083 negative), val 691 images / 215 patients (272 positive, 419 negative), test 685 images / 217 patients (226 positive, 459 negative). Patient-level stratification confirmed correct: positive-patient proportions match the original 309/1,438 ≈ 21.5% ratio exactly across all three splits; image-level ratios vary slightly (32-39% positive) because positive patients average more images each (4.88 vs. 2.62) — expected, not a stratification error. Zero patient overlap confirmed by assertion. **This split is FROZEN.** Saved to `data/processed/cov_caldas_master_table.csv` + `cov_caldas_split_{train,val,test}.csv`. **Next: Phase 3 — EDA for Cov-Caldas**, including the same-source sanity check (age/sex should NOT differ sharply between positive/negative here, unlike the old pairing — the concrete proof the pivot worked).

- **2026-11-04** — Anushka pushed branch `stage1-codex-implementation` (commit `af5cd60`, "Implement Stage 1 multimodal modeling pipeline"), generated with Codex under a code-only brief: Stage 1 pipeline (baselines, ResNet-18, metadata MLP, fusion, evaluation plots, Grad-CAM, Streamlit app, tests), `AUDIT_REPORT.md`, `EXECUTION_GUIDE.md`, paper-draft skeleton. Stage 2 deliberately untouched. Nothing was trained or executed by Codex.
- **2026-12-05** — **Code audit of that branch found 2 crash bugs + 2 minor bugs; fixed and pushed (commit `052d62c`).** (1) `train_cnn.py`: `history.append(...)` ran before `train_loss/val_auc` existed → crash on epoch 1. (2) `train_stage1_dl.py`: final evaluation of the *train* split reused the shuffled, augmented sampler loader, so labels no longer matched `patient_id` → "Conflicting labels" crash after training. (3) `baseline_metadata.py`: `model_dir` undefined when `save=False`. (4) `app.py`: `st.cache_resource` skipped `set_normalization_stats` on later loads. Environment on the RTX 4050 laptop: Python 3.9.13, torch 2.5.1+cu121, CUDA available; `tests/test_stage1_smoke.py` 3 passed.
- **2026-12-05** — Rebuilt tables on the local machine; frozen split confirmed identical (train 3,092 / val 691 / test 685 images; zero patient overlap). Frontal-only table 3,764 of 4,468 images (3 images with no view token dropped; 7 patients had only non-frontal images). AP share by class: 70.5% of negatives vs 87.1% of positives. Age-matched evaluation sets: val 18+18 patients (102 pos / 58 neg images), test 22+22 patients (107 pos / 49 neg images), residual age gap ≤ 0.8 y; AP-only and PA-only sets built.
- **2026-12-05** — **Results (valid): metadata-only baselines, test patient-level AUC** LogReg 0.881, RandomForest 0.939, XGBoost 0.919 (RF importance: age 0.97, sex 0.03). Metadata MLP: validation AUC best ≈ 0.887 (epoch 6, early stopped). These are the shortcut-learning *ceiling* for Stage 1: age and sex alone reach ≈ 0.94. The planned same-source sanity check (§4, 2026-09-27/28) therefore shows an age/sex gap even within Cov-Caldas: the pivot did not remove the age confound.
- **2026-12-05** — **Image CNN (ResNet-18, legacy preprocessing) result: NOT valid evidence.** Val patient AUC 0.9996 after epoch 1; early stopped at epoch 5; test patient AUC **1.0000** on the full test set (217 patients), on the age-matched test (44 patients), on AP-only (177) and on PA-only (84). Same as the earlier pre-Codex run (test AUC 0.99999), which `AUDIT_FINDINGS.md` had already flagged as not publishable. The script's own "[GOOD] CNN clears the metadata ceiling" message is misleading — it cannot see the scanner confound; do not quote it. Legacy-run outputs backed up in `models_legacy_backup/` and `reports_legacy_backup/`.
- **2026-12-05** — **Diagnosis: scanner/acquisition footprint, not lung content.** (a) A Random Forest on trivial features with no lung modelling reaches test patient AUC 1.0000 from image width/height/file size alone, and ≈ 1.0 from brightness statistics alone (using `reports/eda/cov_caldas_image_technical_features.csv`). (b) `reports/eda/acquisition_domain_overlap.csv`: in the released frontal subset, AGFA CR85 (8-bit) has 0 positive vs ≈ 2,209 negative images; GE Optima (14-bit) has ≈ 1,466 positive vs ≈ 46 negative. (c) Age-matched evaluation does not remove the brightness cue (standard pipeline gray-level features still 0.996 on the 44 age-matched test patients), so it is not age.
- **2026-12-06** — **Cov-Caldas paper (Alzate-Grisales et al., 2022) read against our data.** Paper: two scanners, GE Optima XR646 (2,777 pos / 2,113 neg images) and AGFA CR85 (300 pos / 2,117 neg); the authors' own CNN experiments used **GE images only** "to ensure COVID-19 is classified and not a type of image", with accuracy ≈ 87% (≈ 84% after lung segmentation). Also stated: negatives partly pre-pandemic (2016–2019; labelled by date) and positives Sept 2020–Nov 2021; positives mostly 50–80 y while negatives peak at 20–30 y plus children; image sizes 646×835 to 2,970×2,460 px. **Our PNG count on disk is 1,507 positive + 2,961 negative = exactly the verified table**, so the age/sex filter dropped nothing: the public MIDS release itself is a subset (≈ 49% of paper's positives, ≈ 70% of negatives) and is far more scanner-skewed than the paper's full collection (≈ 46 GE negatives vs 2,113). Released AGFA negatives (≈ 2,209 frontal) even exceed the paper's AGFA negative count (2,117) — the numbers do not reconcile; cause unknown. **Correction to the 2026-09-28 entry:** Cov-Caldas is same-hospital, but NOT same-scanner across classes in the released files, so the claim that the pivot removed the domain-shift risk does not hold for the MIDS subset.
- **2026-12-06** — Figshare collection (DOI `10.6084/m9.figshare.c.5833484`) lists 12 items: for each class `MIDS`, `Tables`, `NPY Processed`, `XNAT 1/2/3` (DICOM). Sizes/contents of `Tables`, `NPY Processed`, `XNAT` not yet checked; ≈ 35 GiB free on D:. The ~11–12 GB already downloaded are the two MIDS archives. **Open question for the team** (not decided): does using the authors' other Figshare files (GE-only protocol) count as "same dataset"? The MIDS files stay the working data until then.
- **2026-12-05/06** — **Mitigation tooling built (local, not yet pushed):** `src/utils/image_io.py` (overwrite; same public API) now has three pipelines selected by env var `IMAGE_PIPELINE` = `legacy` | `standard` (default; `standard_v2`: bit-depth harmonization, auto-crop of empty canvas, 5% margin, square crop, robust rescale, 224 px, 8-bit, histogram equalization) | `masked` (`standard_v2` + torchxrayvision PSPNet lung mask with a fixed, label-free fallback chain: baseline → equalized → inverted → inverted+equalized; masks cached in `data/processed/lung_masks_v2/`). New scripts: `src/data_processing/precompute_lung_masks.py`, `src/eda/check_standardization_leakage.py` (trivial-feature leakage test with bootstrap CIs, `--eval-set age_matched`), `src/eda/diagnose_failed_masks.py`. Extra dependency: `pip install torchxrayvision` (needs internet once for weights).
- **2026-12-06** — **Measurements of the mitigation (trivial-feature test AUC; lower = more equal footing).** Full-test sample (300 images/split): legacy ≈ 1.0 on all feature sets; standard_v2 gray-level 0.983, border/centre 0.955, thumbnail 0.970; masked gray-level **0.672**, border/centre 0.803, thumbnail 0.974. Age-matched test, all 3,764 images (44 patients, wide CIs): standard gray-level 0.996 [0.98–1.00], thumbnail 0.975; masked gray-level **0.748** [0.60–0.88], thumbnail **0.936** [0.85–1.00], all features 0.930 [0.84–0.99]. Reading: masking removes most of the brightness/scanner cue, but a lung-shape/layout cue (≈ 0.93–0.97) remains and is mostly *not* explained by age; its cause (view, positioning, anatomy, real disease signal, residual scanner texture) is not yet known. Lung masks computed for all 3,764 images: failures 46/2,258 negatives (2.0%) vs 34/1,506 positives (2.3%). Early failures were traced to infant X-rays (age 0) whose small chest sits on a large black canvas; the auto-crop step fixed most of them. ~93 negatives (and no positives) only segment when the input is inverted — possible polarity cue, to be handled.
- **2026-12-06** — **Honest framing for the paper (pending team confirmation):** unless a GE-only comparison becomes available, a CNN on Cov-Caldas MIDS cannot be claimed to detect COVID; the defensible contribution is the shortcut audit (metadata ceiling ≈ 0.94, trivial-feature AUC ≈ 1.0, CNN AUC 1.0, effect of standardization and lung masking), reported with the paper's own GE-only protocol as the recommended fix. Any CNN or fusion number must be reported next to the trivial-feature and age/sex baselines.

- **2026-12-06** — **Lung-masked CNN result (ResNet-18, `IMAGE_PIPELINE=masked`, pos_weight 1.57, early stopped at epoch 9, best val AUC 0.9969 at epoch 5, ≈ 230–275 s/epoch).** Patient-level AUC: val 0.9969; **test (full, 217 patients) 0.9969** (sens 0.957, spec 0.988); **test age-matched (44 patients) 0.9897** (sens 0.955, spec 1.000); AP-only (177 patients) 0.9960; PA-only (84 patients, only 16 positive) 1.0000. Legacy-pipeline run for comparison: 1.0000 on every subset. Masking lowered AUC by only ≈ 0.003–0.010. Applying the decision tree in `SUMMARY_TABLE.txt`: (1) age-matched AUC above the age/sex baseline (0.94) — yes; (2) more than 10 points above the trivial lung-only features (≈ 0.93–0.97) — **no** (≈ 3–6 points); (3) similar AUC on AP-only and PA-only — yes, but uninformative here because scanner is independent of view. Conclusion: the CNN is still dominated by a shortcut; no evidence yet that it detects COVID. For scale, the dataset paper's GE-only experiments report ≈ 84–87% accuracy (≈ 84% after lung segmentation) versus ≈ 98% here (different splits and setups; an indication, not proof). The training script's printed "[GOOD] CNN clears the metadata ceiling" line cannot see the scanner confound and must not be quoted. Outputs: `reports/baselines/cov_caldas_cnn_results_masked.csv`, `models/checkpoints/cov_caldas_resnet18_masked.pt` (needs `IMAGE_PIPELINE=masked` at inference, e.g. in the app and Grad-CAM); the legacy run is in `models_legacy_backup/` and `reports_legacy_backup/`. Most likely remaining cue (untested hypothesis): scanner-specific fine texture/noise/sharpness inside the lungs.

## 5. TEAM ROLES (unchanged)

| Member | Primary phases | Responsibilities |
|---|---|---|
| **1 — Data Engineering & Clinical Analysis** | 1, 2, 3 | Dataset download & integrity checks (both datasets), cleaning, patient-level join verification, target construction, EDA, leakage audit, patient-level split |
| **2 — Computer Vision / DL** | 5 | Image preprocessing, CNN/transfer learning, augmentation, Grad-CAM |
| **3 — ML + Metadata DL** | 4, 6, 8 | LogReg/RF/XGBoost, metadata MLP (shared age/sex feature set for Stage 1; full RICORD metadata for Stage 2), metrics suite, SHAP |
| **4 — Multimodal Fusion + Research** | 7, 8, 9 | Fusion architecture (both stage heads), training loop, ablation, external validation, literature/methodology/results writing |

**Shared checkpoints:**
- End of Phase 2: everyone reviews the frozen train/val/test **patient-level** split — across *both* datasets — before any modeling starts.
- End of Phase 5: Stage 1 (detection) results reviewed as the Monday 60% checkpoint if Stage 2 isn't ready yet.
- End of Phase 5 & 6: Members 2 and 3 hand embeddings/checkpoints to Member 4 for Phase 7 fusion.
- End of Phase 8: whole team reviews metrics (both stages) together before anything goes in the paper draft.

## 6. HOW TO RESUME IN A NEW CONVERSATION

1. Upload this file plus `01_RESEARCH_dataset_literature.md` (in the repo these are saved as `00_PROJECT_MASTER (1).md` / `01_RESEARCH_dataset_literature (1).md`) (and any `src/`, `data/processed/`, `reports/` files that exist by then — raw data under `data/raw/` is too large to upload, just describe what's there if relevant).
2. Say: "Resume this project — see 00_PROJECT_MASTER.md for status, continue from the first ⬜/🟡 phase."
3. Nothing else needs to be retyped — the assistant will pick up from the Decisions Log and status table.
---

## 7. STANDING REVIEW AND WAY FORWARD (added Sun Dec 6, 2026, evening; revised after reading the repo)

*Repo reviewed: branch `stage1-codex-implementation`, head `87a01c4` ("Add standardized and lung-masked image pipelines, leakage checks, update master tracker", Dec 6, 18:19 IST). This section supersedes the ordering of the §3 to-do list; §3 items stay valid but follow the priority order below.*

### 7.1 Where the project stands

| Area | State | Can it be trusted? |
|---|---|---|
| Data, verification, frozen patient-level split | Done (4,468 images, 1,438 patients, split frozen) | Yes |
| Metadata baselines (LogReg / RF / XGBoost) and metadata MLP | Test AUC 0.881 / 0.939 / 0.919, MLP val ≈ 0.887 | Yes, but age alone nearly separates the classes |
| Image CNN (ResNet-18) | Legacy test AUC 1.0000; lung-masked test AUC 0.9969 (age-matched 0.9897) | No. Shortcut-dominated, not evidence of COVID detection |
| Shortcut audit (trivial features, scanner overlap, standardization, lung mask) | Done | Yes, strongest result so far |
| Fusion (Stage 1) | Code exists, never run | n/a |
| Plots, Grad-CAM, SHAP, ablation table | Not run | n/a |
| Stage 2 (severity, RICORD-1c) | On hold | n/a |
| App and paper | Skeleton only | Paper must be reframed as an audit |

### 7.2 Problems, ranked by how much they block the project

1. **P1: Label is almost the same as scanner.** From the DICOM metadata table in the repo (3,764 frontal images): every AGFA CR85 image (2,209) is negative; GE 14-bit images are 1,466 positive vs **46 negative**. Any image model can score near 1.0 by reading the scanner. Lung masking only lowered AUC by 0.003 to 0.010.
2. **P1b (new, found in the repo): the test split contains zero GE negatives.** GE 14-bit negatives by split: train 32, val 14, **test 0**. Every test number, including the age-matched and AP/PA subsets, is therefore blind to scanner: a model that only recognises "GE vs AGFA" scores perfectly there. The val set has 14 GE negatives, and the CNN used val for early stopping.
3. **P2: Age confound.** Age and sex alone give AUC ≈ 0.94; positives mostly 50 to 80 y, negatives peak at 20 to 30 plus children. Age-matched sets are tiny (44 test patients), so CIs are wide.
4. **P3: Time-period confound.** Negatives partly pre-pandemic (2016 to 2019), positives Sept 2020 to Nov 2021. Not fixable with released metadata.
5. **P4: Released subset does not match the paper.** About 49% of the paper's positives and 70% of its negatives; the AGFA negative count exceeds the paper's. Cause unknown.
6. **P5: Misleading tooling.** `train_cnn.py` prints "[GOOD] CNN clears the metadata ceiling". It cannot see scanner confounds. Never quote it.
7. **P6: Repo hygiene (new).** (a) `models/checkpoints/cov_caldas_resnet18_best.pt` (44 MB) is tracked in git although `.gitignore` lists `models/checkpoints/`, so it was committed earlier and it is the legacy checkpoint. (b) `data/processed/*.csv` and `reports/eda/*.csv` are also tracked despite being in `.gitignore`; the committed `cov_caldas_dicom_metadata_analysis.csv` has no `image_path`/`patient_id` columns, so `src/eda/inspect_ge_negative_overlap.py` fails on the committed copy. (c) Duplicate scripts (`image_io_FIXED.py`, `*_FIXED.py`, `image_io_BEFORE_BITDEPTH_FIX.py`) sit in the repo. (d) The committed master file is older than the one in this conversation (it does not contain the masked-run result). (e) The masked checkpoint needs `IMAGE_PIPELINE=masked` at inference.

### 7.3 Ways around it, with expected value

| # | Option | Cost | Fixes | Expected outcome |
|---|---|---|---|---|
| A | **Scanner-swap probe (replaces my earlier "same-scanner probe", which P1b shows was too weak).** Retrain the masked ResNet-18 with all 46 GE negatives removed from train and val. Test on those 46 GE negatives plus held-out GE positives. Do not touch the frozen split files; write a separate probe table. | One training run, about 30 min | Diagnoses P1 | If the model calls the GE negatives positive (specificity near 0) while still scoring about 0.99 on the normal test set, the shortcut is proven. A wide CI is expected (46 images), but a 0% vs ~99% gap is detectable |
| B | **Blur and downscale robustness test** of the saved masked checkpoint, no retraining. | 1 to 2 hours | Diagnoses P1 | AUC collapse as detail is removed means the model reads fine texture (scanner noise/sharpness) |
| C | **Check the other Figshare items** (XNAT 1/2/3 DICOM, NPY Processed, Tables). Sizes unchecked; about 35 GiB free on D:. DICOM headers name the scanner explicitly. | Sizes: minutes; download: hours | P1, P1b, possibly P4 | The only route to enough GE negatives (paper reports 2,113) for a real GE-only experiment, the authors' own protocol |
| D | **Scanner-aware training, only after C works** (GE-only training, scanner-balanced sampling, group-DRO, gradient reversal). | Days | P1 | Needs scanner overlap in the data; cannot work with today's files |
| E | **Low-pass / texture-suppression training** (heavy blur, 64 to 128 px, noise and JPEG augmentation). | 1 to 2 days | Part of P1 | Cheap partial mitigation; report as ablation, not proof |
| F | **Revive Stage 2 (severity, RICORD-1c)** as the defensible multimodal result. Severity is graded within positives only, so there is no positive-vs-negative source confound. RICORD re-download (12.27 GB) if not on disk. | Days | Valid multimodal story | Image + clinical fusion on a label that is not scanner-coded. RICORD clinical fields are few, so fusion gain may be small; report honestly |
| G | **Run fusion and ablation anyway** on masked images, labelled as confounded. | 30 min | Completes the ablation table | Expect about 0.99+; shows two shortcuts adding together |
| H | **Reframe the paper as a shortcut audit** with the GE-only protocol as the recommended fix. | Writing | P5, deliverable | Honest and reproducible even if C fails |
| I | **Repo clean-up** (see P6): `git rm --cached` the checkpoint and the generated CSVs, delete the duplicate `*_FIXED` scripts after confirming nothing imports them, push the up-to-date master file. | 30 min | P6 | A reproducible branch the team can pull |

### 7.4 Recommended order

1. **Today:** B (no retraining) and A (one 30-minute run). Send Figshare sizes so C can be decided.
2. **Next:** G (fusion, plots, Grad-CAM) with the confound caveat on every image number; I (clean-up) before the next push.
3. **Team decision:** whether the authors' other Figshare files count as the same dataset (C), and whether to reactivate Stage 2 (F).
4. **If C yields GE negatives:** rebuild the split by scanner so the test set contains GE negatives, rerun metadata, CNN and fusion on GE-only data, then D and E as ablations.
5. **Always:** update this file after each step and write the paper as an audit (H) unless C succeeds.

### 7.5 Decisions Log additions

- **2026-12-06 (evening)** Repo `jshardul26/cov_caldas_edi`, branch `stage1-codex-implementation`, head `87a01c4` reviewed. From the committed DICOM metadata table: GE 14-bit negatives are 46 images (train 32, val 14, test 0); AGFA is 100% negative (train 1,547, val 301, test 361). **The frozen test split has no GE negatives, so no test-set number can detect the scanner shortcut.** Correction to the earlier plan: the proposed "same-scanner probe on val+test" is not usable (test has none); replaced by the scanner-swap probe (option A).
- **2026-12-06 (evening)** Repo hygiene issues recorded in 7.2 P6; clean-up (option I) added to the plan.
- **2026-12-06 (evening)** Priority order set in 7.4. Figshare item sizes could not be read from the review session; the team must read them from Figshare directly.
- **2026-12-06 (evening)** Open input: the user said a specific problem would be shared next; not yet received. Record it here when it arrives.

### 7.6 Facts read from the dataset paper (Alzate-Grisales et al., 2022, Sci Data 9:757), and what they change

Read from the PDF the team supplied, pages 1 to 8.

- **Scanners and counts (Fig. 4, text).** GE Optima XR646: 2,777 positive / 2,113 negative images. AGFA CR85: 300 positive / 2,117 negative. Totals 3,077 positive (657 subjects) and 4,230 negative (2,164 subjects). Our released MIDS PNGs are 1,507 positive and 2,961 negative (309 and 1,129 patients with usable metadata). The repo's file-extension listings confirm the release really holds only those PNGs (positive: 1,507 png, 1,467 json; negative: 2,961 png, 2,956 json), so the gap is not a failed download or a metadata filter.
- **The authors' own experiments used GE images only**, so that "COVID-19 is classified and not a type of image". Each of their three random-seed splits has about 300 GE negatives in the test set (seed 1: test 701 = 303 neg + 398 pos; seed 2: test 685 = 299 + 386; seed 3: test 730 = 300 + 430). Our frozen test split has 0 GE negatives.
- **Their reported performance** is accuracy 84.5 to 87.7% for the best models without lung segmentation (specificity 84 to 92%) and about 81 to 85% with a U-Net lung mask, using Keras transfer learning (InceptionV3, VGG16, ResNet152V2, DenseNet201, InceptionResNetV2). This is the real benchmark for a same-scanner comparison; our 0.99+ AUC is far above it.
- **Three download formats exist**: DICOM from XNAT, MIDS (what we have), and "preprocessed and stored in numpy array format to perform the experiments". The paper says the images were separated into train/validation/test with three random seeds at 70-15-15 and verified to use different patients in each set, and that "this structuring modality has the images packed in numpy array files". **Inference, not verified:** the NPY item probably holds those GE-only experiment splits, which would be the cheapest way to get about 2,113 GE negatives. We do not know its size, image resolution, or whether it keeps patient IDs and age/sex.
- **Time period (Fig. 5, Fig. 8).** Positives are Sept 2020 to Nov 2021. Negatives are Jul 2016 to Apr 2021, with about 2,050 negative images in the latest date bin and roughly 1,500 in 2019. **Inference, not verified:** the 2,113 GE negatives are probably the 2020-21 PCR-negative studies and the 2,117 AGFA negatives the older ones, which would make scanner and time period one and the same confound among negatives. If the GE-only protocol is used, the negatives are also contemporaneous with the positives. Check by reading the study date from the MIDS JSON sidecars of the 46 GE negatives against the AGFA negatives.
- **Age (Fig. 7, Fig. 10).** Positives: most between 50 and 80. Negatives: peak at 20 to 30 plus a second group at 60 to 90. A GE-only subset will not remove the age gap, so the metadata ceiling must be recomputed on any GE-only data.
- **The authors' lung-segmentation result matches ours in direction**: masking lowered their accuracy by about 3 points, and lowered our AUC by 0.003 to 0.010.

**Effect on the plan.** Option C (other Figshare items) becomes the main route, in this order of preference: (1) `NPY Processed` for each class if it is GE-only and small; (2) `XNAT` DICOM if the NPY lacks metadata or patient IDs, because DICOM headers give scanner, view and date. Any new split must be by patient and by scanner so that the test set contains GE negatives. Compare results with the paper's 84 to 88% accuracy range, and do not expect 0.99.

### 7.7 Decisions Log additions (paper)

- **2026-12-06 (late evening)** Dataset paper read in full for scanner and experiment details (see 7.6). Confirmed the authors' protocol is GE-only with about 300 GE negatives per test set. Confirmed from the repo's extension listings that the MIDS release is exactly 1,507 positive and 2,961 negative PNGs. Identified `NPY Processed` as the likely GE-only experiment data (unverified). Two inferences recorded as open checks: negatives' scanner may track study period; NPY contents unknown.
- **2026-12-06 (late evening)** Next concrete action for the team: open the Figshare collection (DOI `10.6084/m9.figshare.c.5833484`), read the file size and file list of the `NPY Processed` and `XNAT 1/2/3` items for both classes, and paste them into this file.

### 7.8 Figshare item facts read from the item pages (pasted by the user, Dec 6, 22:05 IST)

| Item | Size | Page description |
|---|---|---|
| NEGATIVE - NPY Processed (`.zip`) | 5.14 GB | "Preprocessed negative images stored in numpy array format (npy)" |
| POSITIVE - NPY Processed (`.zip`) | 6.19 GB | "Preprocessed positive images stored in numpy array format (npy)" |
| NEGATIVE - Tables | 552.54 kB | Tables of the negative images: subject, session, file path, partition (train, dev, test), image projection (frontal, lateral) |
| POSITIVE - Tables (`.zip`) | 687.63 kB | Same for the positive images |
| XNAT 1/2/3 (both classes) | not yet read | DICOM |

Direct download links given on the pages: negative Tables `ndownloader/files/36035624`, positive Tables `ndownloader/files/36035654`, negative NPY `36035537`, positive NPY `36038918` (all under `https://springernature.figshare.com/`).

What this changes:
- **Tables carry no scanner, age, sex or date.** They give subject, session, file path, partition and projection only. They cannot by themselves identify GE negatives, but they are tiny and should show (a) how many images each class has in the full collection, (b) which of those are not in our MIDS release, and (c) the authors' train/dev/test partition.
- **The NPY page does not say GE-only.** The earlier guess that NPY holds the authors' GE-only experiment data remains unverified. NPY arrays are preprocessed, so they probably lose the DICOM scanner fields; a scanner label for images outside our MIDS release would have to come from the XNAT DICOM headers. Total NPY size 11.33 GB (about 10.5 GiB) fits in the ≈ 35 GiB free on D:.
- **Still unknown:** XNAT 1/2/3 sizes for both classes; whether NPY images keep a resolution and patient key that we can use.

**Next action:** download the two Tables files (about 1.2 MB total), print column names, row counts per class, partition counts and projection counts, and paste them here.

### 7.9 Figshare Tables read (user paste, Dec 6, 23:57 IST)

Files: `SES_Negative_info_Seed1.csv`, `SES_Positive_info_Seed1.csv`, and for Seeds 1, 2 (and 3 for positives; the pasted list was cut off before the rest) `Info_{Neg,Pos}_{Train,Dev,Test}_Seed{n}.tsv`. Columns: index, `subject`, `session`, `filepath` (DICOM path of the form `001163/002000/6448/DICOM/<uid>.dcm`), `partition` (`tr`/`dev`/`te`), `projection` (F = frontal; some rows blank). No scanner, age, sex or date columns.

Measured row counts (header excluded): **negative table 2,113 rows; positive table 3,077 rows; `Info_Neg_Test_Seed1.tsv` 303 rows.**

What these numbers show:
- **The negative table has exactly 2,113 rows, the paper's GE negative count** (paper: GE 2,113 negative; AGFA 2,117 negative). Its Seed-1 test file has 303 rows, equal to the paper's Seed-1 GE test negatives (303). So the negative table is the authors' GE-only negative set, with their patient-level partition. The AGFA negatives are not in it. (Inference from matching counts; to be confirmed by `check_figshare_tables.py`.)
- The positive table has 3,077 rows, the paper's total positive count, so it appears to include the 300 AGFA positives as well. The authors' Seed-1 positive test file is about 400 rows by file size, close to the paper's 398, so their experiments used the GE positives only; filtering the positive table to GE needs a scanner label that the table does not hold.
- The train+dev+test files appear to cover about 120 to 160 fewer rows per class than the full table (estimated from file sizes, not counted). Rows with blank projection are one possible reason. Confirm with the script.
- Weak, unverified hint on the NPY items: NPY size per image is similar across classes only if NEGATIVE NPY holds about 2,113 images (≈ 2.4 MB each) rather than 4,230 (≈ 1.2 MB each); positive NPY is ≈ 2.0 MB per image at 3,077. If NPY is GE-only, scanner is constant in it, which is exactly the comparison we need.

Consequences:
1. **The 2,113 GE negatives exist in the full collection; only 46 are in our MIDS release.** This is the P1 fix, and it is available in `NPY Processed` and/or `XNAT` DICOM.
2. **Scanner labels for our MIDS negatives can be derived from table membership** (in the negative table = GE) and cross-checked against the DICOM manufacturer field, once the subject-ID mapping between the tables (e.g. 1163) and our patient IDs (sub-S03…) is confirmed.
3. **Trade-off:** NPY is probably images only (no age/sex), so the fusion branch needs age/sex from elsewhere; XNAT DICOM headers may keep them but are larger and need conversion.
4. A new split on GE-only data can reuse the authors' patient-level partition (check `check_figshare_tables.py` for subject overlap) or our own patient-level split. Our frozen split stays untouched for the MIDS audit.

New script: `src/eda/check_figshare_tables.py` (diagnostics only; tested on synthetic files, not yet on the real tables). Run:
`python src/eda/check_figshare_tables.py`

Open items: XNAT 1/2/3 sizes; NPY file layout (array shapes, per-seed copies); whether NPY keeps subject IDs; age/sex source for GE-only data.

### 7.10 Decisions Log additions

- **2026-12-06 (23:57)** Figshare Tables downloaded and unzipped by the user into `data/raw/cov_caldas_extra/tables/{positive,negative}` (scripted downloads from Figshare returned 0 bytes; browser download worked). Negative table = 2,113 rows = paper's GE negative count; positive table = 3,077 rows = all positives. Conclusion for the plan: Option C is the route; next is to check NPY/XNAT contents and confirm the ID mapping with `check_figshare_tables.py`.

### 7.11 Results of `check_figshare_tables.py` on the real Tables (user paste, Dec 7, 00:01 IST) and a correction to 7.9

Measured:
- Negative table: 2,113 rows, 1,135 subjects, 1,866 sessions; partition tr 1,480 / dev 310 / te 323; projection F 1,987, blank 126. Positive table: 3,077 rows, 657 subjects, 2,468 sessions; partition tr 2,151 / dev 463 / te 460 / NR 3; projection F 2,617, blank 460.
- Authors' per-seed files (frontal rows only: 1,987 negative and 2,617 positive): negative Seed 1 / 2 / 3 = train 1,389 / 1,409 / 1,389, dev 295 / 279 / 298, test 303 / 299 / 300 (these equal the paper's test negative counts); positive Seed 1 / 2 / 3 = train 1,831 / 1,838 / 1,829, dev 387 / 390 / 355, test 399 / 389 / 433 (paper: 398 / 386 / 430, within 1 to 3).
- **Subject overlap between train, dev and test is 0 in all three seeds, for both classes**, so the authors' partitions are patient-level.
- ID matching to our `patient_id` (format `covcaldas_sub-S03xxxxx`): negatives match best on the last 4 digits, 1,737 of 2,258 negative images (77%); positives match poorly under every rule (63 of 1,506, about chance), so the positive ID mapping is unknown. The DICOM-metadata cross-check was skipped because the local `cov_caldas_dicom_metadata_analysis.csv` has no `image_path` column (the committed and local copies were generated by an older version of `analyze_dicom_metadata.py`).

**Correction.** Section 7.9 inferred that the negative table is GE-only because its 2,113 rows equal the paper's GE negative count. The new output makes that doubtful: our DICOM data labels almost all our negatives as AGFA (2,209 AGFA vs 46 GE frontal), yet 77% of our negative images match subjects in this table, and our frontal AGFA negatives (2,209) outnumber the table's frontal negatives (1,987). Either the ID match is partly coincidence (the table's 1,135 subjects may cover about half of a shared 1 to ~2,200 numbering, so a chance match rate near 50% is possible), or the paper's scanner counts do not describe these images. This is unresolved. **No scanner conclusion about the Tables may be written in the paper until the cross-tab below has been run.**

Next action: regenerate the DICOM metadata table with `python src/eda/analyze_dicom_metadata.py` (the current script writes `image_path`), then rerun `check_figshare_tables.py` to get the cross-tab of manufacturer against membership in the negative table.

### 7.12 Scanner cross-tab and regenerated DICOM metadata (user paste, Dec 7, 00:05 IST)

Regenerated `cov_caldas_dicom_metadata_analysis.csv` (3,764 frontal images; JSON sidecar found for 3,721, missing for 43).

| Class | Manufacturer | Images |
|---|---|---|
| negative | Agfa CR 85 (8-bit, window 128/256, rescale type P-VALUES, software acp_5206 2,150 / acp_5102 59) | 2,209 |
| negative | GE Healthcare (14-bit, rescale type US) | 46 (Optima XR220 43, XR646 3) |
| negative | metadata missing | 3 |
| positive | GE Healthcare (14-bit) | 1,466 (Optima XR220 1,413, XR646 53) |
| positive | Agfa | 0 |
| positive | metadata missing | 40 |

Membership in the authors' NEGATIVE table (our patient ID, last 4 digits) against scanner, for our negative images: **Agfa 1,714 in table / 495 not; GE 21 in table / 25 not; missing 2 / 1.**

Conclusions:
1. **Hypothesis in 7.9 rejected.** If the negative table were GE-only, GE rows would be True and Agfa rows False. The opposite holds: 78% of Agfa negatives are in the table, and GE negatives are in it less often (21 of 46, 46%). Under chance matching at the Agfa rate (0.776), seeing 21 or fewer of 46 has probability about 2.5e-6. So either the ID rule is not a valid join, or the table is not scanner-specific. **The Tables cannot be used to derive scanner labels.** Do not write any scanner statement based on them.
2. **The scanner confound is complete in what we have:** every one of the 2,209 Agfa images is negative, and 1,466 of the 1,512 GE-labelled images are positive. The model names in the DICOM headers also differ from the paper's description: the paper names only Optima XR646 and Agfa CR85, while the headers show Optima XR220 for 1,456 images (1,413 positive, 43 negative) and XR646 for 56. Treat the paper's scanner counts as unverified.
3. **Possible polarity cue (to verify):** 179 positive images (12.2%) have photometric MONOCHROME1 / presentation LUT INVERSE, against 7 negatives (0.3%). Check how the MIDS PNGs were exported and whether `image_io.py` corrects inversion consistently. This may relate to the earlier finding that about 93 negatives only segment when inverted.
4. **The authors' 84 to 88% accuracy** can no longer be read as a same-scanner benchmark: if their negatives were mostly Agfa-labelled in the DICOM headers, their setup may also have been scanner-separable, with the lower accuracy coming from their preprocessing and lower resolution. This is unresolved; the paper's accuracy is a reference point only.
5. **What would settle it:** the XNAT DICOM files. The Tables' `filepath` column (`001163/002000/6448/DICOM/<uid>.dcm`) is the DICOM path inside XNAT, so each table row can be matched to its DICOM header exactly, without the ID rule. Reading the Manufacturer field for the negative rows would show how many GE negatives the full collection really holds.

### 7.13 Decisions Log additions

- **2026-12-07 (00:05)** Scanner cross-tab run. Negative table is not GE-only by our data; the ID join is unreliable; Tables give no scanner. The paper's scanner counts are not verified by the DICOM headers (XR220 not mentioned in the paper). NPY and XNAT downloads are on hold until the XNAT sizes are known. Plan: download one negative XNAT part only, read the Manufacturer tag of its files, and count GE vs AGFA, to learn whether the full collection has a usable GE negative group at all.

### 7.14 NEGATIVE XNAT item facts (user paste, Dec 7, 00:12 IST) and the header probe

| Item | Size | Page description |
|---|---|---|
| NEGATIVE - XNAT - 1 (`NEGATIVE - XNAT.zip.001`) | 4.88 GB | "First part of Negative XNAT Images, in DICOM format" |
| NEGATIVE - XNAT - 2 (`.zip.002`) | 4.88 GB | second part |
| NEGATIVE - XNAT - 3 (`.zip.003`) | 4.54 GB | third part |

Total about 14.3 GB for the negative DICOM archive. The three items are **one zip cut into raw pieces** (`.zip.001/.002/.003`), not three independent sets, so a single piece cannot be opened as a normal zip by itself. Positive XNAT sizes still unknown.

**Probe script** `src/eda/probe_xnat_part.py` (tested on a synthetic split ZIP64 archive of fake DICOMs, not yet on the real files): reads the zip's central directory from the last piece alone, which lists every file in the whole archive, then reads DICOM headers for the files that lie inside the pieces downloaded, without extracting anything. It reports: file count of the whole negative archive; how many of its paths are in the authors' negative table; manufacturer, model, bits stored, view, photometric, study date, patient age and sex for a sample of up to 600 files, and a manufacturer x in-table cross-tab. It tells us (1) whether the negative archive holds about 4,230 images or about 2,113, (2) how many GE negatives it contains, and (3) whether the DICOM headers keep age, sex and study date (needed for the fusion branch).

Plan: download only `.zip.003` (4.54 GB, browser download; scripted downloads from Figshare return 0 bytes), run the probe on it, and decide from the result whether the other two pieces are worth another 9.8 GB. A sample from the last piece is not random (files are ordered inside the zip), so a result that shows plenty of GE negatives is informative, while a result showing none does not yet prove that the other pieces have none.

### 7.15 Decisions Log additions

- **2026-12-07 (00:12)** XNAT negative archive is a 14.3 GB split zip (4.88 + 4.88 + 4.54 GB). Probe script written and tested on synthetic data. Next step is a single 4.54 GB download of the last piece; no other Figshare download is approved yet.

### 7.16 RESULT: probe of `NEGATIVE - XNAT.zip.003` (user paste, Dec 7, 10:17 IST). This revises 7.12.

Measured (central directory = whole negative archive; headers = a sample of 600 of the 1,116 files stored inside the downloaded last piece):
- **Whole negative archive: 4,230 DICOM files = the paper's total negative count.** Archive size 15.36 GB (decimal; Figshare's 4.88/4.88/4.54 are in binary units). 1,940 distinct subject folders. 475 entries do not match the expected `subject/session/series/DICOM/<uid>.dcm` pattern; their names have not been seen yet.
- Table match by exact file path: 1,759 archive entries are in the authors' negative table (2,113 rows); 354 table rows were not found, which may be partly due to the 475 non-matching names.
- **Scanner in the sample: GE Healthcare 573 (Optima XR220 306, XR646 267), Agfa CR 85 27.** Bits stored 14 for all GE, 8 for all Agfa. View: AP 392, PA 203, LL 5. Photometric MONOCHROME1 in 34 of 600.
- **Scanner x table membership (exact path join): Agfa 0 in table / 27 out; GE 476 in / 97 out.** No Agfa file is in the table.
- Study dates in the sample: 2019-03-03 to 2021-12-04. Patient age is present in only 169 of 600 headers; sex in all 600.

Revision of 7.12:
1. The 7.12 rejection of "the negative table is GE-only" rested on the last-4-digit ID join, which was not a valid join (it matched only because both sets use overlapping small numbers). The exact path join now shows the negative table contains **no Agfa files in the sample (0 of 27) and mostly GE files (476 of 573)**. So the table is consistent with being the authors' GE negative set, and Tables can derive scanner labels **by file path, not by subject ID**. Remaining GE files outside the table (97 of 573) are unexplained: lateral views, the 475 odd-named entries, or GE studies the authors excluded.
2. The authors' GE-only protocol is therefore likely real and reproducible, and their 84 to 88% accuracy is again a usable same-scanner reference. This reverses the 7.12 point 4, which doubted it.
3. **The full collection does hold many GE negatives.** The last piece alone has about 1,116 files, of which about 95% (sample estimate) are GE, so roughly 1,000 GE negatives in one 4.88 GiB piece, against 46 in our MIDS release. The whole 4,230 file archive is probably ordered so that scanners are grouped, which would put the GE negatives in the later pieces and the Agfa ones in the first (inference; the slice histogram added to the script will show it).
4. **The paper's scanner description is only partly right:** it names XR646 and CR85, but the headers show XR220 (306 of 573 GE) as well.

New problems this exposes:
- **Format confound if sources are mixed.** Our positives are MIDS PNGs; new negatives would be raw DICOM. Converting them differently would create a new shortcut. Both classes must go through the same pipeline: both from DICOM (needs positive XNAT, sizes not yet known), or both from NPY (authors' own preprocessing; layout and size per image unknown, no age/sex), or both from MIDS (impossible for GE negatives).
- **Time-period confound is not removed.** GE negatives span at least 2019-03 to 2021-12 in the sample, while positives are Sept 2020 to Nov 2021 (paper). Get the date distribution per class before claiming a clean comparison.
- **Age and sex:** DICOM headers carry age for only 28% of the sample, so a GE-only fusion experiment would have no reliable age. Sex is present everywhere. The age/sex ceiling (0.94) must be recomputed on any new GE-only set.
- MONOCHROME1 (inverted) images appear in the negatives too (34 of 600, 5.7%), unlike the MIDS negatives (0.3%); polarity must be normalised in both classes.

### 7.17 Decisions Log additions

- **2026-12-07 (10:17)** Probe of the last negative XNAT piece done. Archive holds 4,230 negatives; the last piece is about 95% GE; table membership by file path separates GE from Agfa in the sample. Retracted the 7.12 conclusion that the Tables cannot give scanner labels (the ID join was invalid; the path join is valid). Next: (a) read the slice histogram and the odd entry names (rerun the updated script, no new download); (b) read dates per class; (c) get the positive XNAT sizes; (d) choose one common source for both classes (DICOM or NPY) before building any GE-only split.

### 7.18 POSITIVE XNAT item facts (user paste, Dec 7, 10:23 IST)

| Item | Size (as shown by Figshare) | Description |
|---|---|---|
| POSITIVE - XNAT - 1 (`POSITIVE - XNAT.zip.001`) | 4.88 GB | first part of Positive XNAT images, DICOM |
| POSITIVE - XNAT - 2 (`.zip.002`) | 4.88 GB | second part |
| POSITIVE - XNAT - 3 (`.zip.003`) | 2.99 GB | third part |

Positive DICOM total 12.75 GB; negative DICOM total 14.30 GB; both classes 27.05 GB. Already on disk: negative `.zip.003` (4.54 GB). Still to fetch if everything is needed: about 22.5 GB, to be checked against free space on D: (about 35 GiB free earlier, less now). Direct links: positive 1 `ndownloader/files/36035684`, 2 `36035672`, 3 `36035687` (scripted downloads from Figshare return 0 bytes; use the browser).

Reasoning for the plan:
- Both classes exist as DICOM, so both can go through one identical DICOM-to-image conversion, removing the PNG-vs-DICOM format confound (7.16).
- The positive table covers all 3,077 positive rows including the Agfa positives, so for positives the scanner can only come from DICOM headers, not from table membership.
- To avoid extracting 27 GB, read directly from the split zips and write only 224 px arrays (the probe already reads inside the split zip).
- Cheapest next step: download positive `.zip.003` (2.99 GB), run the probe with `--table` pointing at the positive table, and learn the positive archive size, its GE/Agfa mix, and the dates.

### 7.19 Decisions Log additions

- **2026-12-07 (10:23)** Positive XNAT sizes recorded (12.75 GB total). Preferred source for a GE-only experiment is DICOM for both classes. Next download: positive `.zip.003` only.

### 7.20 RESULT: probe of `POSITIVE - XNAT.zip.003` (user paste, Dec 7, 11:01 IST)

The pasted output has no "entries per 1 GB slice" or "example entry names" sections, so it was produced by the older copy of `probe_xnat_part.py`; the updated script has not yet been copied into `src/eda/`.

Measured (central directory = whole positive archive; headers = a sample of 600 of the 736 files stored in the downloaded last piece):
- **Whole positive archive: 3,077 DICOM files = the paper's total positive count and the positive table's row count.** Archive size 13.69 GB decimal. 560 distinct subject folders (the paper reports 657 subjects; the 391 odd-named entries are probably the difference).
- Table match by exact path: 2,686 in table, 391 entries not matching the path pattern, and 391 table rows not found. The two 391 figures are identical, which suggests the 391 table rows are present in the archive under a slightly different path format (inference; the odd names have not been seen). The negative archive had 475 odd entries against 354 unmatched table rows, so there the two numbers differ and need the same check.
- **Scanner in the sample: GE Healthcare 471 (XR220 400, XR646 71), Agfa CR 85 129 (21.5%).** Bits stored 14 for GE, 8 for Agfa. View: AP 496, PA 74, LL 30. MONOCHROME1 in 73 of 600 (12.2%).
- Scanner x table membership: Agfa 120 in / 9 out; GE 356 in / 115 out. **The positive table contains the Agfa positives** (unlike the negative table, which contained none of the 27 Agfa negatives sampled).
- Study dates in the sample: 2020-09-19 to 2021-11-16, matching the paper's positive period. Patient age present in 157 of 600 headers; sex in all 600.

What this changes:
1. **The full collection has Agfa positives.** About 129 of 600 sampled positives (about 21%) are Agfa, whereas the released MIDS positives contain none (1,466 GE, 40 unknown, 0 Agfa). Combined with Agfa negatives (about 2,117 in the paper), **both scanners hold both classes in the full collection.** The perfect scanner-label overlap problem (P1) is a property of the MIDS subset, not of the dataset. This also allows a within-scanner evaluation on each scanner and a scanner-stratified analysis, which MIDS never allowed.
2. **Unresolved:** the authors' positive seed files cover all 2,617 frontal positive rows, which would include Agfa positives, while their paper states GE-only experiments. The authors' protocol must not be assumed to match their table files.
3. **Data already on disk may support a first GE-only experiment without more downloads (estimate only).** From the two last pieces: GE negatives about 1,070 (95% of 1,116 files), GE positives about 580 (78.5% of 736 files), Agfa negatives about 50, Agfa positives about 160. These are scaled from 600-file samples taken from the end of the archives, which may not be representative of the whole archive. Subject folder (from the path) gives a patient-level key for splitting without age.
4. **Confounds that remain in the full data:** view mix (positives AP 83%, PA 12%, LL 5%; negatives AP 65%, PA 34%, LL 1% in the samples); polarity (MONOCHROME1 12% positives vs 6% negatives); age mostly missing from headers (about 26%); negative dates start at 2019-03 while positives start at 2020-09.

### 7.21 Decisions Log additions

- **2026-12-07 (11:01)** Positive archive probed: 3,077 files, scanner mix about 78% GE and 22% Agfa in the last piece. Full collection has Agfa positives, so scanner overlap exists for both classes; MIDS is the confounded subset. Next: copy the updated probe script, run it on both pieces with `--max-files 5000` to inventory every readable header (about 1,850 files), and send the two `xnat_probe_*.csv` files for exact counts, dates, subjects and view mix before deciding on more downloads or on building a GE-only set from the two pieces on hand.

### 7.22 Exact header counts from the two last pieces (user paste, Dec 7, 11:07 IST)

All readable headers were read (no sampling): negative piece 3 = 1,116 files, positive piece 3 = 736 files.

| Piece | GE Healthcare | Agfa CR 85 | Age in header | Study dates |
|---|---|---|---|---|
| NEGATIVE .003 (1,116) | 1,068 | 48 | 319 | 2019-03-03 to 2021-12-04 |
| POSITIVE .003 (736) | 575 | 161 | 194 | 2020-09-17 to 2021-11-16 |

Table membership by exact path: negative GE 875 in / 193 out, negative Agfa 0 in / 48 out; positive Agfa 152 in / 9 out, positive GE 433 in / 142 out.

The earlier 600-file estimates (GE negatives about 1,070, GE positives about 580, Agfa negatives about 50, Agfa positives about 160) held up. These are counts for the last third of each archive only, not for the whole collection.

Not yet known: view mix, inverted share, subject counts and the date distribution of the full inventories; the pasted summary did not contain them. The slice histogram and odd-name examples were again missing, so the updated `probe_xnat_part.py` is still not the copy that was run (a browser download with a suffix such as `(1)` is the likely cause).

New script `src/eda/summarize_xnat_inventory.py` (tested on synthetic CSVs only): reads the two `xnat_probe_*.csv` files and reports, per scanner and class, images, subjects, inverted images, date range; view mix; counts inside the date window where positives exist; GE-only images per quarter; and the size of a GE-only, frontal-only, date-matched set including subjects that appear in both classes. It writes `reports/eda/xnat_inventory_combined.csv`.

### 7.23 Decisions Log additions

- **2026-12-07 (11:07)** Exact header counts recorded (7.22). GE-only data on hand: 1,068 negative and 575 positive files before any view or date filtering; Agfa: 48 negative and 161 positive. Next: run `summarize_xnat_inventory.py` and send its output to size the date-matched, frontal GE-only set.

### 7.24 GE-only experiment builder (Dec 7, 11:20 IST)

Decision (with the user): build a small same-scanner set with at most 1 to 2 images per patient. This fixes repeated-patient dominance only; scanner, date window and view still have to be controlled by selection, which the script does and reports.

New script `src/eda/build_ge_only_set.py` (tested on synthetic split archives of fake DICOMs, including a dry run, a full build, the 2-images-per-patient cap, a patient-level split with no patient in two splits, polarity-inverted images, and loading of the output PNGs by the repo's `image_io.standardize_image`; **not yet run on the real DICOM files**, so unusual transfer syntaxes or pixel-decoding errors are untested):
- Reads the split zips in place (no extraction), headers of every readable file, keeps scanner = GE (option `--scanner Agfa`), frontal views AP/PA, study date inside the first-to-last positive date window (overridable), optional `--models XR220`, `--cap 2` images per patient taken from different sessions first.
- Patient id = class + subject folder number (the two archives may number subjects independently, so equal numbers are not assumed to be the same person). Class-stratified patient-level split 70/15/15, seed 42.
- Both classes go through identical conversion: polarity fix for MONOCHROME1, scale to the 14-bit range, area-average downscale to at most 1,024 px, 16-bit PNG (the format `image_io.py` reads as 14-bit).
- `--dry-run` prints counts per class and split, views, scanner models, inverted share, images per quarter, sex, age availability, and whether the test split holds both classes, and writes nothing.
- Output goes to `ge_experiment/` (separate from the frozen MIDS split, checkpoints and reports) with `data/processed/cov_caldas_master_frontal.csv` (+ AP-only and PA-only tables) and copies of `src/utils/*.py` and `src/models/cnn/train_cnn.py`, so training runs there unchanged: `cd ge_experiment ; python src/models/cnn/train_cnn.py`.

Caveats to report with any result from this set: only the last third of each archive is used; negative GE images and positive GE images come from different parts of the collection (subject numbers and dates may differ systematically); age is mostly missing, so the age/sex baseline cannot be recomputed reliably; the view mix and the Optima XR220 vs XR646 mix per class must be read from the dry run before training. Compare any CNN result with the trivial-feature leakage test (`check_standardization_leakage.py`) run on this set.

### 7.25 Decisions Log additions

- **2026-12-07 (11:20)** GE-only builder written and tested synthetically. Next: dry run on the two real pieces, read the class/split/date/view/model tables, then build and train only if both classes appear in every split and the quarters overlap.

### 7.26 Dry run of the GE-only builder on the real pieces (user paste, Dec 7, 11:18 IST): the selection is time-separated. DO NOT TRAIN ON IT.

Selection (GE, AP/PA, positives' date window 2020-09-23 to 2021-10-02, at most 2 images per patient): negative 244 images / 200 patients (train 174, val 35, test 35); positive 161 images / 105 patients (train 107, val 28, test 26). Both classes appear in every split.

| Quarter | Negative | Positive |
|---|---|---|
| 2020 Q3 | 0 | 3 |
| 2020 Q4 | 0 | 85 |
| 2021 Q1 | 0 | 69 |
| 2021 Q3 | 225 | 2 |
| 2021 Q4 | 19 | 2 |

**157 of 161 positives are from Sept 2020 to Mar 2021, and all 244 negatives are from Jul to Oct 2021; no quarter has 20 or more images of both classes.** A model can separate the classes by study period (scanner calibration, software or detector changes, patient population), so this set is again confounded, now by time instead of scanner. Other imbalances in the same selection: view AP 134 / PA 27 for positives against AP 158 / PA 86 for negatives; Optima XR220 122 / XR646 39 for positives against XR220 106 / XR646 138 for negatives; inverted images 9.3% of positives vs 2.9% of negatives; age in the header for only 79 of 405 images; sex F/M 75/86 (positive) and 136/108 (negative).

Also: 346 of 1,852 readable rows were dropped because the file name has no `subject/session/...` folder pattern; their names have not been seen, and dropping them could bias the selection.

What the earlier counts imply: the last negative piece holds many GE negatives (1,068), but only 244 of them fall inside the positive window and none of those are from Oct 2020 to Mar 2021. GE negatives from the winter of 2020-21 therefore either live in other pieces or do not exist.

Options (nothing is approved yet):
1. Use `plan_next_download.py` (below) to estimate, without downloading, which pieces hold GE-table negatives from Oct 2020 to Mar 2021, then download only that piece.
2. Run the builder with `--scanner Agfa` (dry run) to see whether Agfa has a time overlap; the pieces on disk hold only 48 Agfa negatives, so this is likely too small.
3. If no time-matched GE negatives exist in the collection, report the time confound as another limitation and keep the project as a shortcut audit (the GE-only set may then only be used with explicit time-matching caveats).

### 7.27 `plan_next_download.py` (written Dec 7, 11:35 IST)

Reads the zip central directory of the two last pieces (whole-archive file list with positions), fits study date against session number from the headers already read (prints the Spearman correlation and the fit error first, and refuses to predict if the correlation is below 0.8), and prints the number of files per piece and predicted quarter, for all files and for files in the authors' negative table (a GE proxy). It also prints example names of files that do not match the usual `subject/session/series/DICOM` path (the odd names). Tested on synthetic archives only (correlated sessions and dates); files whose session number is outside the range covered by the downloaded piece are clamped to its ends, so predictions for the first two pieces are least reliable exactly where the on-disk sessions end. It writes nothing.

### 7.28 Decisions Log additions

- **2026-12-07 (11:35)** GE-only dry run shows near-complete time separation between classes (positives Oct 2020 to Mar 2021, negatives Jul to Oct 2021). Training on this set is stopped. Next: run `plan_next_download.py` to locate time-matched GE negatives and see the odd-named files; Agfa dry run as a cheap cross-check.

### 7.29 Hypothesis from the user (Dec 7, 11:22 IST): the same people are positive first and negative later

The time separation in 7.26 (positives Oct 2020 to Mar 2021, negatives Jul to Oct 2021) may be explained by patients who tested positive and later tested negative. This also corrects a misreading of the user's earlier question ("take small number of images from the same person"), which meant the same people in both classes. If true, a within-patient before/after design is possible: age, sex and anatomy match by construction, and the scanner may too. It does not remove a time effect (positives are always earlier than their own negatives), but it removes between-patient differences.

Why it is not yet established: the positive and negative archives may use independent subject numbering, and many numbers would coincide by chance (the Tables hold 657 positive and 1,135 negative subjects; if both are numbered over about 1 to 2,200, roughly 340 coincidences are expected with no real identity link).

Test written: `src/eda/check_same_patients.py` (tested on synthetic data in both scenarios: same people gives sex agreement 1.00 and positives earlier in 100% of pairs; unrelated numbering gives sex agreement 0.54 and random date order). It prints: subject numbers in both Tables against the chance expectation; for numbers present in both inventories on disk: sex agreement (about 1.00 if the same people, about 0.50 if not), date order and gap, age consistency with the date gap, and how many pairs are GE on both sides.

Decision rule: sex agreement near 1.00 and positives earlier for most pairs means the numbers identify the same person. Anything near 0.5 means the numbers are not an identity link and the hypothesis fails for these pieces.

On "dropping columns": removing age from a metadata model removes the age shortcut but leaves sex alone, which carries almost no signal, so a metadata-only model becomes uninformative; scanner, date, view and polarity are not columns of the image and cannot be dropped, only controlled by selection or matching (as the builder does).

### 7.30 Decisions Log additions

- **2026-12-07 (11:40)** User's before/after patient hypothesis recorded and a test written. Next: run `check_same_patients.py`; if numbers identify the same people, rebuild the GE set as matched pairs per patient (positive study, later negative study, same scanner and view) and drop the plan to download blind.

### 7.31 RESULT of `check_same_patients.py` on the real Tables (user paste, Dec 7, 11:30 IST): the before/after hypothesis does not hold for most patients

- Tables: negative 1,135 subjects, positive 657 subjects, **13 subject numbers in both**. If the two numberings were independent over 1 to 2,318, about 322 would coincide by chance. Observing 13 means the two archives use **one shared subject-ID space in which almost every person appears in a single class** (an identity link exists, so the numbers are not independent labels), and very few people are both positive and negative in these tables.
- On disk (last pieces of each archive): 0 subject numbers appear in both inventories, so the sex, age and date-order checks could not be run.
- Consequences: the mid-2021 GE negatives and the Oct 2020 to Mar 2021 positives are mostly different people. Their time separation is not explained by recovered patients and remains an unmatched confound. A within-patient before/after set would have at most a handful of patients (13 in the Tables; the whole-archive count is still to be checked).
- The Tables are incomplete for negatives (the negative table is the 2,113 GE rows of a 4,230-file archive), so the whole-archive overlap may be larger. `check_same_patients.py` now accepts `--neg-part` and `--pos-part` and counts overlapping subject numbers from the zip file lists of the whole archives (tested on synthetic archives only).

### 7.32 Decisions Log additions

- **2026-12-07 (11:30)** Same-patient hypothesis tested: only 13 shared subject numbers in the Tables against about 322 expected by chance. Matched before/after design is not viable at scale unless the whole-archive count is much larger. Next: run the whole-archive overlap and `plan_next_download.py`.

### 7.33 Same-person test on the WHOLE archives (Dec 7)
Subject numbers from the zip file lists: negative 1,940, positive 560, in both 433; chance expectation if independent over 1..2318 = 469. Observed is at or below chance, so the two classes use one shared numbering space and a subject number does NOT identify the same person across classes. The "positives who later became negative" idea is closed: no before/after set can be built from subject numbers. Remaining open question: whether time-matched GE negatives (winter 2020-21) exist; needs `plan_next_download.py` output. Scripts added this round: `check_same_patients.py` (with `--neg-part/--pos-part`), `plan_next_download.py`, `build_ge_only_set.py`, `probe_xnat_part.py`, `summarize_xnat_inventory.py`, `check_figshare_tables.py` (all in `src/eda/`).

### 7.34 plan_next_download.py on the real archives (Dec 7)
Session number does NOT track study date: Spearman rho = 0.084 (negative, 921 files) and -0.043 (positive, 585 files). No date prediction is possible for pieces 1 and 2 from file names, so the only way to learn their dates is to download a piece and read headers. Also found: 475 negative and 391 positive files have names outside the Tables pattern (prefix `XNAT/`, 7-8 digit session folders, e.g. `XNAT/000015/0000420/1/DICOM/...`); these are probably the files the Tables omit. Next step: download NEGATIVE .zip.002 only (about 4.9 GB), probe it with `probe_xnat_part.py --parts .002 .003`, and look at GE negatives per quarter. Positives needed: only the Oct 2020-Mar 2021 GE ones already on disk in .003.

### 7.35 NPY Processed opened (Dec 7, evening)
Downloaded both NPY zips (neg 5.14 GB, pos 6.19 GB, in data/raw). Contents: only .npy files (no csv/json, no age/sex/scanner/date/patient id). Complete arrays, uint16: negative 1,987 images (224 and 600 px), positive 2,604 (224 and 600 px). Seeded train/dev/test arrays per seed at 224 and 600 px; counts vary between seeds (e.g. neg seed2 1409/279/299, seed3 1389/298/300; pos seed2 1828/390/386, seed3 1822/352/430), so the split is probably grouped by patient (inference).
Tables vs NPY: negative table has 2,113 rows (= the paper's GE negatives), projection F = 1,987 = NPY negatives exactly, so NPY negatives = frontal rows of the 2,113-row GE table (blank projection = 126 rows dropped; split counts reconcile: 1496-1409 + 298-279 + 319-299 = 126 for seed 2). Positive table has 3,077 rows (the WHOLE positive archive, not GE-only), projection F 2,617, blank 460, partition NR 3; NPY positives 2,604 (13 fewer than F). So NPY positives are frontal, but whether they are GE-only is UNVERIFIED (positive table includes Agfa rows unless filtered). Next: cross-tab scanner x projection for the positive table using the .003 inventory.

### 7.36 Scanner x table-membership on piece .003 (Dec 7, night)
Header sample (not full counts), rows in the Seed1 table by projection:
- NEGATIVE: Agfa 0 in table (48 not in table); GE 814 F, 61 blank, 193 not in table. -> the negative table (and so the 1,987 NPY negatives) is GE-only.
- POSITIVE: Agfa 152 F, 0 blank, 9 not in table; GE 357 F, 76 blank, 142 not in table. -> the positive table is NOT GE-only; about 30% of sampled frontal positive table rows in this piece are Agfa. NPY positives (2,604, frontal) therefore very likely contain Agfa positives (share in other pieces unknown; the paper has about 300 Agfa positives in all).
Consequence: NPY as shipped is GE negatives vs a GE+Agfa mix of positives, so Agfa is a positive-only cue. To make the NPY positives GE-only, the scanner of every positive row is needed, which needs the positive XNAT .001 and .002 headers AND proof that NPY row order = table rows (F only, in file order). Dates for time matching need the negative .001/.002 as well. Decision: download all four XNAT pieces; meanwhile run an NPY baseline only with this caveat.

### 7.37 NPY row order verified against the Tables (Dec 7, night)
`verify_npy_order.py` (pixel correlation of DICOM vs NPY rows, 40 samples each, piece .003):
- NEGATIVE: best match = expected row in 40/40, median correlation 0.996 (min 0.912). NPY negative row k = k-th frontal row (projection F) of SES_Negative_info_Seed1.csv. Every NPY negative image can therefore be tied to a DICOM path, scanner and date. Negatives are already GE-only (§7.36).
- POSITIVE: 0/40 at the expected row, but the offset is -13 in 32 of 40, -12 in 2, -4 in 3 (plus 3 outliers, probably near-duplicate images). Reading: NPY positives = the 2,617 frontal table rows with 13 rows removed, in file order; the sampled rows lie after all 13 removals. The 13 dropped rows are unknown; with DICOM pixels for every positive row (positive .001/.002 needed) they can be located exactly. Until then the mapping is exact only for rows after the last dropped row.
Decision (user): train on GE only. Negatives: done. Positives: need the scanner of every row, so positive XNAT .001 and .002 must be downloaded; negative .001/.002 only for study dates (time matching).