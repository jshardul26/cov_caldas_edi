# PROJECT MASTER TRACKER — Multimodal Healthcare Deep Learning Project

**Purpose of this file:** this is the single source of truth for the project. Re-upload it (and the other numbered files) at the start of any new chat/session — with any AI or teammate — to resume exactly where work left off. Update the checkboxes and the "Decisions Log" every time a phase finishes, and nothing else needs to be re-explained.

**Team:** 4 students, 3rd year AI/ML · **Deadline:** ~60% by Monday, Sept 28, 2026 · **Today:** Sat Sept 26, 2026 · **Hardware:** 1× RTX 4050 laptop GPU

---

## 0. STATUS AT A GLANCE

| # | Phase | Owner (see §5) | Status | File |
|---|-------|-----------------|--------|------|
| 0 | Dataset & literature research, project freeze | All / Member 4 | 🟡 AWAITING YOUR DECISION | `01_RESEARCH_dataset_literature.md` |
| 1 | Dataset acquisition + verification script | Member 1 | ⬜ Not started | `phase1/` |
| 2 | Data audit + leakage-safe preprocessing | Member 1 | ⬜ Not started | `phase2/` |
| 3 | EDA | Member 1 | ⬜ Not started | `phase3/` |
| 4 | ML baselines (LogReg, RF, XGBoost on metadata) | Member 3 | ⬜ Not started | `phase4/` |
| 5 | Image-only CNN (transfer learning) | Member 2 | ⬜ Not started | `phase5/` |
| 6 | Metadata-only MLP | Member 3 | ⬜ Not started | `phase6/` |
| 7 | Multimodal fusion architecture + training | Member 4 | ⬜ Not started | `phase7/` |
| 8 | Evaluation + ablation + explainability | Members 3 & 4 | ⬜ Not started | `phase8/` |
| 9 | Streamlit app + paper draft | Member 4 + all | ⬜ Not started | `phase9/` |

**Legend:** ⬜ not started · 🟡 in progress / blocked on a decision · 🟢 done

**Monday target:** Phases 0–5 done (six of ten = 60%). Phases 6–9 continue after Monday.

---

## 1. TOTAL SCOPE OF THE PROJECT (nothing here has shrunk from the original brief)

1. Freeze a scientifically defensible disease + dataset pair (not forced onto COVID-19 if the data doesn't support it).
2. Verify datasets first-hand (sample counts, metadata completeness, license, linkage) — no fabricated stats.
3. Literature review with a genuine, non-overclaimed research gap.
4. Leakage-safe, patient-level preprocessing pipeline for images + metadata.
5. EDA with class balance / missingness / patient distribution reporting.
6. ML baselines: Logistic Regression, Random Forest, XGBoost on metadata.
7. DL: CNN/transfer-learning image branch; MLP metadata branch.
8. Multimodal fusion architecture (image embedding + metadata embedding → fusion → prediction).
9. Ablation study: image-only vs metadata-only vs fused.
10. Full evaluation suite: ROC-AUC, PR-AUC, F1, recall, specificity, precision, confusion matrix, calibration.
11. Explainability: Grad-CAM (image branch), SHAP (metadata branch).
12. External/cross-dataset validation where feasible.
13. Reproducibility: seeds, saved checkpoints, config files, requirements.txt, no hardcoded local paths.
14. Streamlit demo app (upload image + metadata → prediction + probability + Grad-CAM + SHAP), with a visible "not a clinical diagnostic tool" disclaimer.
15. Research paper draft mapped to the 20-section structure (abstract → references).
16. Four clearly divided team roles with shared/overlapping checkpoints so the team doesn't fracture into 4 disconnected projects.

## 2. DONE SO FAR

- [x] Audited the originally proposed dataset (`ieee8023/covid-chestxray-dataset`) and confirmed it is too small/sparse for a defensible primary dataset (see file 01).
- [x] Searched and verified 5 real dataset candidates against 15 feasibility criteria (see file 01) — no fabricated numbers, every stat has a source.
- [x] Verified literature (7 directly relevant, source-checked papers) and drafted a defensible (non-"novel") research gap (see file 01).
- [x] Drafted disease/dataset recommendation, experimental plan, Monday roadmap, 4-person role split, and architecture diagram (see file 01).

## 3. REMAINING WORK (nothing has been coded yet)

- [ ] **You confirm the dataset/disease pivot** (see the question at the end of this chat turn / file 01 §Recommendation) — this is the one blocking decision. Everything below depends on it.
- [ ] Phase 1 → Phase 9 as listed in the status table above — zero code has been generated yet. Implementation starts the moment the dataset is confirmed.

## 4. DECISIONS LOG

*(Append one line per decision, dated, so nobody has to re-derive "why did we pick X" later.)*

- **2026-09-26** — Original direction (COVID-19 severity via `ieee8023/covid-chestxray-dataset`) audited and found too small/sparse (see file 01 for full evidence) → pivot proposed, awaiting confirmation.

## 5. TEAM ROLES (fixed regardless of final dataset choice)

| Member | Primary phases | Responsibilities |
|---|---|---|
| **1 — Data Engineering & Clinical Analysis** | 1, 2, 3 | Dataset download & integrity checks, cleaning, target construction, EDA, leakage audit, patient-level split |
| **2 — Computer Vision / DL** | 5 | Image preprocessing, CNN/transfer learning, augmentation, Grad-CAM |
| **3 — ML + Metadata DL** | 4, 6, 8 | LogReg/RF/XGBoost, metadata MLP, metrics suite, SHAP |
| **4 — Multimodal Fusion + Research** | 7, 8, 9 | Fusion architecture, training loop, ablation, external validation, literature/methodology/results writing |

**Shared checkpoints (whole team, so this doesn't split into 4 solo projects):**
- End of Phase 2: everyone reviews the frozen train/val/test patient split before any modeling starts (a split changed later invalidates all downstream results).
- End of Phase 5 & 6: Members 2 and 3 hand their trained embeddings/checkpoints to Member 4 for Phase 7 — agree on embedding dimension and a shared `checkpoints/` naming convention *before* either starts training.
- End of Phase 8: whole team reviews metrics together before anything goes in the paper draft.

## 6. HOW TO RESUME IN A NEW CONVERSATION

1. Upload this file plus `01_RESEARCH_dataset_literature.md` (and any `phaseN/` code/report files that exist by then).
2. Say: "Resume this project — see 00_PROJECT_MASTER.md for status, continue from the first ⬜/🟡 phase."
3. Nothing else needs to be retyped — the assistant will pick up from the Decisions Log and status table.
