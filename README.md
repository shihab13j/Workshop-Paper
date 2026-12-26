# NormGuard-MAS: revision (v3)

| File | What it is |
|---|---|
| `NormGuard_MAS_v3_Kaggle.ipynb` | **The current single-file Kaggle notebook** (Run All). Writes only to `/kaggle/working/normguard_v3/`. |
| `REVISION_NOTES_v3.md` | What v3 changed for each of the 9 revision priorities, with CPU-validated numbers. |
| `v2_original/` | Your v2 Kaggle run (unchanged) and the v2 notebook source. |
| `v3_cpu_validation/` | Tables/metrics/figures from the full local v3 run (no GPU parts). |
| `v1_original/workshop-paper-2_original_kaggle_run.ipynb` | The original run with its saved outputs, kept unchanged (SHA-256 `ac6b741e…bd962e`). |
| `notebook_src/b*.py` | Notebook sections; `python notebook_src/build.py` rebuilds the `.ipynb` (needs `nbformat`). |
| `REVISION_NOTES.md` | Roadmap item → what the code does → what still needs a human, the GPU run, or a venue check. |

## Run on Kaggle
1. Import `NormGuard_MAS_v2_Kaggle.ipynb`.
2. Settings: **Internet ON**, **Accelerator GPU T4 x2**.
3. Optional: attach your original `normguard_outputs` folder as a dataset, so G1 hashes every original file.
4. Optional: attach reviewer files `normguard_audit_annotations_<rater>.csv`, so the N6 audit is scored.
5. Run All. The live track is time-boxed (`LIVE_TIME_BUDGET_MIN=420`) and checkpointed. Expect up to ~9.5 h on 2×T4, inside Kaggle's 12 h limit.
   If the session dies, attach `normguard_v3/live/checkpoint_*.jsonl` as a dataset and re-run: finished cases are skipped.
   For a quick run, set `RUN_LIVE_AGENTDOJO=False` (about 1 h).

Without a GPU, everything except N2 (live agent) and N3 (7B guard + PI detector) still runs. The gating checklist then
records G3/G6 as not evidenced.
