# reports/

Reports in Spanish, one folder per experiment or analysis. Most folders have a README with the
commands that rebuild their PDF from `results/`; `experiment_1/` has `build_pdf.py` and `numbers.md` instead. A report says whether a human reviewed it; the text
inside each folder states that, so check there before relying on a number.

| Folder | What it holds | Relation to the paper |
|---|---|---|
| `experiment_1/` | Report of the comparison experiment, checkpoints 0 to 3 (`experimento-1-resultados.pdf`), with `numbers.md` (each table and figure with its source file) and `check_numbers.py`. | Not cited by path. The paper reads its numbers from `results/` through `paper-acl/analysis/`. |
| `experiment_2_nemotron/` | Nemotron-Labs-Diffusion-3B. `checkpoint_1/` is experiment A (five decoders on MGSM and FLORES+, Spanish and English). `checkpoint_2/` is experiment B (AR and PARD on MGSM in nine more languages). `training_data/` is a language census of Nemotron-CC-v2 against MGSM scores. | `checkpoint_2/report-refs/T1_scores.csv` is read by `paper-acl/analysis/numbers_nemotron.py`. |
| `experiment_3_ft_es/` | Spanish LoRA fine-tune of Nemotron-Labs-Diffusion-3B. `checkpoint_1/`, `checkpoint_2/` (E5, FLORES+ en to es) and `speed_options/`. There is no `checkpoint_3/` folder; the threshold sweep is in `results/ft-es/checkpoint-3/`. | The threshold sweep is read from `results/ft-es/checkpoint-3/` and `results/ft-es-c3-tau/` (`paper-acl/README.md`). |
| `checkpoint_4/` | Checkpoint 4 of the comparison experiment: a short critical reading (8 pages) and the full analysis, question by question. | Numbers come from `results/comparison-final/checkpoint-4/` and `checkpoint-3/tables/`. |
| `paper_gaps/` | Report of the paper-gap runs H2, H3 and H4 (`huecos-paper-resultados.pdf`), with raw results and figures. | Numbers come from `results/paper-gaps/` and `results/ft-es/checkpoint-3/`. |

The paper's Nemotron registry reads its CSV by path, so do not move `report-refs/` without
updating `paper-acl/analysis/numbers_nemotron.py`.
