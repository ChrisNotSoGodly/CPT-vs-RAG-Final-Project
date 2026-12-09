# GenAI Model Adaptation — Student Starter

**FINAL PROJECT RUNS: set `QUICK_TEST=False` in BOTH notebooks.** `True` is for debugging only. Both use the real Amazon CSV; full mode evaluates all benchmark cases.

## Provided files

- `01_Fine_Tuning_Student.ipynb`: real CPT/SFT/DPO training according to your previously registered method.
- `02_RAG_Student.ipynb`: TF-IDF and embedding retrieval with the unchanged model.
- `project_utils.py`: shared utilities. Keep this beside both notebooks.
- `data/general_training_pool.csv`: sample instruction-response examples for general-purpose mixing (not a ready CPT natural-text corpus or a DPO preference corpus).
- `data/evaluation_general_100.csv`: held-out benchmark; **do not train on it**.
- `data/example_cpt_prose.csv`: *illustrative* natural prose; not a production training dataset.
- `data/example_dpo_preferences.csv`: *illustrative* preference format; not sufficient real preference-quality evidence.
- `prepare_{cpt,sft,dpo}_examples.py`: optional converters producing compatible JSONL files.
- `PROJECT_GUIDELINES.docx`: assignment, timeline, evaluation, deliverables.

## Add the two real Amazon files to `data/`

`amazon_beauty_reviews.csv` and `amazon_beauty_products.csv` are **not included**; the instructor will supply them. Preserve their original names and format. Both notebooks use real reviews, not synthetic data.

## Use the tested notebook workflow (default)

Set `DRIVE_PROJECT_PATH` in each notebook, select the method you already registered, run `QUICK_TEST=True` just once to debug, then set `QUICK_TEST=False` for the actual experiments. Keep `DATA_SOURCE='starter'` in Notebook 1 to use its tested built-in preparation.

## Use your own prepared training data

Example on a CSV with `prompt,completion` headers:

```bash
python prepare_sft_examples.py --input data/general_training_pool.csv --run B
```

Natural-prose CPT example (not Q&A):

```bash
python prepare_cpt_examples.py --input data/example_cpt_prose.csv --column text --run A
```

DPO with **audited** `prompt,chosen,rejected` data:

```bash
python prepare_dpo_examples.py --input data/my_preferences.csv --run A
```

In Notebook 1, set `DATA_SOURCE='prepared_files'` and `RUN_ID='A'` or `'B'`. The training code then reads `prepared/{method}_{run}_train.jsonl` and `prepared/{method}_{run}_validation.jsonl` directly. Do not use illustrative datasets as final scientific evidence. You are responsible for making larger, suitable datasets, mixing sources in the desired proportions, documenting provenance, and guarding against product/evaluation leakage. Use the same original Qwen checkpoint for A and B.

Notebook 2 does **not** train on these JSONL files; it retrieves raw Amazon reviews. Both notebooks must evaluate on identical held-out questions and use `QUICK_TEST=False` for final results. The starter code is recommended, not mandatory. Vibe coding is encouraged with validation and explanation.


## Mandatory checks before student experiments

- `QUICK_TEST=False` in **both notebooks** for all final results. `True` is only a short debugging run.
- After using a converter, change **Notebook 1** to `DATA_SOURCE='prepared_files'` and verify the loaded filenames and counts. The default `starter` option does **not** use your prepared data.
- For Experiment B, prepare separate `*_B_train.jsonl` and `*_B_validation.jsonl` files and change `RUN_ID='B'`. Train B independently from the original base model.
- Complete at least two documented forgetting-mitigation attempts before choosing the final B design. See the project guideline and the new notebook instruction section.
- Notebook 2's RAG corpus remains the raw Amazon reviews; it does not read CPT/SFT/DPO files.
