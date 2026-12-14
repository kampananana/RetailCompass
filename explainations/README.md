# Notebook explanations

This folder explains the notebooks in `../notebooks/` and is spelled
`explainations` to match the requested folder name.

## Explanation files

| Notebook | Guide |
|---|---|
| [Data exploration](../notebooks/data_exploration.ipynb) | [data_exploration.md](data_exploration.md) |
| [Model comparison](../notebooks/model_comparison.ipynb) | [model_comparison.md](model_comparison.md) |
| [Naive](../notebooks/01_naive.ipynb) | [naive.md](naive.md) |
| [Seasonal Naive](../notebooks/02_seasonal_naive.ipynb) | [seasonal_naive.md](seasonal_naive.md) |
| [ARIMA](../notebooks/03_arima.ipynb) | [arima.md](arima.md) |
| [SARIMA](../notebooks/04_sarima.ipynb) | [sarima.md](sarima.md) |
| [Prophet](../notebooks/05_prophet.ipynb) | [prophet.md](prophet.md) |
| [Random Forest](../notebooks/06_random_forest.ipynb) | [random_forest.md](random_forest.md) |
| [Croston SBA](../notebooks/07_croston_sba.ipynb) | [croston_sba.md](croston_sba.md) |
| [Weekly Profile](../notebooks/08_weekly_profile.ipynb) | [weekly_profile.md](weekly_profile.md) |

## How to read the line references

Line numbers refer to lines inside an executable notebook cell, starting at 1.
They do not refer to the serialized `.ipynb` JSON file. The eight individual model
notebooks share their setup, data, split, evaluation, and output cells. The
[shared workflow guide](shared_workflow.md) explains those repeated cells line by
line, including what each imported package contributes; each model guide explains
its unique model cell, package-specific calls, and model-specific limitations. The
two analysis notebooks have their own guides.

The seven general models are Naive, Seasonal Naive, ARIMA, SARIMA, Prophet,
Random Forest, and Croston SBA. Weekly Profile is documented separately as an
additional daily-only model, not as one of the seven general models. Each general
model guide now includes its mathematical or algorithmic definition, the exact
variable names and their notebook locations, and the function's line-by-line flow.
The [model comparison guide](model_comparison.md) summarizes all seven.

For terminology, metric formulas, data assumptions, test-set behavior, warnings,
and common troubleshooting questions, see
[Questions and glossary](questions_and_glossary.md).

## Project documents

The project-level deliverables are in [`../documentation/`](../documentation/):

- [Results report](../documentation/results_report.docx) contains all evaluation
  metrics and individually labeled graphs.
- [Process and model documentation](../documentation/model_process_documentation.docx)
  explains data preparation, model behavior, evaluation, and limitations.
- [Thesis draft](../documentation/thesis_draft.docx) is an editable academic draft
  with placeholders for author and institution details.

