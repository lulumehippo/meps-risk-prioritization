# Notebooks

`01_eda.ipynb` is the exploratory analysis (loading, special codes, hospitalization, ER and
spending EDA with its 13 charts), with saved outputs. Run it from this
folder; it reads MEPS files from `../data/raw/`.

All modeling, evaluation, SHAP and dashboard exports live in `src/meps_risk/` and run with
`python run_pipeline.py` from the repository root. Notebooks should read results from `outputs/`
rather than re-implementing the models, so every reported number has one source.

`colab_run.ipynb` runs the full pipeline in Google Colab (training, SHAP, LLM notes with free
Ollama models on the T4 GPU, and `outputs/pooled_outputs/`). See the main README.
