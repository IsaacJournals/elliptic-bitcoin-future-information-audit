# Future information in the Elliptic Bitcoin data

Code, a Colab notebook, and result tables for the article

> Future information in the Elliptic Bitcoin data and its effect on graph models and tree ensembles for illicit transaction detection

On 9 December 2026 the owner of the Elliptic data stated that 108 of the 165 input columns use information from after the transaction. This study trains tree ensembles, a perceptron, GraphSAGE, and a compact graph transformer with and without these columns, and opens the steps of the transformer pipeline to later data one at a time.

## Contents

| Path | Content |
|---|---|
| `src/elliptic_future_information.py` | complete run: data, models, 350 jobs, metrics, comparisons |
| `notebooks/elliptic_future_information.ipynb` | the same code as a Colab notebook |
| `results/tables/` | result tables of the run |
| `results/config/` | settings and software versions |
| `results/data_audit/` | counts of the data that were used |
| `docs/TABLE_MAP.md` | which file holds which table of the article, and the meaning of the codes |

## Data

The Elliptic data are **not** included. They are released under CC BY-NC-ND 4.0 by their owner: <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>. The script downloads them from Kaggle, or from the PyTorch Geometric mirror when Kaggle is not available. Files with one row per transaction (predictions) are not included either.

## Run

```
pip install -r requirements.txt
python src/elliptic_future_information.py
```

- A GPU is needed for the graph transformers. The run used one Tesla T4 and took about 16.5 hours.
- Output goes to `./elliptic_output`; set `ELLIPTIC_OUT` to change it. Finished jobs are skipped on a restart.
- `ELLIPTIC_DUMMY=1` runs everything on synthetic data with tiny models in a few minutes. It tests the code and gives no result.

## Notes on reproduction

- The random forest, XGBoost, and the perceptron gave the same scores when the cells were run twice. The graph models vary a little between runs, because some GPU operations are not deterministic (`agreement_with_earlier_version.csv`).
- The published script is a cleaned form of the one that was run. Working notes, unused run modes, private storage paths, and a check of the link direction that needed a second dataset (Elliptic++) were removed. Both scripts were run on the same synthetic data, and all eight result tables they share were identical.
- `added_comparisons.csv` and `alerts_pooled.csv` were computed from the saved tables after the run.

## Licence

Code: MIT. The data keep the licence of their owner.
