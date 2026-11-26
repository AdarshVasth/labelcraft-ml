# LabelCraft ML

How many technician labels do you need before a component defect classifier becomes useful? LabelCraft compares two ways to decide what to inspect next: pick the components a model is least sure about, or pick them at random. The demo runs on your laptop and uses generated readings.

## Run the demo

Requires Python 3.11 or newer. Create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -r requirements.txt
python labelcraft.py
python labelcraft.py --budget 34 --batch-size 5 --trials 8 --seed 17 --csv results.csv
python -m unittest -v
```

Each row reports the mean held-out balanced accuracy at the same cumulative label budget, plus the gap in percentage points. Balanced accuracy averages recall for the two classes so that a majority-class prediction does not dominate the score. The optional CSV contains one row per trial, strategy and checkpoint. The command refuses to overwrite an existing CSV.

With the default settings, both strategies start at 73.8%. Random sampling leads at 14 labels (83.5% versus 79.4%). At 64 labels, uncertainty sampling reaches 89.3% and random sampling reaches 88.6%. Those numbers come from 12 reproducible synthetic trials.

## How it works

1. Generate 600 pool examples and 240 separate test examples per trial. The defect label depends on simulated edge roughness, mass error and surface score, with added noise.
2. Give both strategies the same four starter labels, two per class. Fit a pipeline with a standard scaler and [logistic regression](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html) using only the labeled rows.
3. Rank the remaining pool by distance from a 0.5 defect probability for uncertainty sampling, or sample remaining rows uniformly for the baseline. The simulator reveals labels only for the selected rows.
4. Retrain after each batch and compare both models on the same untouched test set at each budget. Record [balanced accuracy](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.balanced_accuracy_score.html).

`labelcraft.py` contains the simulator, acquisition strategies, evaluation loop and command-line interface. `test_labelcraft.py` checks selection, repeatability, budget accounting and CSV export. `sample_components.csv` provides 40 original synthetic examples for inspection. The demo generates its own larger pools, and the sample file can be copied and redistributed without restriction.

## Limitations

This uses Gaussian features and a mostly linear defect rule. The initial set assumes that two labeled examples from each class are already available. Real inspection data can include changing sensors, rare defect types and uncertain expert labels. Uncertainty sampling can focus on noisy or redundant examples, especially in larger batches. The demo summarizes means across seeds and has no claim of statistical significance or industrial performance.

## Learn from it

- Run the demo with batch sizes 1 and 30. Explain how often the model gets to revise its ranking in each case.
- Open the trace CSV and compare both strategies at the same budget for each seed. Explain why a small average gain alone may hide poor outcomes on some trials.
- In an interview, describe why test labels stay outside the acquisition loop and why the random baseline shares the initial labels.
