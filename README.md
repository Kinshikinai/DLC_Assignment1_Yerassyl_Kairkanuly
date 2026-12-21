# Leakage-free intrusion detection on CIC-IDS2017

Deep Learning in Cybersecurity, Assignment 1, Astana IT University.
Yerassyl Kairkanuly, CS-2411.

Binary detection (`BENIGN` against any attack) with Logistic Regression, HistGradientBoosting and a
residual PyTorch MLP. All models use the same chronological splits without shared sessions.

- Report: [Kairkanuly_Assignment1.pdf](Kairkanuly_Assignment1.pdf)
- Notebook with code and results: [Assignment1_DLC.ipynb](Assignment1_DLC.ipynb)

## Results

Mean ± standard deviation over seeds 42, 1024 and 2026. Logistic Regression is deterministic.
Thresholds were chosen on Validation.

| | Logistic Regression | HistGradientBoosting | Residual MLP |
|---|---|---|---|
| Test PR-AUC | 0.541 | 0.990 ± <0.001 | 0.988 ± 0.001 |
| Test recall | 0.563 | 0.869 ± 0.116 | 0.838 ± 0.111 |
| Test FPR, % | 0.572 | 0.016 ± 0.012 | 0.028 ± 0.039 |
| Friday recall (unseen attack types) | 0.625 | 0.550 ± 0.058 | 0.203 ± 0.100 |
| Friday FPR, % | 1.598 | 0.014 ± 0.009 | 0.034 ± 0.034 |
| Training time, s (6 CPU threads) | 3.2 | 10.2 | 94.7 |

## Setup

Python 3.12 is needed. The reported run used a computer with 32 GB of RAM and no GPU acceleration.

```
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests
```

The tests and the notebook work without the dataset, because the notebook reads the saved
files in `results/` and `figures/`.

## Data

The dataset is not in the repository. To repeat the experiments, download `GeneratedLabelledFlows.zip`
(271 MB) from https://huggingface.co/datasets/bencorn/CICIDS2017 (folder `csvs/`) and unzip the eight CSV
files into `data/csv`. This is a mirror; the dataset itself comes from the Canadian Institute for
Cybersecurity, https://www.unb.ca/cic/datasets/ids-2017.html

SHA-256: `7BDBEF286F8893F31C6DB12105FA097FA5C2DCC6733179037A08129D150EA27A`

## Repeating the experiments

```
python src/load.py data/csv data/cache
python src/split.py data/cache results
python src/tune.py lr  data/cache results 2 1
python src/tune.py hgb data/cache results 2 2
python src/tune.py mlp data/cache results 3 2
python src/final.py data/cache results
python src/ablation.py data/cache results
python src/analysis.py data/cache results figures
python src/cases.py data/cache results
python src/counterfactual.py data/cache results
python src/arch_ablation.py data/cache results 3 2
```

The last two numbers of `tune.py` and `arch_ablation.py` are parallel processes and threads per process.
A repeated run of `final.py` with 6 threads gave identical metrics; another thread count or processor can change
the last digits and the epoch chosen by early stopping. Setting `RERUN = True` in the first notebook cell runs the same steps.

## Files

| Path | Content |
|---|---|
| `src/load.py` | reading the raw CSV files, defect counts |
| `src/split.py` | feature audit, split, purging, train-only preprocessing |
| `src/models.py` | MLP, losses, training loop, metrics, threshold rule |
| `src/tune.py` | hyperparameter search on Validation |
| `src/final.py` | final fits with three seeds, timing, shift sets |
| `src/ablation.py` | effect of leakage |
| `src/arch_ablation.py` | effect of the residual connection and the cosine schedule |
| `src/analysis.py`, `src/cases.py`, `src/counterfactual.py` | figures and error analysis |
| `tests/` | checks of the split, threshold, preprocessing and saved results |
| `results/`, `figures/` | numbers and figures used in the report |

## References and AI use

I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and
Intrusion Traffic Characterization", ICISSP 2018.

Generative AI (Claude Code by Anthropic) was used to write the code, run the experiments and draft the
report. See the disclosure section of the report.
