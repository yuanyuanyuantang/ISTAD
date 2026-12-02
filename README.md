# ISTAD: Interpretable Spatio-Temporal Anomaly Detection

Code accompanying *ISTAD: Interpretable Spatio-Temporal Anomaly Detection for
Multivariate Time Series via Rank-Preserving Hypergraph Refinement*.

Haoyang Zeng, Gujie Shao, Yuancheng Xia, Yuanxi Fu, Yuming Yang, Xiao Sun,
Rong Tang, Kaiwen Wei, and Jiang Zhong.
Correspondence: [Jiang Zhong](mailto:zhongjiang@cqu.edu.cn).

ISTAD uses one-step ridge-VAR residuals to score variable departures from
normal behavior. Dynamic hypergraph attention provides cross-variable
context. A bounded correction can refine ties but cannot reverse the order
of distinct residual-anchor scores.

![ISTAD architecture: residual evidence, dynamic hypergraph attention, and rank-preserving refinement](assets/istad-framework.png)

## Installation

Use Python 3.11 and PyTorch 2.5.1. For CUDA 12.1 on Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For CPU or another platform, choose the corresponding [PyTorch build](https://pytorch.org/get-started/previous-versions/#v251).

## Run ISTAD

Obtain the datasets from their providers and arrange the prepared inputs as
described in [Data and evaluation](analysis/r1/README.md). From the repository
root:

```bash
export ISTAD_DATA_ROOT=/path/to/datasets
bash scripts/run.sh PSM 0 87 train
bash scripts/run.sh PSM 0 87 eval
```

Arguments are dataset (`EXATHLON`, `PSM`, `SMD`, or `SWAT`), a GPU index
or `cpu`, seed, and mode. By default, weights and point scores go to
`runs/checkpoints/` and `runs/scores/`. Evaluation loads a checkpoint
from the matching training run. Set `ISTAD_CHECKPOINT_ROOT` and
`ISTAD_RESULT_ROOT` to use different output directories.

## Reported Results

Results below average seeds 87, 90, and 98 within each dataset, then average
across datasets. The [per-seed CSV](analysis/r1/per_seed_protocol_metrics.csv)
contains the unrounded measurements.

| ROC-AUC | AP | POT raw point F1 | POT event F1 | POT+PA F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.7538 | 0.3753 | 0.0893 | 0.4910 | 0.9021 |

ISTAD and its residual-only anchor both reach 0.9021 under POT with point
adjustment (PA). Raw point and event results use the same operating points
without PA. POT+PA is reported for literature comparison, not as an online
operating estimate.

## Repository

| Path | Contents |
| --- | --- |
| [`code/ISTAD/`](code/ISTAD) | Model, data loaders, and training and scoring code |
| [`scripts/run.sh`](scripts/run.sh) | Paper configuration for training and evaluation |
| [`analysis/r1/`](analysis/r1) | SMD preparation, metric evaluation, and per-seed results |

Run the model and scoring unit tests with:

```bash
python -m unittest discover -s code/ISTAD/tests
```

## Citation

```bibtex
@misc{zeng2026istad,
  title = {ISTAD: Interpretable Spatio-Temporal Anomaly Detection for Multivariate Time Series via Rank-Preserving Hypergraph Refinement},
  author = {Zeng, Haoyang and Shao, Gujie and Xia, Yuancheng and Fu, Yuanxi and Yang, Yuming and Sun, Xiao and Tang, Rong and Wei, Kaiwen and Zhong, Jiang},
  year = {2026},
  url = {https://github.com/yuanyuanyuantang/ISTAD}
}
```

## License

See [LICENSE](LICENSE). The training and data-loading scaffold builds on
[Time-Series-Library](https://github.com/thuml/Time-Series-Library);
its license is [included](licenses/Time-Series-Library.txt).
Datasets and separately licensed SPOT code are obtained from their providers.
