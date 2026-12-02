# Data and Evaluation

## Dataset Layout

Set `ISTAD_DATA_ROOT` to the parent of the four dataset directories.
Obtain the data from the original providers under their access terms. Do not
commit data or checkpoints.

| Directory | Prepared inputs | Provider |
| --- | --- | --- |
| `EXATHLON/` | `Exathlon_train.npy`, `Exathlon_test.npy`, `Exathlon_test_label.npy` | [Exathlon](https://github.com/exathlonbenchmark/exathlon) |
| `PSM/` | `train.csv`, `test.csv`, `test_label.csv` | [eBay RANSynCoders](https://github.com/eBay/RANSynCoders/tree/main/data) |
| `SMD/` | `SMD_train.npy`, `SMD_test.npy`, `SMD_test_label.npy` | [OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly/tree/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/ServerMachineDataset) |
| `SWAT/` | `swat_train2.csv`, `swat2.csv` | [iTrust, SUTD](https://www.sutd.edu.sg/itrust/request-for-datasets/) |

Arrays are time by variable, with one binary label per test timestamp. The
PSM loader drops the first CSV column as an index. The prepared SWaT test CSV
has a binary label in the last column. EXATHLON uses the prepared 19-channel
view. Raw provider exports are not necessarily drop-in inputs for EXATHLON
or SWaT; those preprocessing pipelines are not distributed here.

## Prepare SMD

Use the pinned OmniAnomaly source above to build inputs whose concatenation
matches the model's 28 machine boundaries. Do not substitute older
pre-concatenated arrays.

```bash
python analysis/r1/prepare_smd.py /path/to/ServerMachineDataset "$ISTAD_DATA_ROOT"
bash scripts/run.sh SMD cpu 87 train
```

The script verifies the three output checksums before creating `SMD/`.
If the directory already exists, it stops without overwriting it. Use seeds
87, 90, and 98 for the three reported runs; checkpoints must correspond to
the corrected input order.

## Evaluate Point Scores

The runner saves `point_scores_innovation_hgat_rank_tiebreak.npz` in each run's
score directory. To evaluate an existing export at its saved POT operating
point, pass the matching `pot_threshold` value from the
[per-seed CSV](per_seed_protocol_metrics.csv):

```bash
python analysis/r1/evaluate_scores.py SMD /path/to/point_scores.npz \
  --threshold 4.664280537342902
```

The example threshold belongs to the reported SMD seed-87 output. For new
scores, fit a new threshold with `--spot-file`. The SPOT implementation used
for the paper is available separately in [TranAD](https://github.com/imperial-qore/TranAD/blob/7ffb98d0c18189cc3d9ab732b4cb0278200a0af0/src/spot.py).
Install `requirements-pot.txt` and point `--spot-file` at a trusted local copy.
The threshold fit does not read the test labels. The literature-compatibility
protocol uses the unlabeled test-score stream and is not an online setting.

The evaluator reports ranking metrics, raw point F1, overlap-based event F1
and point-adjusted F1 separately. `--arm anchor` uses the residual-only score;
when replaying it use its own saved threshold or fit it with SPOT.
`--oracle` additionally computes Best-F1+PA using test labels. Best raw F1
also uses test labels. Neither oracle is a deployable threshold.

Only the main ISTAD training and scoring pipeline, metric definitions, and
aggregate results are distributed here. The repository does not include
raw data, training checkpoints, or a one-command reproduction of every
external baseline and sensitivity experiment.
