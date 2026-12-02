"""Evaluate an ISTAD point-score export under the paper's metric definitions."""

import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/ISTAD"))
from utils.event_metrics import event_overlap_metrics
from utils.tools import adjustment, bf_search_adaptive, calc_point2point

POT_SETTINGS = {"EXATHLON": (0.99, 1.0), "PSM": (0.98, 0.9),
                "SMD": (0.988, 1.0), "SWAT": (0.9999, 1.2)}


def scores(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty one-dimensional score array.")
    if np.any((x < 0) | (x > 1)):
        raise ValueError("Expected calibrated ISTAD scores between zero and one.")
    return x


def pot_scale(x):
    return -np.log1p(-np.clip(x, 0.0, 1.0 - np.finfo(np.float32).eps))


def fit_pot(dataset, train, test, spot_file):
    spec = importlib.util.spec_from_file_location("external_spot", spot_file)
    if spec is None or spec.loader is None:
        raise ValueError("Provide a local .py file containing the SPOT implementation.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    level, multiplier = POT_SETTINGS[dataset]
    for _ in range(1000):
        try:
            detector = module.SPOT(1e-5)
            detector.fit(train, test)
            detector.initialize(level=level, min_extrema=False, verbose=False)
            result = detector.run(dynamic=False)
            threshold = float(np.mean(result["thresholds"]) * multiplier)
            if np.isfinite(threshold):
                return 1.04 * threshold, threshold, level
        except (ValueError, RuntimeError, FloatingPointError, IndexError):
            pass
        level *= 0.999
    raise RuntimeError("SPOT did not produce a finite threshold.")


def evaluate(dataset, score_file, threshold, spot_file=None, oracle=False, arm="istad"):
    key = "score" if arm == "istad" else "innovation_score"
    with np.load(score_file, allow_pickle=False) as data:
        s = scores(data[key])
        labels = np.asarray(data["label"]).reshape(-1)
        entities = data["entity_id"].reshape(-1) if "entity_id" in data.files else None
        train = scores(data["train_" + key]) if spot_file else None

    if len(labels) != len(s) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Scores and labels must align, with both binary classes present.")
    if dataset == "SMD" and entities is None:
        raise ValueError("SMD scores must include entity_id so matching stays within machines.")
    if entities is not None and len(entities) != len(s):
        raise ValueError("Scores and entity_id must align.")
    labels = labels.astype(np.int8, copy=False)
    tail = pot_scale(s)
    pot = {}
    if spot_file:
        with contextlib.redirect_stdout(sys.stderr):
            threshold, raw, level = fit_pot(dataset, pot_scale(train), tail, spot_file)
        pot.update(pre_1p04_pot_threshold=raw, effective_level=level)
    if not np.isfinite(threshold):
        raise ValueError("The POT-scale threshold must be finite.")

    prediction = (tail > threshold).astype(np.int8)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, prediction, average="binary", zero_division=0
    )
    true_pa, pred_pa = adjustment(labels.copy(), prediction.copy(), entity_ids=entities)
    pa_f1, pa_p, pa_r, _, _, pa_fp, _ = calc_point2point(pred_pa, true_pa)
    overlap = event_overlap_metrics(labels, prediction, entities)
    pr, re, _ = precision_recall_curve(labels, s)
    den = pr[:-1] + re[:-1]
    best_raw = np.divide(2 * pr[:-1] * re[:-1], den, where=den > 0,
                         out=np.zeros_like(den)).max()
    result = {
        "dataset": dataset, "arm": arm, "pot_threshold": float(threshold), **pot,
        "roc_auc": float(roc_auc_score(labels, s)),
        "average_precision": float(average_precision_score(labels, s)),
        "pot_raw_precision": float(p), "pot_raw_recall": float(r), "pot_raw_f1": float(f1),
        "pot_event_precision": float(overlap["event_precision"]),
        "pot_event_recall": float(overlap["event_recall"]),
        "pot_event_f1": float(overlap["event_f1"]),
        "pot_pa_precision": float(pa_p), "pot_pa_recall": float(pa_r),
        "pot_pa_f1": float(pa_f1), "predicted_positive": int(prediction.sum()),
        "false_alarms_per_1000_points": float(pa_fp * 1000 / len(labels)),
        "best_raw_f1": float(best_raw),
    }
    if oracle:
        best = bf_search_adaptive(
            s, labels, coarse_step_num=200, fine_step_num=500, verbose=False,
            use_adjustment=True, entity_ids=entities,
        )
        result["best_f1_pa"] = float(best["f1"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=POT_SETTINGS)
    parser.add_argument("scores", type=Path, help="point_scores_*.npz from the model runner")
    parser.add_argument("--arm", choices=("istad", "anchor"), default="istad")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--threshold", type=float, help="Saved threshold on the transformed POT scale")
    group.add_argument("--spot-file", type=Path, help="Trusted local implementation of SPOT")
    parser.add_argument("--oracle", action="store_true", help="Also report the test-label Best-F1+PA")
    args = parser.parse_args()
    try:
        result = evaluate(args.dataset, args.scores, args.threshold, args.spot_file, args.oracle, args.arm)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
