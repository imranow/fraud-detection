#!/usr/bin/env python
"""Training script for fraud detection models.

This script runs an honest, leakage-free training pipeline:

- **Temporal split** (default): transactions are ordered by time and split
  train / validation / test, so the test set is strictly "in the future".
- **Threshold + model selection on validation only**: the operating threshold
  and the winning model are chosen using the validation set. The test set is
  evaluated exactly once, for the final unbiased report.
- **Imbalance handling**: either class weights (default) or SMOTE applied to
  the *training fold only* (never to validation/test) via imbalanced-learn.
- **Evaluation under imbalance**: PR-AUC is the headline metric (ROC-AUC is
  inflated at 0.17% prevalence) alongside recall, precision and a cost metric.
- **Experiment tracking**: params, metrics and the model are logged to MLflow.
- **Self-contained artifact**: the fitted feature engineer, the chosen
  threshold and the held-out metrics are bundled with the model so serving is
  reproducible and free of train/serve skew.

Usage:
    python scripts/train.py --model random_forest
    python scripts/train.py --model all --resampling smote
    python scripts/train.py --split-strategy random   # for ablation only
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fraud_detection.data import FraudDataLoader
from fraud_detection.evaluation import FraudEvaluator
from fraud_detection.features import FeatureEngineer, FeatureSelector
from fraud_detection.models import get_trainer
from fraud_detection.utils import mlflow_config as mlf
from fraud_detection.utils.logging import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train fraud detection models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="random_forest",
        choices=["random_forest", "gradient_boosting", "logistic_regression", "all"],
        help="Model type to train",
    )
    parser.add_argument(
        "--data-path", type=Path, default=None, help="Path to the data file"
    )
    parser.add_argument(
        "--split-strategy",
        type=str,
        default="temporal",
        choices=["temporal", "random"],
        help="Temporal split is the honest default; random is for ablation only",
    )
    parser.add_argument(
        "--val-size", type=float, default=0.15, help="Validation set proportion"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.15, help="Test set proportion"
    )
    parser.add_argument(
        "--resampling",
        type=str,
        default="class_weight",
        choices=["class_weight", "smote", "none"],
        help="Imbalance handling (SMOTE is applied to the training fold only)",
    )
    parser.add_argument(
        "--threshold-metric",
        type=str,
        default="f2",
        choices=["f1", "f2", "recall", "cost"],
        help="Metric used to pick the decision threshold on the validation set",
    )
    parser.add_argument("--feature-engineering", action="store_true", default=True)
    parser.add_argument("--select-features", action="store_true", default=False)
    parser.add_argument("--n-features", type=int, default=50)
    parser.add_argument("--save-model", action="store_true", default=True)
    parser.add_argument(
        "--model-out",
        type=Path,
        default=None,
        help="Stable output path for the model artifact (used by the DVC "
        "pipeline for a deterministic output; defaults to a timestamped file)",
    )
    parser.add_argument(
        "--no-mlflow", action="store_true", default=False, help="Disable MLflow logging"
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _resample(
    X_train: pd.DataFrame, y_train: pd.Series, method: str, random_state: int
):
    """Apply imbalance resampling to the TRAINING fold only.

    SMOTE/over/under-sampling must never see validation or test rows, otherwise
    synthetic neighbours leak across the split boundary.
    """
    if method != "smote":
        return X_train, y_train
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        logger.warning("imbalanced-learn not installed; falling back to class weights")
        return X_train, y_train

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(
        f"SMOTE: {len(X_train):,} -> {len(X_res):,} train rows "
        f"({y_train.sum():,} -> {int(y_res.sum()):,} fraud)"
    )
    return X_res, y_res


def train_single_model(
    model_type: str,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    resampling: str,
    threshold_metric: str,
    random_state: int,
) -> Dict:
    """Train one model and select its threshold on the validation set."""
    logger.info(f"\n{'='*60}\nTraining {model_type.upper()}\n{'='*60}")

    # SMOTE replaces class weighting; using both double-corrects the imbalance.
    X_tr, y_tr = _resample(X_train, y_train, resampling, random_state)
    trainer_kwargs = {}
    if resampling != "class_weight":
        trainer_kwargs["class_weight"] = None

    trainer = get_trainer(model_type, random_state=random_state, **trainer_kwargs)
    trainer.fit(X_tr, y_tr)

    # Threshold is chosen on VALIDATION, never on test.
    val_proba = trainer.predict_proba(X_val)[:, 1]
    evaluator = FraudEvaluator()
    optimal_thresh, _ = evaluator.find_optimal_threshold(
        y_val.values, val_proba, metric=threshold_metric
    )
    val_result = evaluator.evaluate(y_val.values, val_proba, threshold=optimal_thresh)
    logger.info(f"Validation (threshold={optimal_thresh:.3f} by {threshold_metric}):")
    logger.info(
        f"  PR-AUC={val_result.pr_auc:.4f}  ROC-AUC={val_result.roc_auc:.4f}  "
        f"Recall={val_result.recall:.4f}  Precision={val_result.precision:.4f}"
    )

    return {
        "model_type": model_type,
        "trainer": trainer,
        "threshold": optimal_thresh,
        "val_result": val_result,
    }


def main():
    """Main training function."""
    args = parse_args()
    logger.info("Starting fraud detection training pipeline")
    logger.info(f"Arguments: {vars(args)}")

    # ---- Load + split (honest 3-way, temporal by default) -------------------
    loader = FraudDataLoader(data_path=args.data_path, random_state=args.random_state)
    X_train, X_val, X_test, y_train, y_val, y_test = loader.get_train_val_test_split(
        val_size=args.val_size,
        test_size=args.test_size,
        temporal=(args.split_strategy == "temporal"),
        scale_features=False,  # FeatureEngineer scales engineered features (train-fit)
    )

    # ---- Feature engineering (fit on TRAIN only) ----------------------------
    feature_engineer: Optional[FeatureEngineer] = None
    if args.feature_engineering:
        logger.info("\n" + "=" * 60 + "\nFEATURE ENGINEERING\n" + "=" * 60)
        feature_engineer = FeatureEngineer()
        feature_engineer.fit(X_train, y_train)
        X_train = feature_engineer.transform(X_train)
        X_val = feature_engineer.transform(X_val)
        X_test = feature_engineer.transform(X_test)
        logger.info(f"Features after engineering: {X_train.shape[1]}")

    selector: Optional[FeatureSelector] = None
    if args.select_features:
        logger.info("\n" + "=" * 60 + "\nFEATURE SELECTION\n" + "=" * 60)
        selector = FeatureSelector(method="importance", n_features=args.n_features)
        X_train = selector.fit_transform(X_train, y_train)
        X_val = selector.transform(X_val)
        X_test = selector.transform(X_test)
        logger.info(f"Features after selection: {X_train.shape[1]}")

    models_to_train = (
        [args.model]
        if args.model != "all"
        else ["random_forest", "gradient_boosting", "logistic_regression"]
    )

    # ---- Train all candidates; select the winner on VALIDATION --------------
    candidates: List[Dict] = []
    for model_type in models_to_train:
        try:
            candidates.append(
                train_single_model(
                    model_type,
                    X_train,
                    X_val,
                    y_train,
                    y_val,
                    resampling=args.resampling,
                    threshold_metric=args.threshold_metric,
                    random_state=args.random_state,
                )
            )
        except Exception as e:  # noqa: BLE001 - keep training the rest
            logger.error(f"Failed to train {model_type}: {e}")

    if not candidates:
        logger.error("No models trained successfully.")
        return []

    candidates.sort(key=lambda c: c["val_result"].pr_auc, reverse=True)
    if len(candidates) > 1:
        logger.info(
            "\n" + "=" * 60 + "\nVALIDATION COMPARISON (model selection)\n" + "=" * 60
        )
        table = pd.DataFrame(
            [
                {
                    "Model": c["model_type"],
                    "Val PR-AUC": round(c["val_result"].pr_auc, 4),
                    "Val ROC-AUC": round(c["val_result"].roc_auc, 4),
                    "Val Recall": round(c["val_result"].recall, 4),
                    "Val Precision": round(c["val_result"].precision, 4),
                    "Threshold": round(c["threshold"], 3),
                }
                for c in candidates
            ]
        )
        print("\n" + table.to_string(index=False))

    best = candidates[0]
    logger.info(f"\n🏆 Selected on validation PR-AUC: {best['model_type']}")

    # ---- Final, ONE-TIME evaluation on the held-out TEST set ----------------
    logger.info(
        "\n" + "=" * 60 + "\nHELD-OUT TEST EVALUATION (reported once)\n" + "=" * 60
    )
    trainer = best["trainer"]
    threshold = best["threshold"]
    test_proba = trainer.predict_proba(X_test)[:, 1]
    evaluator = FraudEvaluator()
    test_result = evaluator.evaluate(y_test.values, test_proba, threshold=threshold)
    print(test_result)

    importance = trainer.get_feature_importance()
    if importance is not None:
        logger.info("\nTop 10 feature importances:")
        for feat, imp in importance.head(10).items():
            logger.info(f"  {feat}: {imp:.4f}")

    eval_metrics = {
        **test_result.to_dict(),
        "split_strategy": args.split_strategy,
        "resampling": args.resampling,
        "n_features": int(X_train.shape[1]),
        "model_type": best["model_type"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    # ---- MLflow tracking ----------------------------------------------------
    if not args.no_mlflow:
        mlf.setup_mlflow()
        with mlf.start_run(run_name=f"{best['model_type']}_{args.split_strategy}"):
            mlf.log_params(
                {
                    "model_type": best["model_type"],
                    "split_strategy": args.split_strategy,
                    "resampling": args.resampling,
                    "threshold_metric": args.threshold_metric,
                    "threshold": round(threshold, 4),
                    "n_features": int(X_train.shape[1]),
                    "val_size": args.val_size,
                    "test_size": args.test_size,
                    "random_state": args.random_state,
                    **{f"hp_{k}": v for k, v in trainer.get_params().items()},
                }
            )
            mlf.log_metrics(
                {
                    f"test_{k}": v
                    for k, v in test_result.to_dict().items()
                    if isinstance(v, (int, float))
                }
            )
            mlf.log_metrics(
                {
                    "val_pr_auc": best["val_result"].pr_auc,
                    "val_roc_auc": best["val_result"].roc_auc,
                }
            )
            mlf.log_model(
                trainer.model,
                artifact_path="model",
                registered_model_name="fraud-detection",
            )
        logger.info("Logged run to MLflow")

    # ---- Persist the self-contained artifact + metrics JSON -----------------
    if args.save_model:
        # --model-out gives a stable, deterministic path (used by `dvc repro`);
        # otherwise the trainer writes a timestamped file under models/.
        if args.model_out is not None:
            args.model_out.parent.mkdir(parents=True, exist_ok=True)
            trainer.model_dir = args.model_out.parent
            model_path = trainer.save(
                filename=args.model_out.name,
                feature_engineer=feature_engineer,
                threshold=threshold,
                eval_metrics=eval_metrics,
            )
        else:
            model_path = trainer.save(
                feature_engineer=feature_engineer,
                threshold=threshold,
                eval_metrics=eval_metrics,
            )
        # Per-run metrics sidecar next to the model.
        metrics_path = Path(model_path).with_suffix(".json")
        with open(metrics_path, "w") as f:
            json.dump(
                {"metrics": eval_metrics, "model_path": str(model_path)}, f, indent=2
            )
        logger.info(f"Saved model artifact: {model_path}")
        logger.info(f"Saved metrics: {metrics_path}")

        # Stable metrics file for the DVC pipeline (`dvc metrics show`/diff).
        reports_dir = Path(__file__).parent.parent / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        scalar_metrics = {
            k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))
        }
        with open(reports_dir / "metrics.json", "w") as f:
            json.dump(scalar_metrics, f, indent=2)

    logger.info("\n✅ Training complete!")
    return candidates


if __name__ == "__main__":
    main()
