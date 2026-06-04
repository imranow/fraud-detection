"""Data loading and preprocessing utilities."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from fraud_detection.utils.logging import get_logger

logger = get_logger(__name__)


class FraudDataLoader:
    """Load and preprocess fraud detection dataset."""

    FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
    TARGET_COLUMN = "Class"

    def __init__(
        self,
        data_path: Optional[Path] = None,
        random_state: int = 42,
    ):
        """
        Initialize the data loader.

        Args:
            data_path: Path to the CSV file. Defaults to data/raw/creditcard.csv
            random_state: Random seed for reproducibility
        """
        if data_path is None:
            data_path = (
                Path(__file__).parent.parent.parent.parent
                / "data"
                / "raw"
                / "creditcard.csv"
            )

        self.data_path = Path(data_path)
        self.random_state = random_state
        self._df: Optional[pd.DataFrame] = None
        self._scaler: Optional[StandardScaler] = None

    def load(self) -> pd.DataFrame:
        """Load the dataset from CSV."""
        if self._df is None:
            logger.info(f"Loading data from {self.data_path}")
            self._df = pd.read_csv(self.data_path)
            logger.info(
                f"Loaded {len(self._df):,} records with {len(self._df.columns)} columns"
            )
        return self._df

    @property
    def df(self) -> pd.DataFrame:
        """Get the loaded dataframe."""
        if self._df is None:
            self.load()
        return self._df

    def get_features_and_target(
        self,
        scale_features: bool = True,
        exclude_time: bool = False,
        sort_by_time: bool = False,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Get feature matrix and target vector.

        Note:
            When ``scale_features`` is True the scaler is fit on the *entire*
            dataset. This is only appropriate when you do not subsequently
            create a train/test split from the result (it would leak test-set
            statistics). For modelling, prefer :meth:`get_train_test_split` or
            :meth:`get_train_val_test_split`, which fit the scaler on the
            training partition only.

        Args:
            scale_features: Whether to standardize Amount (and Time if included)
            exclude_time: Whether to exclude Time from features
            sort_by_time: Return rows ordered by the ``Time`` column (used for
                temporal splitting so the test set is strictly "in the future")

        Returns:
            Tuple of (X, y)
        """
        df = self.df.copy()

        if sort_by_time and "Time" in df.columns:
            df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

        # Select feature columns
        feature_cols = self.FEATURE_COLUMNS.copy()
        if exclude_time:
            feature_cols.remove("Time")

        X = df[feature_cols].copy()
        y = df[self.TARGET_COLUMN].copy()

        if scale_features:
            # V1-V28 are already scaled via PCA, only scale Amount and Time
            cols_to_scale = ["Amount"]
            if not exclude_time:
                cols_to_scale.append("Time")

            self._scaler = StandardScaler()
            X[cols_to_scale] = self._scaler.fit_transform(X[cols_to_scale])
            logger.info(f"Scaled columns: {cols_to_scale}")

        return X, y

    def _scale_train_only(
        self,
        *splits: pd.DataFrame,
        exclude_time: bool = False,
    ) -> Tuple[pd.DataFrame, ...]:
        """Standardize Amount/Time, fitting the scaler on the first split only.

        The first positional argument must be the training features; remaining
        splits (val/test) are transformed with the train-fitted scaler so no
        statistics leak across the split boundary.
        """
        cols_to_scale = ["Amount"]
        if not exclude_time:
            cols_to_scale.append("Time")

        train = splits[0]
        self._scaler = StandardScaler()
        self._scaler.fit(train[cols_to_scale])

        scaled = []
        for part in splits:
            part = part.copy()
            part[cols_to_scale] = self._scaler.transform(part[cols_to_scale])
            scaled.append(part)
        logger.info(f"Scaled columns (train-fit): {cols_to_scale}")
        return tuple(scaled)

    def get_train_test_split(
        self,
        test_size: float = 0.2,
        scale_features: bool = True,
        exclude_time: bool = False,
        stratify: bool = True,
        temporal: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Get train/test split of the data.

        Args:
            test_size: Proportion of data for testing
            scale_features: Whether to standardize Amount and Time. When True the
                scaler is fit on the training partition only (no leakage).
            exclude_time: Whether to exclude Time from features
            stratify: Whether to stratify by target class (ignored when temporal)
            temporal: If True, split chronologically by ``Time`` (no shuffle, no
                stratify) so the test set is strictly later than the train set.
                This is the honest split for transaction data; a random split
                leaks future information.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if temporal:
            X, y = self.get_features_and_target(
                scale_features=False,
                exclude_time=exclude_time,
                sort_by_time=True,
            )
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        else:
            X, y = self.get_features_and_target(
                scale_features=False,
                exclude_time=exclude_time,
            )
            stratify_col = y if stratify else None
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=self.random_state,
                stratify=stratify_col,
            )

        if scale_features:
            X_train, X_test = self._scale_train_only(
                X_train, X_test, exclude_time=exclude_time
            )

        logger.info(
            f"Train set: {len(X_train):,} samples "
            f"(Fraud: {y_train.sum():,}, {y_train.mean()*100:.3f}%)"
        )
        logger.info(
            f"Test set:  {len(X_test):,} samples "
            f"(Fraud: {y_test.sum():,}, {y_test.mean()*100:.3f}%)"
        )

        return X_train, X_test, y_train, y_test

    def get_train_val_test_split(
        self,
        val_size: float = 0.15,
        test_size: float = 0.15,
        scale_features: bool = False,
        exclude_time: bool = False,
        temporal: bool = True,
        stratify: bool = True,
    ) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
    ]:
        """Get a 3-way train/validation/test split.

        The validation set is used for threshold selection / model choice and
        the test set is touched exactly once for the final, unbiased report.
        Defaults to a chronological (temporal) split, which is the honest
        protocol for transaction data.

        Args:
            val_size: Proportion of data for the validation set
            test_size: Proportion of data for the (held-out) test set
            scale_features: Standardize Amount/Time, fitting on train only
            exclude_time: Whether to exclude Time from features
            temporal: Chronological split if True, else stratified random split
            stratify: Stratify by class for the random split (ignored if temporal)

        Returns:
            (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        if temporal:
            X, y = self.get_features_and_target(
                scale_features=False, exclude_time=exclude_time, sort_by_time=True
            )
            n = len(X)
            train_end = int(n * (1 - val_size - test_size))
            val_end = int(n * (1 - test_size))
            X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
            X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
            X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]
        else:
            X, y = self.get_features_and_target(
                scale_features=False, exclude_time=exclude_time
            )
            # First peel off the test set, then split the remainder into train/val.
            rel_val = val_size / (1 - test_size)
            X_tmp, X_test, y_tmp, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=self.random_state,
                stratify=y if stratify else None,
            )
            X_train, X_val, y_train, y_val = train_test_split(
                X_tmp,
                y_tmp,
                test_size=rel_val,
                random_state=self.random_state,
                stratify=y_tmp if stratify else None,
            )

        if scale_features:
            X_train, X_val, X_test = self._scale_train_only(
                X_train, X_val, X_test, exclude_time=exclude_time
            )

        logger.info(
            f"Split ({'temporal' if temporal else 'random'}): "
            f"train={len(X_train):,} ({y_train.mean()*100:.3f}% fraud), "
            f"val={len(X_val):,} ({y_val.mean()*100:.3f}% fraud), "
            f"test={len(X_test):,} ({y_test.mean()*100:.3f}% fraud)"
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    def get_class_weights(self) -> dict:
        """
        Calculate class weights for handling imbalance.

        Returns:
            Dictionary with class weights {0: weight, 1: weight}
        """
        y = self.df[self.TARGET_COLUMN]
        n_samples = len(y)
        n_classes = 2

        class_counts = y.value_counts()
        weights = {
            cls: n_samples / (n_classes * count) for cls, count in class_counts.items()
        }

        logger.info(f"Class weights: {weights}")
        return weights

    def get_summary(self) -> dict:
        """Get a summary of the dataset."""
        df = self.df

        fraud_count = df[self.TARGET_COLUMN].sum()
        non_fraud_count = len(df) - fraud_count

        return {
            "total_records": len(df),
            "n_features": len(self.FEATURE_COLUMNS),
            "fraud_count": int(fraud_count),
            "non_fraud_count": int(non_fraud_count),
            "fraud_rate": fraud_count / len(df),
            "imbalance_ratio": non_fraud_count / fraud_count,
            "amount_stats": {
                "mean": df["Amount"].mean(),
                "std": df["Amount"].std(),
                "min": df["Amount"].min(),
                "max": df["Amount"].max(),
            },
        }


def load_data(
    data_path: Optional[Path] = None,
    test_size: float = 0.2,
    scale_features: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Convenience function to load and split data.

    Args:
        data_path: Path to the CSV file
        test_size: Proportion of data for testing
        scale_features: Whether to standardize Amount and Time
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    loader = FraudDataLoader(data_path=data_path, random_state=random_state)
    return loader.get_train_test_split(
        test_size=test_size,
        scale_features=scale_features,
    )
