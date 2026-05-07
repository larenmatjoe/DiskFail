import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import logging
import json
from typing import Dict, Any, Optional, Tuple, List
import os
from datetime import datetime
import warnings

class DiskFailureModel:
    """
    Production-level disk failure prediction model.
    Supports training, evaluation, and prediction with confidence scores.
    """

    def __init__(self, model_type: str = 'random_forest', random_state: int = 42):
        """
        Initialize the model.

        Args:
            model_type: Type of model ('random_forest' or 'logistic_regression')
            random_state: Random state for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.feature_names = None
        self.feature_importance = None
        self.is_trained = False
        self.training_metrics = {}

        # Setup logging
        self.logger = self._setup_logging()

        # Initialize model
        self._initialize_model()

    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def _initialize_model(self) -> None:
        """Initialize the base model."""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _check_class_balance(self, y_train: pd.Series, cv: int = 5) -> Tuple[bool, int]:
        """
        Check if the dataset has sufficient class balance for cross-validation.

        Args:
            y_train: Training target
            cv: Number of cross-validation folds

        Returns:
            Tuple of (is_balanced, recommended_cv_folds)
        """
        class_counts = y_train.value_counts()
        min_class_count = class_counts.min()

        # Check if we have enough samples for stratified CV
        if min_class_count < cv:
            recommended_cv = max(2, min_class_count)
            self.logger.warning(f"Insufficient samples in minority class ({min_class_count}). "
                              f"Reducing CV folds from {cv} to {recommended_cv}")
            return False, recommended_cv

        return True, cv

    def tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series,
                           cv: int = 5) -> Dict[str, Any]:
        """
        Tune hyperparameters using grid search.

        Args:
            X_train: Training features
            y_train: Training target
            cv: Number of cross-validation folds

        Returns:
            Best parameters found
        """
        self.logger.info("Starting hyperparameter tuning...")

        # Check class balance and adjust CV folds if necessary
        is_balanced, adjusted_cv = self._check_class_balance(y_train, cv)

        # Check if we have both classes
        unique_classes = y_train.unique()
        if len(unique_classes) < 2:
            self.logger.warning("Only one class present in training data. Skipping hyperparameter tuning.")
            return {}

        if self.model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif self.model_type == 'logistic_regression':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'solver': ['lbfgs', 'liblinear'],
                'penalty': ['l2']
            }
        else:
            raise ValueError(f"Hyperparameter tuning not supported for {self.model_type}")

        # Use stratified CV to ensure both classes are in each fold
        stratified_cv = StratifiedKFold(n_splits=adjusted_cv, shuffle=True, random_state=self.random_state)

        # Try ROC AUC first, fallback to accuracy if it fails
        try:
            grid_search = GridSearchCV(
                self.model,
                param_grid,
                cv=stratified_cv,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1,
                error_score='raise'
            )

            grid_search.fit(X_train, y_train)
            scoring_metric = 'roc_auc'

        except Exception as e:
            self.logger.warning(f"ROC AUC scoring failed: {e}. Falling back to accuracy scoring.")

            grid_search = GridSearchCV(
                self.model,
                param_grid,
                cv=stratified_cv,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )

            grid_search.fit(X_train, y_train)
            scoring_metric = 'accuracy'

        # Update model with best parameters
        self.model = grid_search.best_estimator_

        self.logger.info(f"Best parameters: {grid_search.best_params_}")
        self.logger.info(f"Best cross-validation score ({scoring_metric}): {grid_search.best_score_:.4f}")

        return grid_search.best_params_

    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_test: pd.DataFrame, y_test: pd.Series,
              tune_hyperparameters: bool = True) -> Dict[str, Any]:
        """
        Train the model and evaluate performance.

        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            tune_hyperparameters: Whether to tune hyperparameters

        Returns:
            Training metrics
        """
        self.logger.info("Starting model training...")

        # Store feature names
        self.feature_names = X_train.columns.tolist()

        # Tune hyperparameters if requested
        if tune_hyperparameters:
            self.tune_hyperparameters(X_train, y_train)

        # Train the model
        self.model.fit(X_train, y_train)

        # Get feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = dict(zip(
                self.feature_names,
                self.model.feature_importances_
            ))
        elif hasattr(self.model, 'coef_'):
            self.feature_importance = dict(zip(
                self.feature_names,
                np.abs(self.model.coef_[0])
            ))

        # Evaluate model
        metrics = self._evaluate_model(X_train, y_train, X_test, y_test)

        self.training_metrics = metrics
        self.is_trained = True

        self.logger.info("Model training completed successfully")

        return metrics

    def _safe_roc_auc_score(self, y_true, y_score):
        """
        Safely compute ROC AUC score with error handling.

        Args:
            y_true: True labels
            y_score: Prediction scores

        Returns:
            ROC AUC score or None if computation fails
        """
        try:
            # Check if both classes are present
            if len(np.unique(y_true)) < 2:
                return None
            return roc_auc_score(y_true, y_score)
        except ValueError as e:
            self.logger.warning(f"ROC AUC computation failed: {e}")
            return None

    def _evaluate_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                       X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate model performance.

        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target

        Returns:
            Dictionary with evaluation metrics
        """
        # Predictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        # Prediction probabilities
        y_train_proba = self.model.predict_proba(X_train)[:, 1]
        y_test_proba = self.model.predict_proba(X_test)[:, 1]

        # Calculate metrics with safe ROC AUC computation
        train_auc = self._safe_roc_auc_score(y_train, y_train_proba)
        test_auc = self._safe_roc_auc_score(y_test, y_test_proba)

        # Calculate metrics
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'model_type': self.model_type,
            'train_accuracy': float(np.mean(y_train_pred == y_train)),
            'test_accuracy': float(np.mean(y_test_pred == y_test)),
            'train_auc': float(train_auc) if train_auc is not None else None,
            'test_auc': float(test_auc) if test_auc is not None else None,
            'feature_count': len(self.feature_names),
            'test_size': len(X_train),
            'train_size': len(X_test)
        }

        # Cross-validation score with error handling
        try:
            # Check class balance for CV
            is_balanced, cv_folds = self._check_class_balance(y_train, 5)
            stratified_cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)

            # Try ROC AUC first
            try:
                cv_scores = cross_val_score(self.model, X_train, y_train, cv=stratified_cv, scoring='roc_auc')
                metrics['cv_auc_mean'] = float(np.mean(cv_scores))
                metrics['cv_auc_std'] = float(np.std(cv_scores))
            except Exception as e:
                self.logger.warning(f"CV ROC AUC scoring failed: {e}. Using accuracy instead.")
                cv_scores = cross_val_score(self.model, X_train, y_train, cv=stratified_cv, scoring='accuracy')
                metrics['cv_accuracy_mean'] = float(np.mean(cv_scores))
                metrics['cv_accuracy_std'] = float(np.std(cv_scores))

        except Exception as e:
            self.logger.warning(f"Cross-validation failed: {e}")
            metrics['cv_auc_mean'] = None
            metrics['cv_auc_std'] = None

        # Classification report
        test_report = classification_report(y_test, y_test_pred, output_dict=True)
        metrics['classification_report'] = test_report

        # Confusion matrix
        cm = confusion_matrix(y_test, y_test_pred)
        metrics['confusion_matrix'] = cm.tolist()

        # Log results
        if metrics['test_auc'] is not None:
            self.logger.info(f"Test AUC: {metrics['test_auc']:.4f}")
        self.logger.info(f"Test Accuracy: {metrics['test_accuracy']:.4f}")

        return metrics

    def predict(self, X: pd.DataFrame) -> Dict[str, Any]:
        """
        Make predictions with confidence scores.

        Args:
            X: Features for prediction

        Returns:
            Prediction results in JSON format
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Ensure feature columns match
        if list(X.columns) != self.feature_names:
            missing_features = set(self.feature_names) - set(X.columns)
            if missing_features:
                raise ValueError(f"Missing features: {missing_features}")
            X = X[self.feature_names]

        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)

        # Prepare results
        results = []
        for i in range(len(X)):
            result = {
                'prediction': int(predictions[i]),
                'failure_probability': float(probabilities[i][1]),
                'no_failure_probability': float(probabilities[i][0]),
                'prediction_label': 'Failure' if predictions[i] == 1 else 'No Failure',
                'confidence': float(max(probabilities[i])),
                'risk_level': self._get_risk_level(probabilities[i][1])
            }
            results.append(result)

        # Get feature importance for interpretation
        top_features = self._get_top_features(5)

        output = {
            'predictions': results,
            'model_info': {
                'model_type': self.model_type,
                'feature_count': len(self.feature_names),
                'top_important_features': top_features
            },
            'summary': {
                'total_predictions': len(results),
                'predicted_failures': int(sum(predictions)),
                'average_failure_probability': float(np.mean(probabilities[:, 1])),
                'high_risk_count': sum(1 for r in results if r['risk_level'] == 'High')
            }
        }

        return output

    def _get_risk_level(self, probability: float) -> str:
        """
        Determine risk level based on failure probability.

        Args:
            probability: Failure probability

        Returns:
            Risk level string
        """
        if probability >= 0.7:
            return 'High'
        elif probability >= 0.4:
            return 'Medium'
        else:
            return 'Low'

    def _get_top_features(self, n: int = 5) -> List[Dict[str, Any]]:
        """
        Get top N most important features.

        Args:
            n: Number of top features to return

        Returns:
            List of top features with importance scores
        """
        if not self.feature_importance:
            return []

        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]

        return [
            {
                'feature': feature,
                'importance': float(importance)
            }
            for feature, importance in sorted_features
        ]

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.

        Args:
            filepath: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Cannot save untrained model.")

        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance,
            'is_trained': self.is_trained,
            'training_metrics': self.training_metrics,
            'random_state': self.random_state
        }

        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")

    @classmethod
    def load_model(cls, filepath: str) -> 'DiskFailureModel':
        """
        Load a trained model from disk.

        Args:
            filepath: Path to load the model from

        Returns:
            Loaded model instance
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        model_data = joblib.load(filepath)

        # Create new instance
        model_instance = cls(
            model_type=model_data['model_type'],
            random_state=model_data['random_state']
        )

        # Restore state
        model_instance.model = model_data['model']
        model_instance.feature_names = model_data['feature_names']
        model_instance.feature_importance = model_data['feature_importance']
        model_instance.is_trained = model_data['is_trained']
        model_instance.training_metrics = model_data['training_metrics']

        model_instance.logger.info(f"Model loaded from {filepath}")

        return model_instance

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information and training metrics.

        Returns:
            Dictionary with model information
        """
        return {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_names) if self.feature_names else 0,
            'training_metrics': self.training_metrics,
            'feature_importance': self.feature_importance
        }
