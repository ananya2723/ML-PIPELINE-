"""
Model Training Module
Supports multiple machine learning algorithms with flexible configuration
"""

import numpy as np
import logging
from typing import Dict, Any, Optional, List
import joblib

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Machine Learning Model Trainer
    
    Supports:
    - Random Forest (Classification & Regression)
    - Logistic Regression
    - Gradient Boosting (Classification & Regression)
    - Support Vector Machines (Classification & Regression)
    - K-Nearest Neighbors (Classification & Regression)
    """
    
    ALGORITHMS = {
        'random_forest': 'Random Forest',
        'logistic_regression': 'Logistic Regression',
        'gradient_boosting': 'Gradient Boosting',
        'svm': 'Support Vector Machine',
        'knn': 'K-Nearest Neighbors'
    }
    
    def __init__(
        self,
        algorithm: str = 'random_forest',
        random_state: int = 42,
        hyperparameters: Optional[Dict[str, Any]] = None,
        task_type: str = 'classification'
    ):
        """
        Initialize ModelTrainer
        
        Args:
            algorithm: ML algorithm name
            random_state: Random seed for reproducibility
            hyperparameters: Dictionary of algorithm-specific hyperparameters
            task_type: 'classification' or 'regression'
        """
        self.algorithm = algorithm
        self.random_state = random_state
        self.hyperparameters = hyperparameters or {}
        self.task_type = task_type
        self.model = None
        self.training_history = {
            'algorithm': algorithm,
            'hyperparameters': self.hyperparameters,
            'training_time': None
        }
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train the model on training data
        
        Args:
            X_train: Training features
            y_train: Training labels/targets
        """
        import time
        
        logger.info(f"Training {self.algorithm} model")
        logger.info(f"Training data shape: {X_train.shape}")
        
        start_time = time.time()
        
        try:
            self.model = self._build_model()
            self.model.fit(X_train, y_train)
            
            training_time = time.time() - start_time
            self.training_history['training_time'] = training_time
            
            logger.info(f"Model training completed in {training_time:.2f} seconds")
        
        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            raise
    
    def _build_model(self):
        """Build and configure the model based on algorithm choice"""
        
        if self.algorithm == 'random_forest':
            return self._build_random_forest()
        elif self.algorithm == 'logistic_regression':
            return self._build_logistic_regression()
        elif self.algorithm == 'gradient_boosting':
            return self._build_gradient_boosting()
        elif self.algorithm == 'svm':
            return self._build_svm()
        elif self.algorithm == 'knn':
            return self._build_knn()
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def _build_random_forest(self):
        """Build Random Forest model"""
        params = {
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': self.random_state,
            'n_jobs': -1
        }
        params.update(self.hyperparameters)
        
        if self.task_type == 'classification':
            return RandomForestClassifier(**params)
        else:
            return RandomForestRegressor(**params)
    
    def _build_logistic_regression(self):
        """Build Logistic Regression model"""
        params = {
            'max_iter': 1000,
            'random_state': self.random_state,
            'n_jobs': -1
        }
        params.update(self.hyperparameters)
        
        if self.task_type == 'classification':
            return LogisticRegression(**params)
        else:
            return LinearRegression(**params)
    
    def _build_gradient_boosting(self):
        """Build Gradient Boosting model"""
        params = {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 3,
            'random_state': self.random_state
        }
        params.update(self.hyperparameters)
        
        if self.task_type == 'classification':
            return GradientBoostingClassifier(**params)
        else:
            return GradientBoostingRegressor(**params)
    
    def _build_svm(self):
        """Build Support Vector Machine model"""
        params = {
            'kernel': 'rbf',
            'C': 1.0,
            'gamma': 'scale'
        }
        params.update(self.hyperparameters)
        
        if self.task_type == 'classification':
            return SVC(**params)
        else:
            return SVR(**params)
    
    def _build_knn(self):
        """Build K-Nearest Neighbors model"""
        params = {
            'n_neighbors': 5,
            'metric': 'minkowski'
        }
        params.update(self.hyperparameters)
        
        if self.task_type == 'classification':
            return KNeighborsClassifier(**params)
        else:
            return KNeighborsRegressor(**params)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the trained model"""
        if self.model is None:
            return {"status": "No model trained"}
        
        info = {
            "algorithm": self.algorithm,
            "algorithm_name": self.ALGORITHMS.get(self.algorithm, self.algorithm),
            "task_type": self.task_type,
            "hyperparameters": self.hyperparameters,
            "model_parameters": self.model.get_params(),
            "training_history": self.training_history
        }
        
        return info
    
    def get_feature_importance(
        self,
        feature_names: Optional[List[str]] = None
    ) -> Optional[Dict[str, float]]:
        """
        Get feature importance scores
        
        Supported for: Random Forest, Gradient Boosting, Logistic Regression
        
        Args:
            feature_names: List of feature names (optional)
        
        Returns:
            Dictionary of feature importance scores or None
        """
        if self.model is None:
            return None
        
        try:
            # Check if model has feature_importances_ attribute
            if hasattr(self.model, 'feature_importances_'):
                importances = self.model.feature_importances_
            elif hasattr(self.model, 'coef_'):
                # For linear models
                importances = np.abs(self.model.coef_[0])
            else:
                logger.warning(f"Feature importance not available for {self.algorithm}")
                return None
            
            # Create feature importance dictionary
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(len(importances))]
            
            importance_dict = dict(zip(feature_names, importances.tolist()))
            
            # Sort by importance
            importance_dict = dict(
                sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            )
            
            return importance_dict
        
        except Exception as e:
            logger.warning(f"Error getting feature importance: {str(e)}")
            return None
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            X: Feature array
        
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities (for classification)
        
        Args:
            X: Feature array
        
        Returns:
            Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            logger.warning(f"predict_proba not available for {self.algorithm}")
            return None
    
    def save_model(self, path: str):
        """
        Save trained model to disk
        
        Args:
            path: File path to save model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        try:
            joblib.dump(self.model, path)
            logger.info(f"Model saved to {path}")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    def load_model(self, path: str):
        """
        Load trained model from disk
        
        Args:
            path: File path to load model from
        """
        try:
            self.model = joblib.load(path)
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def get_model_metrics(self) -> Dict[str, Any]:
        """Get model metadata and configuration"""
        return {
            "algorithm": self.algorithm,
            "algorithm_name": self.ALGORITHMS.get(self.algorithm),
            "task_type": self.task_type,
            "hyperparameters": self.hyperparameters,
            "training_time": self.training_history.get('training_time')
        }