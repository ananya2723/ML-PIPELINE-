"""
Data Preprocessing and Feature Engineering Module
Handles data loading, cleaning, encoding, and normalization
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from typing import List, Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Comprehensive data preprocessing pipeline
    
    Features:
    - Data loading and exploration
    - Missing value imputation
    - Categorical feature encoding
    - Numerical feature normalization
    - Train/test split
    - Feature engineering
    """
    
    def __init__(
        self,
        file_path: str,
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42
    ):
        """
        Initialize DataProcessor
        
        Args:
            file_path: Path to CSV file
            target_column: Name of target column
            test_size: Ratio for test split
            random_state: Random seed for reproducibility
        """
        self.file_path = file_path
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.categorical_features = []
        self.numerical_features = []
        self.feature_names = []
        
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='mean')
    
    def load_data(self) -> pd.DataFrame:
        """Load data from CSV file"""
        try:
            logger.info(f"Loading data from {self.file_path}")
            self.df = pd.read_csv(self.file_path)
            logger.info(f"Data shape: {self.df.shape}")
            logger.info(f"Columns: {list(self.df.columns)}")
            return self.df
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {self.file_path}")
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def handle_missing_values(self, strategy: str = 'mean') -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            strategy: 'mean', 'median', 'most_frequent', 'constant'
        
        Returns:
            DataFrame with missing values handled
        """
        logger.info(f"Handling missing values with strategy: {strategy}")
        
        missing_counts = self.df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.info(f"Missing values:\n{missing_counts[missing_counts > 0]}")
        
        # Handle numerical columns
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            self.df[numerical_cols] = self.df[numerical_cols].fillna(
                self.df[numerical_cols].mean()
            )
        
        # Handle categorical columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            self.df[categorical_cols] = self.df[categorical_cols].fillna(
                self.df[categorical_cols].mode().iloc[0]
            )
        
        logger.info(f"Missing values after handling: {self.df.isnull().sum().sum()}")
        return self.df
    
    def identify_features(
        self,
        categorical_features: Optional[List[str]] = None,
        numerical_features: Optional[List[str]] = None
    ):
        """
        Identify and separate categorical and numerical features
        
        Args:
            categorical_features: List of categorical feature names (auto-detect if None)
            numerical_features: List of numerical feature names (auto-detect if None)
        """
        if categorical_features is None:
            # Auto-detect
            self.categorical_features = list(
                self.df.select_dtypes(include=['object']).columns
            )
            self.categorical_features = [
                col for col in self.categorical_features 
                if col != self.target_column
            ]
        else:
            self.categorical_features = categorical_features
        
        if numerical_features is None:
            # Auto-detect
            self.numerical_features = list(
                self.df.select_dtypes(include=[np.number]).columns
            )
            self.numerical_features = [
                col for col in self.numerical_features 
                if col != self.target_column
            ]
        else:
            self.numerical_features = numerical_features
        
        logger.info(f"Categorical features: {self.categorical_features}")
        logger.info(f"Numerical features: {self.numerical_features}")
    
    def encode_categorical_features(self) -> pd.DataFrame:
        """Encode categorical features using LabelEncoder"""
        logger.info("Encoding categorical features")
        
        for col in self.categorical_features:
            if col in self.df.columns:
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                self.label_encoders[col] = le
        
        logger.info(f"Encoded {len(self.label_encoders)} categorical features")
        return self.df
    
    def normalize_numerical_features(self) -> pd.DataFrame:
        """Normalize numerical features using StandardScaler"""
        logger.info("Normalizing numerical features")
        
        if len(self.numerical_features) > 0:
            cols_to_scale = [
                col for col in self.numerical_features 
                if col in self.df.columns
            ]
            
            if len(cols_to_scale) > 0:
                self.df[cols_to_scale] = self.scaler.fit_transform(
                    self.df[cols_to_scale]
                )
        
        return self.df
    
    def split_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into training and test sets
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info(f"Splitting data with test_size={self.test_size}")
        
        # Prepare features and target
        X = self.df.drop(columns=[self.target_column])
        y = self.df[self.target_column]
        
        self.feature_names = list(X.columns)
        
        # Split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state
        )
        
        logger.info(f"Training set size: {self.X_train.shape}")
        logger.info(f"Test set size: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_data_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the dataset"""
        stats = {
            "dataset_shape": self.df.shape if self.df is not None else None,
            "columns": list(self.df.columns) if self.df is not None else None,
            "data_types": self.df.dtypes.to_dict() if self.df is not None else None,
            "missing_values": self.df.isnull().sum().to_dict() if self.df is not None else None,
            "categorical_features": self.categorical_features,
            "numerical_features": self.numerical_features,
            "target_column": self.target_column,
            "train_test_split": {
                "train_size": self.X_train.shape[0] if self.X_train is not None else None,
                "test_size": self.X_test.shape[0] if self.X_test is not None else None,
                "test_ratio": self.test_size
            }
        }
        
        if self.df is not None and len(self.numerical_features) > 0:
            stats["numerical_stats"] = self.df[self.numerical_features].describe().to_dict()
        
        return stats
    
    def get_feature_info(self) -> Dict[str, List[str]]:
        """Get information about all features"""
        return {
            "feature_names": self.feature_names,
            "categorical_features": self.categorical_features,
            "numerical_features": self.numerical_features,
            "total_features": len(self.feature_names)
        }
    
    def preprocess_input(self, features_dict: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess input features for prediction
        
        Args:
            features_dict: Dictionary of feature names and values
        
        Returns:
            Preprocessed feature array
        """
        # Create a DataFrame with the input
        input_df = pd.DataFrame([features_dict])
        
        # Encode categorical features
        for col in self.categorical_features:
            if col in input_df.columns and col in self.label_encoders:
                input_df[col] = self.label_encoders[col].transform(
                    input_df[col].astype(str)
                )
        
        # Normalize numerical features
        if len(self.numerical_features) > 0:
            cols_to_scale = [
                col for col in self.numerical_features 
                if col in input_df.columns
            ]
            if len(cols_to_scale) > 0:
                input_df[cols_to_scale] = self.scaler.transform(
                    input_df[cols_to_scale]
                )
        
        return input_df.values
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names"""
        return self.feature_names