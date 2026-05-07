import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import logging
from typing import Tuple, Optional, Dict, Any
import os

class DiskFailurePreprocessor:
    """
    Production-level preprocessor for disk failure prediction data.
    Handles data cleaning, feature engineering, and scaling.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the preprocessor.
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.target_column = 'Label'
        self.drop_columns = ['Type']  # Drop Type as specified
        self.is_fitted = False
        
        # Setup logging
        self.logger = self._setup_logging()
        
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
    
    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate input data and handle missing values.
        
        Args:
            df: Input dataframe
            
        Returns:
            Validated dataframe
            
        Raises:
            ValueError: If data validation fails
        """
        if df.empty:
            raise ValueError("Input dataframe is empty")
        
        # Check for required columns (excluding Type which we'll drop)
        required_columns = [
            'Critical_Warning', 'Temperature_Celsius', 'Available_Spare_Percent',
            'Available_Spare_Threshold_Percent', 'Percentage_Used', 'Data_Units_Read_TB',
            'Data_Units_Written_TB', 'Host_Read_Commands', 'Host_Write_Commands',
            'Controller_Busy_Time_Minutes', 'Power_Cycles', 'Power_On_Hours',
            'Unsafe_Shutdowns', 'Media_Data_Integrity_Errors', 'Error_Information_Log_Entries',
            'Warning_Comp_Temperature_Time_Minutes', 'Critical_Comp_Temperature_Time_Minutes'
        ]
        
        if self.target_column in df.columns:
            required_columns.append(self.target_column)
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Handle missing values
        df = df.copy()
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if df[col].isnull().any():
                self.logger.warning(f"Found missing values in {col}, filling with median")
                df[col] = df[col].fillna(df[col].median())
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer additional features from existing ones.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dataframe with engineered features
        """
        df = df.copy()
        
        # Create derived features
        df['Read_Write_Ratio'] = df['Data_Units_Read_TB'] / (df['Data_Units_Written_TB'] + 1e-8)
        df['Commands_Per_Hour'] = (df['Host_Read_Commands'] + df['Host_Write_Commands']) / (df['Power_On_Hours'] + 1)
        df['Busy_Time_Ratio'] = df['Controller_Busy_Time_Minutes'] / (df['Power_On_Hours'] * 60 + 1)
        df['Shutdown_Ratio'] = df['Unsafe_Shutdowns'] / (df['Power_Cycles'] + 1)
        df['Temperature_Risk'] = (df['Temperature_Celsius'] > 50).astype(int)
        df['Spare_Risk'] = (df['Available_Spare_Percent'] < df['Available_Spare_Threshold_Percent']).astype(int)
        df['High_Usage'] = (df['Percentage_Used'] > 80).astype(int)
        
        return df
    
    def prepare_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Prepare features for model training/prediction.
        
        Args:
            df: Input dataframe
            fit: Whether to fit the scaler
            
        Returns:
            Processed dataframe
        """
        df = df.copy()
        
        # Drop specified columns
        df = df.drop(columns=self.drop_columns, errors='ignore')
        
        # Separate features and target
        if self.target_column in df.columns:
            features = df.drop(columns=[self.target_column])
        else:
            features = df
        
        if fit:
            self.feature_columns = features.columns.tolist()
            self.scaler.fit(features)
            self.is_fitted = True
            self.logger.info(f"Fitted preprocessor with {len(self.feature_columns)} features")
        else:
            if not self.is_fitted:
                raise ValueError("Preprocessor not fitted. Call fit() first.")
            
            # Ensure same feature columns
            missing_features = set(self.feature_columns) - set(features.columns)
            if missing_features:
                raise ValueError(f"Missing features: {missing_features}")
            
            features = features[self.feature_columns]
        
        # Scale features
        features_scaled = pd.DataFrame(
            self.scaler.transform(features),
            columns=self.feature_columns,
            index=features.index
        )
        
        return features_scaled
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit the preprocessor and transform the data.
        
        Args:
            df: Input dataframe with target column
            
        Returns:
            Tuple of (features, target)
        """
        # Validate data
        df = self.validate_data(df)
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Prepare features
        features = self.prepare_features(df, fit=True)
        
        # Extract target
        target = df[self.target_column]
        
        self.logger.info(f"Preprocessing completed. Shape: {features.shape}")
        
        return features, target
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted preprocessor.
        
        Args:
            df: Input dataframe
            
        Returns:
            Transformed features
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit_transform() first.")
        
        # Validate data
        df = self.validate_data(df)
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Prepare features
        features = self.prepare_features(df, fit=False)
        
        return features
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, 
                   test_size: float = 0.2, 
                   stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets.
        
        Args:
            X: Features
            y: Target
            test_size: Test size ratio
            stratify: Whether to stratify split
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        stratify_param = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=self.random_state,
            stratify=stratify_param
        )
        
        self.logger.info(f"Data split - Train: {X_train.shape}, Test: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self, filepath: str) -> None:
        """
        Save the fitted preprocessor to disk.
        
        Args:
            filepath: Path to save the preprocessor
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Cannot save unfitted preprocessor.")
        
        preprocessor_data = {
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'drop_columns': self.drop_columns,
            'is_fitted': self.is_fitted,
            'random_state': self.random_state
        }
        
        joblib.dump(preprocessor_data, filepath)
        self.logger.info(f"Preprocessor saved to {filepath}")
    
    @classmethod
    def load_preprocessor(cls, filepath: str) -> 'DiskFailurePreprocessor':
        """
        Load a fitted preprocessor from disk.
        
        Args:
            filepath: Path to load the preprocessor from
            
        Returns:
            Loaded preprocessor instance
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found: {filepath}")
        
        preprocessor_data = joblib.load(filepath)
        
        # Create new instance
        preprocessor = cls(random_state=preprocessor_data['random_state'])
        
        # Restore state
        preprocessor.scaler = preprocessor_data['scaler']
        preprocessor.feature_columns = preprocessor_data['feature_columns']
        preprocessor.target_column = preprocessor_data['target_column']
        preprocessor.drop_columns = preprocessor_data['drop_columns']
        preprocessor.is_fitted = preprocessor_data['is_fitted']
        
        preprocessor.logger.info(f"Preprocessor loaded from {filepath}")
        
        return preprocessor
    
    def get_feature_names(self) -> Optional[list]:
        """
        Get the list of feature names.
        
        Returns:
            List of feature names if fitted, None otherwise
        """
        return self.feature_columns if self.is_fitted else None
