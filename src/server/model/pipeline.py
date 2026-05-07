import pandas as pd
import numpy as np
import json
import os
from typing import Dict, Any, Optional, Union
import logging
from datetime import datetime

from model.preprocessor import DiskFailurePreprocessor
from model.model import DiskFailureModel

class DiskFailurePipeline:
    """
    Production-level pipeline for disk failure prediction.
    Combines preprocessing and model prediction in a single interface.
    """
    
    def __init__(self, model_type: str = 'random_forest', random_state: int = 42):
        """
        Initialize the pipeline.
        
        Args:
            model_type: Type of model to use
            random_state: Random state for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.preprocessor = DiskFailurePreprocessor(random_state=random_state)
        self.model = DiskFailureModel(model_type=model_type, random_state=random_state)
        
        # Setup logging
        self.logger = self._setup_logging()
        
        # Pipeline state
        self.is_trained = False
        self.training_history = []
    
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
    
    def train_pipeline(self, data: Union[str, pd.DataFrame], 
                      test_size: float = 0.2,
                      tune_hyperparameters: bool = True,
                      save_models: bool = True,
                      model_dir: str = 'models') -> Dict[str, Any]:
        """
        Train the complete pipeline.
        
        Args:
            data: Path to CSV file or DataFrame
            test_size: Test split ratio
            tune_hyperparameters: Whether to tune hyperparameters
            save_models: Whether to save trained models
            model_dir: Directory to save models
            
        Returns:
            Training results
        """
        self.logger.info("Starting pipeline training...")
        
        # Load data
        if isinstance(data, str):
            df = pd.read_csv(data)
            self.logger.info(f"Loaded data from {data}: {df.shape}")
        else:
            df = data.copy()
            self.logger.info(f"Using provided DataFrame: {df.shape}")
        
        # Preprocess data
        X, y = self.preprocessor.fit_transform(df)
        
        # Split data
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            X, y, test_size=test_size
        )
        
        # Train model
        training_metrics = self.model.train(
            X_train, y_train, X_test, y_test,
            tune_hyperparameters=tune_hyperparameters
        )
        
        # Update pipeline state
        self.is_trained = True
        
        # Save training history
        training_record = {
            'timestamp': datetime.now().isoformat(),
            'data_shape': df.shape,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'metrics': training_metrics
        }
        self.training_history.append(training_record)
        
        # Save models if requested
        if save_models:
            self._save_pipeline(model_dir)
        
        self.logger.info("Pipeline training completed successfully")
        
        return training_metrics
    
    def predict(self, data: Union[str, pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Make predictions using the trained pipeline.
        
        Args:
            data: Input data (CSV path, DataFrame, or dict)
            
        Returns:
            Prediction results in JSON format
        """
        if not self.is_trained:
            raise ValueError("Pipeline not trained. Call train_pipeline() first.")
        
        self.logger.info("Starting prediction...")
        
        # Handle different input types
        if isinstance(data, str):
            df = pd.read_csv(data)
        elif isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        # Preprocess data
        X = self.preprocessor.transform(df)
        
        # Make predictions
        predictions = self.model.predict(X)
        
        # Add timestamp
        predictions['timestamp'] = datetime.now().isoformat()
        
        self.logger.info(f"Predictions completed for {len(df)} samples")
        
        return predictions
    
    def predict_single(self, **kwargs) -> Dict[str, Any]:
        """
        Make prediction for a single sample.
        
        Args:
            **kwargs: Feature values
            
        Returns:
            Single prediction result
        """
        # Convert to DataFrame
        data = pd.DataFrame([kwargs])
        
        # Make prediction
        result = self.predict(data)
        
        # Return single prediction
        return result['predictions'][0]
    
    def batch_predict(self, input_file: str, output_file: str) -> Dict[str, Any]:
        """
        Make batch predictions from file.
        
        Args:
            input_file: Path to input CSV file
            output_file: Path to save predictions
            
        Returns:
            Batch prediction summary
        """
        self.logger.info(f"Starting batch prediction from {input_file}")
        
        # Make predictions
        predictions = self.predict(input_file)
        
        # Save predictions to file
        with open(output_file, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        self.logger.info(f"Batch predictions saved to {output_file}")
        
        return predictions['summary']
    
    def _save_pipeline(self, model_dir: str) -> None:
        """
        Save the complete pipeline.
        
        Args:
            model_dir: Directory to save models
        """
        os.makedirs(model_dir, exist_ok=True)
        
        # Save preprocessor
        preprocessor_path = os.path.join(model_dir, 'preprocessor.joblib')
        self.preprocessor.save_preprocessor(preprocessor_path)
        
        # Save model
        model_path = os.path.join(model_dir, 'model.joblib')
        self.model.save_model(model_path)
        
        # Save pipeline metadata
        metadata = {
            'model_type': self.model_type,
            'random_state': self.random_state,
            'is_trained': self.is_trained,
            'training_history': self.training_history,
            'feature_names': self.preprocessor.get_feature_names(),
            'timestamp': datetime.now().isoformat()
        }
        
        metadata_path = os.path.join(model_dir, 'pipeline_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Pipeline saved to {model_dir}")
    
    @classmethod
    def load_pipeline(cls, model_dir: str) -> 'DiskFailurePipeline':
        """
        Load a trained pipeline from disk.
        
        Args:
            model_dir: Directory containing saved models
            
        Returns:
            Loaded pipeline instance
        """
        # Load metadata
        metadata_path = os.path.join(model_dir, 'pipeline_metadata.json')
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Pipeline metadata not found: {metadata_path}")
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Create pipeline instance
        pipeline = cls(
            model_type=metadata['model_type'],
            random_state=metadata['random_state']
        )
        
        # Load preprocessor
        preprocessor_path = os.path.join(model_dir, 'preprocessor.joblib')
        pipeline.preprocessor = DiskFailurePreprocessor.load_preprocessor(preprocessor_path)
        
        # Load model
        model_path = os.path.join(model_dir, 'model.joblib')
        pipeline.model = DiskFailureModel.load_model(model_path)
        
        # Restore state
        pipeline.is_trained = metadata['is_trained']
        pipeline.training_history = metadata['training_history']
        
        pipeline.logger.info(f"Pipeline loaded from {model_dir}")
        
        return pipeline
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """
        Get pipeline information and status.
        
        Returns:
            Pipeline information
        """
        return {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'feature_count': len(self.preprocessor.get_feature_names()) if self.preprocessor.get_feature_names() else 0,
            'training_history_count': len(self.training_history),
            'last_training': self.training_history[-1] if self.training_history else None,
            'model_info': self.model.get_model_info() if self.is_trained else None
        }
    
    def evaluate_on_new_data(self, test_data: Union[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Evaluate the pipeline on new test data.
        
        Args:
            test_data: Test data (CSV path or DataFrame)
            
        Returns:
            Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Pipeline not trained. Call train_pipeline() first.")
        
        # Load test data
        if isinstance(test_data, str):
            df = pd.read_csv(test_data)
        else:
            df = test_data.copy()
        
        # Check if labels are available
        if 'Label' not in df.columns:
            raise ValueError("Test data must contain 'Label' column for evaluation")
        
        # Preprocess data
        X = self.preprocessor.transform(df)
        y_true = df['Label']
        
        # Make predictions
        predictions = self.model.predict(X)
        y_pred = [p['prediction'] for p in predictions['predictions']]
        y_proba = [p['failure_probability'] for p in predictions['predictions']]
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred)),
            'recall': float(recall_score(y_true, y_pred)),
            'f1_score': float(f1_score(y_true, y_pred)),
            'roc_auc': float(roc_auc_score(y_true, y_proba)),
            'sample_count': len(y_true),
            'timestamp': datetime.now().isoformat()
        }
        
        self.logger.info(f"Evaluation completed - AUC: {metrics['roc_auc']:.4f}")
        
        return metrics


# Example usage and testing functions
def create_sample_data() -> pd.DataFrame:
    """Create sample data for testing."""
    np.random.seed(42)
    
    # Generate synthetic data similar to the provided CSV
    n_samples = 1000
    
    data = {
        'Type': np.random.choice(['NVME_Enterprise', 'NVME_Consumer'], n_samples),
        'Critical_Warning': np.random.choice([0, 1, 2, 4], n_samples, p=[0.7, 0.15, 0.1, 0.05]),
        'Temperature_Celsius': np.random.normal(35, 15, n_samples).clip(15, 70),
        'Available_Spare_Percent': np.random.uniform(20, 100, n_samples),
        'Available_Spare_Threshold_Percent': np.random.uniform(5, 15, n_samples),
        'Percentage_Used': np.random.uniform(0, 100, n_samples),
        'Data_Units_Read_TB': np.random.exponential(10, n_samples),
        'Data_Units_Written_TB': np.random.exponential(5, n_samples),
        'Host_Read_Commands': np.random.exponential(1e8, n_samples),
        'Host_Write_Commands': np.random.exponential(5e7, n_samples),
        'Controller_Busy_Time_Minutes': np.random.exponential(1000, n_samples),
        'Power_Cycles': np.random.exponential(500, n_samples),
        'Power_On_Hours': np.random.exponential(5000, n_samples),
        'Unsafe_Shutdowns': np.random.exponential(50, n_samples),
        'Media_Data_Integrity_Errors': np.random.poisson(0.1, n_samples),
        'Error_Information_Log_Entries': np.random.poisson(0.1, n_samples),
        'Warning_Comp_Temperature_Time_Minutes': np.random.exponential(10, n_samples),
        'Critical_Comp_Temperature_Time_Minutes': np.random.exponential(1, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate labels based on some logic
    df['Label'] = (
        (df['Critical_Warning'] > 0) |
        (df['Temperature_Celsius'] > 55) |
        (df['Available_Spare_Percent'] < df['Available_Spare_Threshold_Percent']) |
        (df['Percentage_Used'] > 80) |
        (df['Unsafe_Shutdowns'] > 100) |
        (df['Media_Data_Integrity_Errors'] > 0)
    ).astype(int)
    
    return df


def main():
    """Main function for testing the pipeline."""
    # Create sample data
    print("Creating sample data...")
    df = create_sample_data()
    print(f"Sample data created: {df.shape}")
    
    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = DiskFailurePipeline(model_type='random_forest')
    
    # Train pipeline
    print("\nTraining pipeline...")
    metrics = pipeline.train_pipeline(df, test_size=0.2, tune_hyperparameters=False)
    
    print(f"Training completed!")
    print(f"Test AUC: {metrics['test_auc']:.4f}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
    
    # Make sample predictions
    print("\nMaking sample predictions...")
    sample_prediction = pipeline.predict_single(
        Critical_Warning=2,
        Temperature_Celsius=45,
        Available_Spare_Percent=30,
        Available_Spare_Threshold_Percent=10,
        Percentage_Used=75,
        Data_Units_Read_TB=10.5,
        Data_Units_Written_TB=5.2,
        Host_Read_Commands=1000000,
        Host_Write_Commands=500000,
        Controller_Busy_Time_Minutes=2000,
        Power_Cycles=300,
        Power_On_Hours=5000,
        Unsafe_Shutdowns=25,
        Media_Data_Integrity_Errors=0,
        Error_Information_Log_Entries=0,
        Warning_Comp_Temperature_Time_Minutes=0,
        Critical_Comp_Temperature_Time_Minutes=0
    )
    
    print("\nSample Prediction:")
    print(json.dumps(sample_prediction, indent=2))
    
    # Get pipeline info
    print("\nPipeline Info:")
    info = pipeline.get_pipeline_info()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
