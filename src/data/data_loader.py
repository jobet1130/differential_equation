import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any
import tensorflow as tf
from ..config.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, DATASET_FILE, TRAIN_TEST_SPLIT, RANDOM_STATE

class DataLoader:
    def __init__(self, data_path: Path = None):
        """Initialize the data loader with the path to the raw data."""
        self.data_path = data_path or RAW_DATA_DIR / DATASET_FILE
        self.data = None
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.feature_columns = ['x', 't']
        self.target_columns = ['u']
        self.derivative_columns = ['u_x', 'u_xx', 'u_t']
        
    def load_data(self) -> pd.DataFrame:
        """Load the dataset from CSV file."""
        print(f"Loading data from {self.data_path}")
        self.data = pd.read_csv(self.data_path)
        return self.data
    
    def preprocess_data(self) -> Dict[str, Any]:
        """Preprocess the data and split into train/validation/test sets."""
        if self.data is None:
            self.load_data()
            
        # Split data by equation type
        equation_types = self.data['Equation_Type'].unique()
        
        # Initialize empty DataFrames for train and test sets
        train_dfs = []
        test_dfs = []
        
        # Split each equation type separately to ensure balanced representation
        for eq_type in equation_types:
            eq_data = self.data[self.data['Equation_Type'] == eq_type]
            train, test = train_test_split(
                eq_data, 
                train_size=TRAIN_TEST_SPLIT,
                random_state=RANDOM_STATE
            )
            train_dfs.append(train)
            test_dfs.append(test)
        
        # Combine splits
        train_data = pd.concat(train_dfs, axis=0).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        test_data = pd.concat(test_dfs, axis=0).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        
        # Further split test into validation and test
        val_data, test_data = train_test_split(
            test_data,
            test_size=0.5,
            random_state=RANDOM_STATE
        )
        
        # Store the splits
        self.train_data = train_data
        self.val_data = val_data
        self.test_data = test_data
        
        # Create TensorFlow Datasets
        train_dataset = self._create_tf_dataset(train_data)
        val_dataset = self._create_tf_dataset(val_data)
        test_dataset = self._create_tf_dataset(test_data)
        
        return {
            'train': train_dataset,
            'val': val_dataset,
            'test': test_dataset,
            'metadata': {
                'feature_columns': self.feature_columns,
                'target_columns': self.target_columns,
                'derivative_columns': self.derivative_columns,
                'equation_types': equation_types.tolist()
            }
        }
    
    def _create_tf_dataset(self, data: pd.DataFrame) -> tf.data.Dataset:
        """Create a TensorFlow Dataset from a pandas DataFrame."""
        # Extract features and targets
        features = data[self.feature_columns].values.astype('float32')
        targets = data[self.target_columns].values.astype('float32')
        
        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices((features, {
            'output': targets,
            'u_x': data['u_x'].values.astype('float32').reshape(-1, 1),
            'u_xx': data['u_xx'].values.astype('float32').reshape(-1, 1),
            'u_t': data['u_t'].values.astype('float32').reshape(-1, 1),
            'equation_type': data['Equation_Type'].values
        }))
        
        return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    
    def save_processed_data(self, output_dir: Path = None):
        """Save processed data to disk."""
        if output_dir is None:
            output_dir = PROCESSED_DATA_DIR
            output_dir.mkdir(parents=True, exist_ok=True)
            
        if self.train_data is not None:
            self.train_data.to_csv(output_dir / 'train_data.csv', index=False)
            self.val_data.to_csv(output_dir / 'val_data.csv', index=False)
            self.test_data.to_csv(output_dir / 'test_data.csv', index=False)
            print(f"Processed data saved to {output_dir}")


def load_and_preprocess_data(data_path: Path = None) -> Dict[str, Any]:
    """Convenience function to load and preprocess data in one step."""
    loader = DataLoader(data_path)
    return loader.preprocess_data()
