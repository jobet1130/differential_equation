import os
import tensorflow as tf
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

from ..config.config import (
    MODEL_DIR, LOG_DIR, TENSORBOARD_DIR, MODEL_CHECKPOINT_DIR,
    EPOCHS, BATCH_SIZE, EARLY_STOPPING_PATIENCE, LR_REDUCE_FACTOR, LR_PATIENCE
)
from ..models.pinn import PhysicsInformedNN

class PINNTrainer:
    def __init__(
        self,
        model: Optional[PhysicsInformedNN] = None,
        model_name: str = 'pinn_model',
        log_dir: Optional[Path] = None,
        checkpoint_dir: Optional[Path] = None
    ):
        """
        Initialize the PINN trainer.
        
        Args:
            model: Pre-initialized PINN model (optional)
            model_name: Name for the model (used for saving/loading)
            log_dir: Directory for TensorBoard logs
            checkpoint_dir: Directory for model checkpoints
        """
        self.model = model
        self.model_name = model_name
        
        # Set up directories
        self.log_dir = log_dir or TENSORBOARD_DIR / f"{model_name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        self.checkpoint_dir = checkpoint_dir or MODEL_CHECKPOINT_DIR / model_name
        self.model_dir = MODEL_DIR / model_name
        
        # Create directories if they don't exist
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize callbacks
        self.callbacks = self._create_callbacks()
    
    def _create_callbacks(self) -> list:
        """Create training callbacks."""
        # TensorBoard callback
        tensorboard_cb = tf.keras.callbacks.TensorBoard(
            log_dir=str(self.log_dir),
            histogram_freq=1,
            update_freq='epoch'
        )
        
        # Model checkpoint callback
        checkpoint_path = self.checkpoint_dir / 'best_model.weights.h5'
        checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            save_weights_only=True,
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        )
        
        # Early stopping callback
        early_stopping_cb = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        )
        
        # Learning rate scheduler
        reduce_lr_cb = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=LR_REDUCE_FACTOR,
            patience=LR_PATIENCE,
            min_lr=1e-6,
            verbose=1
        )
        
        return [tensorboard_cb, checkpoint_cb, early_stopping_cb, reduce_lr_cb]
    
    def train(
        self,
        train_dataset: tf.data.Dataset,
        val_dataset: Optional[tf.data.Dataset] = None,
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
        verbose: int = 1
    ) -> tf.keras.callbacks.History:
        """
        Train the model.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity mode (0 = silent, 1 = progress bar, 2 = one line per epoch)
            
        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model has not been initialized. Please provide a model or call build_model().")
        
        # Train the model
        history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=self.callbacks,
            verbose=verbose
        )
        
        return history
    
    def evaluate(self, test_dataset: tf.data.Dataset) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Args:
            test_dataset: Test dataset
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model has not been initialized.")
        
        # Evaluate the model
        eval_results = self.model.evaluate(test_dataset, return_dict=True)
        
        return eval_results
    
    def save_model(self, model_dir: Optional[Path] = None) -> Path:
        """
        Save the model to disk.
        
        Args:
            model_dir: Directory to save the model (default: self.model_dir)
            
        Returns:
            Path to the saved model
        """
        if model_dir is None:
            model_dir = self.model_dir
        
        # Save the model weights
        weights_path = model_dir / 'model_weights.h5'
        self.model.save_weights(str(weights_path))
        
        # Save model architecture as JSON
        model_json = self.model.to_json()
        with open(model_dir / 'model_architecture.json', 'w') as json_file:
            json_file.write(model_json)
        
        # Save training configuration
        training_config = {
            'model_name': self.model_name,
            'input_shape': self.model.input_shape,
            'output_shape': self.model.output_shape,
            'num_trainable_params': self.model.count_params(),
            'training_date': datetime.now().isoformat()
        }
        
        import json
        with open(model_dir / 'training_config.json', 'w') as f:
            json.dump(training_config, f, indent=4)
        
        print(f"Model saved to {model_dir}")
        return model_dir
    
    def load_model(self, model_dir: Optional[Path] = None) -> PhysicsInformedNN:
        """
        Load a model from disk.
        
        Args:
            model_dir: Directory containing the saved model (default: self.model_dir)
            
        Returns:
            Loaded PINN model
        """
        if model_dir is None:
            model_dir = self.model_dir
        
        # Load model architecture
        with open(model_dir / 'model_architecture.json', 'r') as json_file:
            model_json = json_file.read()
        
        # Create model from JSON
        self.model = tf.keras.models.model_from_json(
            model_json,
            custom_objects={'PhysicsInformedNN': PhysicsInformedNN}
        )
        
        # Load weights
        weights_path = model_dir / 'model_weights.h5'
        self.model.load_weights(str(weights_path))
        
        print(f"Model loaded from {model_dir}")
        return self.model
    
    def predict(self, x: np.ndarray, t: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Make predictions using the trained model.
        
        Args:
            x: Spatial coordinates
            t: Time coordinates
            
        Returns:
            Dictionary containing predictions and derivatives
        """
        if self.model is None:
            raise ValueError("Model has not been loaded or trained.")
        
        return self.model.predict_with_derivatives(x, t)
    
    def plot_training_history(self, history: tf.keras.callbacks.History, save_path: Optional[Path] = None):
        """
        Plot training history.
        
        Args:
            history: Training history object returned by model.fit()
            save_path: Path to save the plot (optional)
        """
        import matplotlib.pyplot as plt
        
        # Create a figure with two subplots (loss and metrics)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot training & validation loss values
        ax1.plot(history.history['loss'], label='Train')
        if 'val_loss' in history.history:
            ax1.plot(history.history['val_loss'], label='Validation')
        ax1.set_title('Model Loss')
        ax1.set_ylabel('Loss')
        ax1.set_xlabel('Epoch')
        ax1.legend(loc='upper right')
        
        # Plot training & validation metrics
        metrics = [m for m in history.history.keys() if m not in ['loss', 'val_loss']]
        for metric in metrics:
            if metric.startswith('val_'):
                continue
            val_metric = f'val_{metric}'
            if val_metric in history.history:
                ax2.plot(history.history[metric], label=f'Train {metric}')
                ax2.plot(history.history[val_metric], label=f'Val {metric}')
            else:
                ax2.plot(history.history[metric], label=metric)
        
        ax2.set_title('Model Metrics')
        ax2.set_ylabel('Metric')
        ax2.set_xlabel('Epoch')
        ax2.legend(loc='lower right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
