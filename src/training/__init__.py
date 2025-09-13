"""
Training utilities for Physics-Informed Neural Networks (PINNs).

This module provides tools for training, evaluating, and managing PINN models,
including callbacks, learning rate scheduling, and model checkpointing.
"""

from .trainer import PINNTrainer

__all__ = ['PINNTrainer']
