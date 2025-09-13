from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).parent.parent.parent

# Data paths
DATA_DIR = ROOT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODEL_DIR = ROOT_DIR / 'models'

# Dataset configuration
DATASET_FILE = 'pde_dataset.csv'
TRAIN_TEST_SPLIT = 0.8
RANDOM_STATE = 42

# Model parameters
HIDDEN_LAYERS = [64, 64, 32]
ACTIVATION = 'tanh'
LEARNING_RATE = 1e-3
EPOCHS = 1000
BATCH_SIZE = 32

# Physics parameters (for loss calculation)
PHYSICS_PARAMS = {
    'heat_equation': {'alpha': 0.01},
    'wave_equation': {'c': 1.0},
    'schrodinger_equation': {'hbar': 1.0, 'm': 1.0}
}

# Training parameters
EARLY_STOPPING_PATIENCE = 50
LR_REDUCE_FACTOR = 0.5
LR_PATIENCE = 20

# Logging
LOG_DIR = ROOT_DIR / 'logs'
TENSORBOARD_DIR = LOG_DIR / 'tensorboard'
MODEL_CHECKPOINT_DIR = LOG_DIR / 'checkpoints'
