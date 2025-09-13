import sys
import numpy as np
import pandas as pd

print("Python version:", sys.version)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)

# Generate a small test dataset
data = {
    'x': [0.0, 0.5, 1.0],
    't': [0.0, 0.5, 1.0],
    'u': [0.0, 0.5, 1.0],
    'Equation_Type': ['test'] * 3
}

df = pd.DataFrame(data)
df.to_csv('test_output.csv', index=False)
print("\nTest file 'test_output.csv' created successfully!")
