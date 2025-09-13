import os
import numpy as np
import pandas as pd

# Create output directory
output_dir = os.path.join('data', 'raw')
os.makedirs(output_dir, exist_ok=True)

# Parameters
x = np.linspace(-1, 1, 100)
t = np.linspace(0, 1, 100)
X, T = np.meshgrid(x, t, indexing='ij')

# Function to add noise
def add_noise(data, scale=0.01):
    return data + np.random.normal(0, scale, data.shape)

# Generate data for each equation
def generate_heat_equation():
    alpha = 0.01
    u = np.outer(np.sin(np.pi * x), np.exp(-alpha * (np.pi**2) * t))
    u_x = np.pi * np.outer(np.cos(np.pi * x), np.exp(-alpha * (np.pi**2) * t))
    u_xx = -(np.pi**2) * u
    u_t = -alpha * (np.pi**2) * u
    
    # Add noise
    u = add_noise(u)
    u_x = add_noise(u_x)
    u_xx = add_noise(u_xx)
    u_t = add_noise(u_t)
    
    return {
        'x': X.ravel(),
        't': T.ravel(),
        'u': u.ravel(),
        'u_x': u_x.ravel(),
        'u_xx': u_xx.ravel(),
        'u_t': u_t.ravel(),
        'Equation_Type': 'heat_equation'
    }

# Create and save dataset
data = generate_heat_equation()
df = pd.DataFrame(data)

# Round to 5 decimal places
for col in ['x', 't', 'u', 'u_x', 'u_xx', 'u_t']:
    df[col] = df[col].round(5)

# Save to CSV
output_file = os.path.join(output_dir, 'pde_dataset_simple.csv')
df.to_csv(output_file, index=False)

print(f"Dataset saved to: {os.path.abspath(output_file)}")
print(f"Total rows: {len(df)}")
print("\nFirst few rows:")
print(df.head())
