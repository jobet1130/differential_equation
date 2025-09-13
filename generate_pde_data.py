import numpy as np
import pandas as pd
from typing import Tuple, Dict, List

# Constants
ALPHA = 0.01  # Thermal diffusivity for heat equation
C = 1.0       # Wave speed for wave equation
HBAR = 1.0    # Reduced Planck constant
M = 1.0       # Particle mass for Schrödinger equation
NOISE_STD = 0.01  # Standard deviation for Gaussian noise


def generate_grid(x_min: float = -1.0, x_max: float = 1.0, t_max: float = 1.0, 
                 dx: float = 0.01, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """Generate spatial and temporal grids."""
    x = np.arange(x_min, x_max + dx, dx)
    t = np.arange(0, t_max + dt, dt)
    return x, t


def add_noise(data: np.ndarray, noise_std: float) -> np.ndarray:
    """Add Gaussian noise to the data."""
    return data + np.random.normal(0, noise_std, data.shape)


def heat_equation_solution(x: np.ndarray, t: np.ndarray) -> Dict[str, np.ndarray]:
    """Generate solution to the heat equation with given initial/boundary conditions."""
    X, T = np.meshgrid(x, t, indexing='ij')
    
    # Initial condition: u(x,0) = sin(πx)
    # Solution: u(x,t) = e^(-απ²t) * sin(πx)
    u = np.outer(np.sin(np.pi * x), np.exp(-ALPHA * (np.pi**2) * t))
    
    # Calculate derivatives
    u_x = np.pi * np.outer(np.cos(np.pi * x), np.exp(-ALPHA * (np.pi**2) * t))
    u_xx = -np.pi**2 * u
    u_t = -ALPHA * np.pi**2 * u
    
    # Add noise
    u = add_noise(u, NOISE_STD)
    u_x = add_noise(u_x, NOISE_STD)
    u_xx = add_noise(u_xx, NOISE_STD)
    u_t = add_noise(u_t, NOISE_STD)
    
    return {
        'x': X.ravel(),
        't': T.ravel(),
        'u': u.ravel(),
        'u_x': u_x.ravel(),
        'u_xx': u_xx.ravel(),
        'u_t': u_t.ravel(),
        'Equation_Type': 'heat_equation'
    }


def wave_equation_solution(x: np.ndarray, t: np.ndarray) -> Dict[str, np.ndarray]:
    """Generate solution to the wave equation with given initial/boundary conditions."""
    X, T = np.meshgrid(x, t, indexing='ij')
    
    # Initial condition: u(x,0) = sin(πx), u_t(x,0) = 0
    # Solution: u(x,t) = sin(πx) * cos(πct)
    u = np.outer(np.sin(np.pi * x), np.cos(np.pi * C * t))
    
    # Calculate derivatives
    u_x = np.pi * np.outer(np.cos(np.pi * x), np.cos(np.pi * C * t))
    u_xx = -np.pi**2 * u
    u_t = -np.pi * C * np.outer(np.sin(np.pi * x), np.sin(np.pi * C * t))
    
    # Add noise
    u = add_noise(u, NOISE_STD)
    u_x = add_noise(u_x, NOISE_STD)
    u_xx = add_noise(u_xx, NOISE_STD)
    u_t = add_noise(u_t, NOISE_STD)
    
    return {
        'x': X.ravel(),
        't': T.ravel(),
        'u': u.ravel(),
        'u_x': u_x.ravel(),
        'u_xx': u_xx.ravel(),
        'u_t': u_t.ravel(),
        'Equation_Type': 'wave_equation'
    }


def schrodinger_equation_solution(x: np.ndarray, t: np.ndarray) -> Dict[str, np.ndarray]:
    """Generate solution to the Schrödinger equation with given initial/boundary conditions."""
    X, T = np.meshgrid(x, t, indexing='ij')
    
    # Initial condition: ψ(x,0) = sin(πx)
    # Solution: ψ(x,t) = sin(πx) * e^(-i(ħπ²/2m)t)
    # For real part: Re(ψ) = sin(πx) * cos((ħπ²/2m)t)
    # For imaginary part: Im(ψ) = -sin(πx) * sin((ħπ²/2m)t)
    omega = (HBAR * np.pi**2) / (2 * M)
    real_part = np.outer(np.sin(np.pi * x), np.cos(omega * t))
    imag_part = -np.outer(np.sin(np.pi * x), np.sin(omega * t))
    
    # Calculate derivatives (for real part only as per requirements)
    u = real_part  # Using real part as u(x,t)
    u_x = np.pi * np.outer(np.cos(np.pi * x), np.cos(omega * t))
    u_xx = -np.pi**2 * u
    u_t = -omega * np.outer(np.sin(np.pi * x), np.sin(omega * t))
    
    # Add noise
    u = add_noise(u, NOISE_STD)
    u_x = add_noise(u_x, NOISE_STD)
    u_xx = add_noise(u_xx, NOISE_STD)
    u_t = add_noise(u_t, NOISE_STD)
    
    return {
        'x': X.ravel(),
        't': T.ravel(),
        'u': u.ravel(),
        'u_x': u_x.ravel(),
        'u_xx': u_xx.ravel(),
        'u_t': u_t.ravel(),
        'Equation_Type': 'schrodinger_equation'
    }


def generate_dataset() -> pd.DataFrame:
    """Generate the complete dataset with all equations."""
    # Generate grid points
    x, t = generate_grid()
    
    # Generate data for each equation
    heat_data = heat_equation_solution(x, t)
    wave_data = wave_equation_solution(x, t)
    schrodinger_data = schrodinger_equation_solution(x, t)
    
    # Combine all data
    all_data = []
    for data in [heat_data, wave_data, schrodinger_data]:
        df = pd.DataFrame(data)
        all_data.append(df)
    
    # Concatenate and shuffle
    final_df = pd.concat(all_data, ignore_index=True)
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Round to 5 decimal places
    numeric_cols = ['x', 't', 'u', 'u_x', 'u_xx', 'u_t']
    final_df[numeric_cols] = final_df[numeric_cols].round(5)
    
    return final_df


def save_dataset(df: pd.DataFrame, filename: str = 'pde_dataset.csv'):
    """Save the dataset to a CSV file in the data/raw directory."""
    import os
    
    # Create data/raw directory if it doesn't exist
    os.makedirs('data/raw', exist_ok=True)
    
    # Create full file path
    filepath = os.path.join('data', 'raw', filename)
    
    # Save to CSV
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {os.path.abspath(filepath)}")
    print(f"Total rows: {len(df)}")
    print("\nSample data:")
    print(df.head())


if __name__ == "__main__":
    try:
        # Set random seed for reproducibility
        np.random.seed(42)
        
        print("Starting dataset generation...")
        print("Generating grid points...")
        x, t = generate_grid()
        print(f"Grid points generated: {len(x)} spatial x {len(t)} temporal = {len(x)*len(t)} points per equation")
        
        print("\nGenerating data for each equation...")
        print("1. Heat equation...")
        heat_data = heat_equation_solution(x, t)
        print("2. Wave equation...")
        wave_data = wave_equation_solution(x, t)
        print("3. Schrödinger equation...")
        schrodinger_data = schrodinger_equation_solution(x, t)
        
        print("\nCombining and saving dataset...")
        dataset = generate_dataset()
        save_dataset(dataset, 'pde_dataset.csv')
        
        print("\nDataset generation completed successfully!")
        print("Summary:")
        print(f"- Total rows: {len(dataset)}")
        print(f"- Equations: {dataset['Equation_Type'].value_counts().to_dict()}")
        
    except Exception as e:
        print("\nAn error occurred during dataset generation:")
        print(f"Type: {type(e).__name__}")
        print(f"Message: {str(e)}")
        print("\nPlease check the error message above and ensure all dependencies are installed.")
        print("You can install the required packages using: pip install -r requirements.txt")
