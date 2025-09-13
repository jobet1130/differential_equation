import os
import sys
import numpy as np
import pandas as pd

print("=== Python Environment ===")
print(f"Python version: {sys.version}")
print(f"Working directory: {os.getcwd()}")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")

# Test file system access
test_dir = os.path.join('data', 'raw')
test_file = os.path.join(test_dir, 'test_file.txt')

try:
    # Create directory if it doesn't exist
    os.makedirs(test_dir, exist_ok=True)
    print(f"\nCreated directory: {os.path.abspath(test_dir)}")
    
    # Write a test file
    with open(test_file, 'w') as f:
        f.write("Test file created successfully!")
    print(f"Created test file: {os.path.abspath(test_file)}")
    
    # Verify file exists
    if os.path.exists(test_file):
        print("File system access test: SUCCESS")
    else:
        print("File system access test: FAILED - File not found")
        
except Exception as e:
    print(f"\nError during file system test: {str(e)}")
    print(f"Error type: {type(e).__name__}")
    print("\nPlease check directory permissions or try running as administrator.")

# Test NumPy and Pandas
try:
    # Create a small DataFrame
    df = pd.DataFrame({
        'x': [1, 2, 3],
        'y': [4, 5, 6]
    })
    
    # Save to CSV
    csv_path = os.path.join(test_dir, 'test_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nSuccessfully created test CSV: {os.path.abspath(csv_path)}")
    
    # Read it back
    df_read = pd.read_csv(csv_path)
    print("\nTest DataFrame:")
    print(df_read)
    
    # Test NumPy
    arr = np.array([1, 2, 3])
    print("\nNumPy test:", arr * 2)
    
except Exception as e:
    print(f"\nError during NumPy/Pandas test: {str(e)}")
    print(f"Error type: {type(e).__name__}")
