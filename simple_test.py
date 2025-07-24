import sys
import os
from pathlib import Path

print("=== Python Environment Test ===")
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")
print(f"Working directory: {os.getcwd()}")
print(f"Project root: {Path().absolute()}")

# Test file operations
test_file = Path("test_file.txt")
try:
    with open(test_file, 'w') as f:
        f.write("Test successful!")
    print(f"\nSuccessfully wrote to {test_file}")
    os.remove(test_file)
    print(f"Successfully removed {test_file}")
except Exception as e:
    print(f"\nFile operation failed: {e}")

print("\n=== Test Complete ===")
