import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("✅ Pandas version:", pd.__version__)
print("✅ NumPy version:", np.__version__)

# Test basic functionality
data = pd.DataFrame({'test': [1, 2, 3]})
print("✅ Basic pandas test:", data.sum().values[0])

print("🎉 All dependencies working correctly!")