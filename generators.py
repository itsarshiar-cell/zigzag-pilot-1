import numpy as np
import matplotlib.pyplot as plt

layout_rng = np.random.default_rng(0)
center = np.array([0.0, 0.0])
start = center + layout_rng.normal(0, 0.3, size=(50, 2))   # 50 points, spread 0.3