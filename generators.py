#Purpose: Produce the data the scoring operators will grade and the "answer key."
#Matplotlib --> Check that the data looks correctly distributed and that the answer key is correct.

#For one view, the generator should output:
#1. data, shape (T, N, 2): every point's 2D position at every checkpoint
#2. labels, shape (N,): what each point is (ordinary, wanderer, or outlier) for example as integer codes 
    #AUROC needs it to check whether a score ranked the planeted points above the ordinary ones. The pilot doesn't have anything to measure against otherwise.


import numpy as np
import matplotlib.pyplot as plt

layout_rng = np.random.default_rng(0)
center = np.array([0.0, 0.0])
start = center + layout_rng.normal(0, 0.3, size=(50, 2))   # 50 points, spread 0.3

#Scoring takes data and returns one score per point. 
#AUROC takes those scores plus labels.
#Matplotlib reads data and maybe colors points by labels.