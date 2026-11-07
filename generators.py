#Purpose: Produce the data the scoring operators will grade and the "answer key."
#Matplotlib --> Check that the data looks correctly distributed and that the answer key is correct.

#For one view, the generator should output:
#1. data, shape (T, N, 2): every point's 2D position at every checkpoint
#2. labels, shape (N,): what each point is (ordinary, wanderer, or outlier) for example as integer codes 
    #AUROC needs it to check whether a score ranked the planeted points above the ordinary ones. The pilot doesn't have anything to measure against otherwise.

import numpy as np
import matplotlib.pyplot as plt

T = 6 #Number of checkpoints
d = 2 #Number of dimensions
cluster_number = 3 #Number of clusters
cluster_points = 50 #Number of points per cluster
spread = 0.3 #Spread of points around cluster center

def make_s1(view):
    layout_rng = np.random.default_rng(0)
    noise_rng = np.random.default_rng(view+1)

    center1 = np.array([0.0, 0.0])
    center2 = np.array([2.0, -5.0])
    center3 = np.array([2.0, 3.0])

    jitter_scale = 0.1 #Jitter to add to each point
    jitter_offsets= noise_rng.normal(0, jitter_scale, size=(T, cluster_number * cluster_points, d)) #Jitter offsets for each point at each checkpoint

    cluster1 = center1 + layout_rng.normal(0, spread, size=(cluster_points, d))   # 50 points, spread 0.3
    cluster2 = center2 + layout_rng.normal(0, spread, size=(cluster_points, d))   # 50 points, spread 0.3
    cluster3 = center3 + layout_rng.normal(0, spread, size=(cluster_points, d))   # 50 points, spread 0.3

    start = np.concatenate([cluster1, cluster2, cluster3], axis=0) #Combine the three clusters into one array of shape (150, 2)

    data = start + jitter_offsets #Add jitter to each point at each checkpoint
    labels = np.zeros(cluster_number * cluster_points, dtype=int) #Initialize labels array of shape (150,)
    return(data, labels)

#Scoring takes data and returns one score per point. 
#AUROC takes those scores plus labels.
#Matplotlib reads data and maybe colors points by labels.