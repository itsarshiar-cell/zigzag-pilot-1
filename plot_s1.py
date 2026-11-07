import matplotlib.pyplot as plt
import numpy as np
from generators import make_s1

plt.rcParams["font.size"] = 10

def plot_s1(view):
    data, labels = make_s1(view)
    T, N, d = data.shape

    x_min = np.min(data[:, :, 0])  # Minimum x-value across all checkpoints and points
    x_max = np.max(data[:, :, 0])  # Maximum x-value across all checkpoints and points
    y_min = np.min(data[:, :, 1])  # Minimum y-value across all checkpoints and points
    y_max = np.max(data[:, :, 1])  # Maximum y-value across all checkpoints and points
    margin = 0.5  # Margin to add around the plot

    plt.figure(figsize=(11, 4))
    for t in range(T):
        plt.subplot(1, 6, t + 1)
        plt.scatter(data[t, :, 0], data[t, :, 1], c=labels, cmap='viridis', s=10)
        plt.title(f'Checkpoint {t + 1}')
        plt.xlim(x_min - margin, x_max + margin)
        plt.ylim(y_min - margin, y_max + margin)
        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')
        plt.gca().set_aspect('equal')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_s1(view=0)  # Change the view number to generate different datasets
