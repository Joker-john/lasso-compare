import numpy as np


def soft_thresholding(z, threshold):
    return np.sign(z) * np.maximum(np.abs(z) - threshold, 0.0)
