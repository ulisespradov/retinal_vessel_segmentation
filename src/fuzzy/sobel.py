import numpy as np
from scipy.signal import convolve2d


def sobel_gradients(image):
    """
    Compute horizontal and vertical image gradients using Sobel operators
    image : grayscale image

    Returns
        Ix : horizontal gradient
        Iy : vertical gradient
    """

    image = np.asarray(image, dtype=np.float64)

    # sobel kernel
    sobel = np.array([
        [1,  2,  1],
        [0,  0,  0],
        [-1, -2, -1]
    ], dtype=np.float64) / 8.0

    # horizontal and vertical Sobel operators
    Gx = sobel.T
    Gy = Gx.T

    # convolution 
    Ix = convolve2d(
        image,
        Gx,
        mode="same",
        boundary="fill",
        fillvalue=0)

    Iy = convolve2d(
        image,
        Gy,
        mode="same",
        boundary="fill",
        fillvalue=0)

    return Ix, Iy


def normalize_minmax(image):
    image = np.asarray(image, dtype=np.float64)

    if not np.all(np.isfinite(image)):
        raise ValueError("Input contains invalid values.")

    min_value = np.min(image)
    max_value = np.max(image)

    # Avoid division by zero for constant arrays
    if max_value == min_value:
        return np.zeros_like(image)

    normalized = ((image - min_value) / (max_value - min_value))

    return normalized


def normalize_gradients(Ix, Iy):

    Ix = np.asarray(Ix, dtype=np.float64)
    Iy = np.asarray(Iy, dtype=np.float64)

    # Absolute values
    Ix_abs = np.abs(Ix)
    Iy_abs = np.abs(Iy)

    # Independent min-max normalization
    Ix_norm = normalize_minmax(Ix_abs)
    Iy_norm = normalize_minmax(Iy_abs)

    return Ix_norm, Iy_norm