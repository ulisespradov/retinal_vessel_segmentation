import numpy as np
from skimage.filters import gabor
from processing import normalize_response


def gabor_response(
    image,
    fov_mask=None,
    frequencies=(0.08, 0.12, 0.16),
    n_orientations=12
):
    """
    Compute a multi-orientation, multi-frequency Gabor response
    """    
    orientations = np.linspace(0, np.pi, n_orientations, endpoint=False)

    response = np.zeros_like(image, dtype=np.float32)

    for frequency in frequencies:

        for theta in orientations:

            real, imag = gabor(image, frequency=frequency, theta=theta)
            magnitude = np.sqrt(real**2 + imag**2)
            response = np.maximum(response, magnitude)

    return normalize_response(response, fov_mask)
