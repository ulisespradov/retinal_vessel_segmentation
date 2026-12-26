import numpy as np
from skimage.morphology import black_tophat
from processing import normalize_response


def linear_structure(length, angle, width=1):
    """
    Create a linear structuring element
    Vessels are long and relatively narrow structures

    length : length of the line.
    angle : orientation in radians
    width : approximate line thickness
    """

    radius = length // 2

    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]

    along = x * np.cos(angle) + y * np.sin(angle)
    across = -x * np.sin(angle) + y * np.cos(angle)

    footprint = (
        (np.abs(along) <= length / 2) &
        (np.abs(across) <= width / 2))

    return footprint


def morphological_response(
    image,
    fov_mask=None,
    lengths=(9, 15, 21),
    n_orientations=12,
    width=1
):
    """
    Compute a multi-scale, multi-orientation
    morphological Black Top-Hat response
    """

    orientations = np.linspace(0, np.pi, n_orientations, endpoint=False)

    response = np.zeros_like(image, dtype=np.float32)

    for length in lengths:

        for angle in orientations:

            footprint = linear_structure(
                length=length,
                angle=angle,
                width=width)

            current = black_tophat(image, footprint=footprint)
            response = np.maximum(response, current)

    return normalize_response(response, fov_mask)
