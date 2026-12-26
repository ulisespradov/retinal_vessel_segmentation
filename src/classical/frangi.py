from skimage.filters import frangi
from processing import normalize_response


def frangi_response(
    image,
    fov_mask=None,
    sigmas=(1, 2, 3, 4),
    alpha=0.5,
    beta=0.5,
    gamma=None
):
    """
    Compute the Frangi vesselness response
    """

    response = frangi(
        image,
        sigmas=sigmas,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        black_ridges=True)

    return normalize_response(response, fov_mask)
