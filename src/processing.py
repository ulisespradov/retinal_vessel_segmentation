import numpy as np
from skimage.exposure import equalize_adapthist
from skimage.filters import threshold_otsu
from skimage.morphology import thin, closing

# Contains methods for pre- and post- processing of images

def prepare_image(image):
    """
    Convert an RGB or grayscale image into a float grayscale image
    The green channel is selected and intensity values 
    are converted to the [0, 1] range
    """
    image = np.asarray(image)

    if image.ndim == 3:
        
        if image.shape[2] < 3:
            raise ValueError("Expected an RGB image")

        image = image[:, :, 1]

    image = image.astype(np.float32)

    if image.min() < 0:
        raise ValueError("Image intensities cannot be negative")

    if image.max() > 1:
        image = image / 255.0

    return image




def apply_clahe(image, fov_mask=None, clip_limit=0.01, kernel_size=None, nbins=256):
    """
    Apply Contrast Limited Adaptive Histogram Equalization

    image : grayscale image with intensities in [0, 1]
    fov_mask : field of View mask
    clip_limit : contrast limiting parameter
    kernel_size : size of local regions 
    nbins : number of histogram bins
    """

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("CLAHE expects a grayscale image.")

    if image.min() < 0 or image.max() > 1:
        raise ValueError("Image intensities must be in [0, 1]")

    if fov_mask is not None:
        fov_mask = np.asarray(fov_mask)
        valid = fov_mask > 0

        if not np.any(valid):
            raise ValueError("FOV mask contains no valid pixels")

    else:
        valid = np.ones(image.shape, dtype=bool)

    # CLAHE
    enhanced = equalize_adapthist(
        image,
        kernel_size=kernel_size,
        clip_limit=clip_limit,
        nbins=nbins)

    # exclude pixels outside the FOV
    enhanced[~valid] = 0
    return enhanced.astype(np.float32)



def normalize_response(response, fov_mask=None):
    """
    Normalize a filter response to [0, 1]
    Pixels outside the FOV are set to zero
    """

    response = np.asarray(response, dtype=np.float32)

    if fov_mask is not None:
        fov_mask = np.asarray(fov_mask)

        valid = fov_mask > 0

    else:
        valid = np.ones(response.shape, dtype=bool)

    result = np.zeros_like(response)
    values = response[valid]

    scale = np.percentile(values, 99.5)

    if scale > 0:
        result[valid] = np.clip(values / scale, 0, 1)

    return result



def binarize_response(response, fov_mask=None, threshold=None):
    """
    Convert a continuous response into a binary segmentation
    If threshold is None, Otsu's method is used
    """

    response = np.asarray(response, dtype=np.float32)

    if fov_mask is not None:
        fov_mask = np.asarray(fov_mask)
        valid = fov_mask > 0

    else:
        valid = np.ones(response.shape, dtype=bool)

    if not np.any(valid):
        raise ValueError("FOV mask contains no valid pixels")

    if threshold is None:
        values = response[valid]

        if np.all(values == values[0]):
            threshold = values[0]
        else:
            threshold = threshold_otsu(values)

    segmentation = (response >= threshold) & valid

    return segmentation


def apply_post(binary_response, fov_mask):
    """
    Apply morphological post-processing to a binary 
    segmentation produced by a fuzzy-based edge detector
    """
    binary_inside_fov = binary_response & fov_mask
        
    # thicken binary objects
    thickened = ~thin(~binary_inside_fov, max_num_iter=2)

    # morphological closing
    # A 3x3 square structuring element
    footprint = np.ones((3, 3), dtype=bool)
    result = closing(thickened, footprint=footprint)

    result = result.astype(np.uint8)

    return result
