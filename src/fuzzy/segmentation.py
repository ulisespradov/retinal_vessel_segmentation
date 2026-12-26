from .sobel import sobel_gradients, normalize_gradients
from .edge_fis import edge_fis

def fuzzy_edge_map(image, output_resolution=101, batch_size=2048):
    """
    Generate a continuous fuzzy edge response map

    Pipeline:
        1. sobel gradient computation
        2. absolute gradient values
        3. min-max normalization
        4. Mamdani fuzzy inference system

    
    image is supposed to be a preprocessed grayscale image
    """
    # sobel gradients
    Ix, Iy = sobel_gradients(image)
    Ix_norm, Iy_norm = normalize_gradients(Ix, Iy)

    # fuzzy inference system
    edge_map = edge_fis(
        Ix_norm,
        Iy_norm,
        output_resolution=output_resolution,
        batch_size=batch_size)

    return edge_map