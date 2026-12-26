import numpy as np


def gaussian_mf(x, sigma, center):
    """
    Gaussian membership function
    
    Returns
        Membership degrees
    """

    x = np.asarray(x, dtype=np.float64)

    return np.exp(
        -((x - center) ** 2) /
        (2.0 * sigma ** 2))


def triangular_mf(x, a, b, c):
    """
    Triangular membership function

    Returns
        membership degrees
    """
    if not (a < b < c):
        raise ValueError("Triangle parameters must satisfy a < b < c.")

    x = np.asarray(x, dtype=np.float64)

    left = (x - a) / (b - a)
    right = (c - x) / (c - b)

    return np.maximum(
        0.0,
        np.minimum(left, right))


def input_memberships(x):
    """
    Calculate the membership degrees of one input variable
    """

    mu_low = gaussian_mf(x, sigma=0.18, center=0.0)

    mu_medium = gaussian_mf(x, sigma=0.25, center=0.5)

    mu_high = gaussian_mf(x, sigma=0.30, center=1.0)

    return np.column_stack([
        mu_low,
        mu_medium,
        mu_high])


def edge_fis(grad_x, grad_y, output_resolution=101, batch_size=2048):
    """
    Evaluate the Mamdani fuzzy inference system 

    inputs: grad_x, grad_y
    each input has three Gaussian membership functions
    low, medium, high

    The output has two triangular membership functions
    NoEdge
    Edge

    Returns
        Continuous fuzzy output map with the same shape
        as the input gradients
    """

    grad_x = np.asarray(grad_x, dtype=np.float64)
    grad_y = np.asarray(grad_y, dtype=np.float64)

    if grad_x.shape != grad_y.shape:
        raise ValueError("Input gradients must have the same shape.")

    tolerance = 1e-10

    if (
        np.any(grad_x < -tolerance)
        or np.any(grad_x > 1.0 + tolerance)
        or np.any(grad_y < -tolerance)
        or np.any(grad_y > 1.0 + tolerance)
    ):
        raise ValueError("FIS inputs must be in the interval [0, 1]")

    # remove insignificant numerical deviations
    grad_x = np.clip(grad_x, 0.0, 1.0)
    grad_y = np.clip(grad_y, 0.0, 1.0)

    original_shape = grad_x.shape

    grad_x_flat = grad_x.ravel()
    grad_y_flat = grad_y.ravel()

    n_pixels = grad_x_flat.size

    output_flat = np.zeros(n_pixels, dtype=np.float64)

    # define output universe and membership functions

    # output universe [0, 1]
    output_universe = np.linspace(
        0.0,
        1.0,
        output_resolution)

    # output membership function: NoEdge
    mf_no_edge = triangular_mf(
        output_universe,
        a=-0.416666666666667,
        b=0.0,
        c=0.600268576544315)

    # Output membership function: Edge
    mf_edge = triangular_mf(
        output_universe,
        a=0.104297224709042,
        b=1.0,
        c=1.41666666666667)

    # Process pixels in batches
    for start in range(0, n_pixels, batch_size):

        end = min(start + batch_size, n_pixels)

        gx = grad_x_flat[start:end]
        gy = grad_y_flat[start:end]

        # fuzzification
        mu_x = input_memberships(gx)
        mu_y = input_memberships(gy)


        # Rule evaluation
        
        # Low AND Low -> NoEdge
        alpha_no_edge = np.minimum(
            mu_x[:, 0],
            mu_y[:, 0])

        # Remaining eight rules
        edge_rule_strengths = []

        for i in range(3):
            for j in range(3):

                if i == 0 and j == 0:
                    continue

                activation = np.minimum(
                    mu_x[:, i],
                    mu_y[:, j])

                edge_rule_strengths.append(activation)

        # aggregation of rules
        alpha_edge = np.maximum.reduce(edge_rule_strengths)

        # Mamdani implication
        clipped_no_edge = np.minimum(
            alpha_no_edge[:, np.newaxis],
            mf_no_edge[np.newaxis, :])

        clipped_edge = np.minimum(
            alpha_edge[:, np.newaxis],
            mf_edge[np.newaxis, :])


        # maximum aggregation between output membership functions
        aggregated_output = np.maximum(
            clipped_no_edge,
            clipped_edge)


        # defuzzification
        # centroid method
        
        integrate = getattr(np, "trapezoid", np.trapezoid)

        area = integrate(
            aggregated_output,
            x=output_universe,
            axis=1)

        moment = integrate(
            aggregated_output * output_universe[np.newaxis, :],
            x=output_universe,
            axis=1)

        centroid = np.divide(
            moment,
            area,
            out=np.zeros_like(moment),
            where=area > np.finfo(np.float64).eps)

        output_flat[start:end] = centroid

    # restore original image dimensions

    output = output_flat.reshape(original_shape)

    return output