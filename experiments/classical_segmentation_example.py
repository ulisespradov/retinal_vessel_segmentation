import numpy as np
from image_reader import load_sample
from processing import prepare_image, apply_clahe, binarize_response
from classical import frangi_response, gabor_response, morphological_response
from evaluation.metrics import segmentation_metrics
from visualization import compare_segmentation


# Configuration for experiment on a single image
SAMPLE_ID = 21
CLAHE_CLIP_LIMIT = 0.01

# Load DRIVE sample
sample = load_sample(SAMPLE_ID, split="training")

image = np.asarray(sample["image"])
fov_mask = np.asarray(sample["fov_mask"]) > 0
manual_mask = np.asarray(sample["manual"]) > 0


# Preprocessing
# extract green channel and normalize intensities
green = prepare_image(image)

# Apply CLAHE
green_clahe = apply_clahe(green, fov_mask=fov_mask, clip_limit=CLAHE_CLIP_LIMIT)


# Classical methods
methods = {
    "Frangi": frangi_response,
    "Gabor": gabor_response,
    "Morphological": morphological_response
    }

# Execute experiment

results = {}

for method_name, method_function in methods.items():
    # vessel response map
    response_map = method_function(green_clahe)

    # binarization
    binary_mask = binarize_response(response_map, fov_mask=fov_mask)

    # evaluation
    metrics = segmentation_metrics(
        y_true=manual_mask,
        y_pred=binary_mask,
        fov_mask=fov_mask)

    # Store results
    results[method_name] = {
        "response": response_map,
        "segmentation": binary_mask,
        "metrics": metrics}

    # Display results

    print(f"\n========== {method_name.upper()} ==========")

    print(f"Image ID: {SAMPLE_ID}")
    print("\nSegmentation metrics:")

    for metric, value in metrics.items():

        if isinstance(value, (int, float, np.integer, np.floating)):
            print(f"{metric}: {value:.6f}")

    # Visualization

    compare_segmentation(
        sample,
        binary_mask,
        method=method_name)
