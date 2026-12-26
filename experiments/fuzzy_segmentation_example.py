import numpy as np
from image_reader import load_sample
from processing import prepare_image, apply_clahe, binarize_response, apply_post
from fuzzy import fuzzy_edge_map
from evaluation.metrics import segmentation_metrics
from visualization import compare_segmentation


# Configuration for experiment on a single image
SAMPLE_ID = 21
CLAHE_CLIP_LIMIT = 0.01
OUTPUT_RESOLUTION = 101
BATCH_SIZE = 2048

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

# Fuzzy-logic-based edge detector
edge_map = fuzzy_edge_map(
    green_clahe,
    output_resolution=OUTPUT_RESOLUTION,
    batch_size=BATCH_SIZE)

# binarization
fuzzy_binary = binarize_response(edge_map, fov_mask=fov_mask)

# morphological post-processing
fuzzy_vessels = apply_post(fuzzy_binary, fov_mask)

# evaluation
metrics = segmentation_metrics(
    y_true=manual_mask,
    y_pred=fuzzy_vessels,
    fov_mask=fov_mask)

# Results
print(f"Image ID: {SAMPLE_ID}")
print("\nSegmentation metrics:")

for metric, value in metrics.items():
    if isinstance(value, (int, float, np.integer, np.floating)):
        print(f"{metric}: {value:.6f}")


# visualize 
compare_segmentation(sample, fuzzy_vessels, method="Fuzzy")
