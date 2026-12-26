from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "DRIVE"


def load_sample(image_id, split="training"):
    """
    Load an image from DRIVE
    image_id : image identifier
    split : dataset split: 'training' or 'test'

    Returns
        Original RGB image, FOV mask and manual annotation
    """

    if split == "training":

        if not 21 <= image_id <= 40:
            raise ValueError("Training IDs must be between 21 and 40")

        image_name = f"{image_id}_training.tif"
        mask_name = f"{image_id}_training_mask.gif"
        manual_name = f"{image_id}_manual1.gif"

    elif split == "test":

        if not 1 <= image_id <= 20:
            raise ValueError("Test IDs must be between 1 and 20")

        image_name = f"{image_id:02d}_test.tif"
        mask_name = f"{image_id:02d}_test_mask.gif"
        manual_name = None

    else:
        raise ValueError("split must be 'training' or 'test'")

    # file paths
    image_path = DATA_PATH / split / "images" / image_name
    mask_path = DATA_PATH / split / "mask" / mask_name

    # load image and FOV mask
    image = Image.open(image_path).convert("RGB")
    fov_mask = Image.open(mask_path).convert("L")

    # load manual annotation (training only)
    manual = None

    if manual_name is not None:

        manual_path = DATA_PATH / split / "1st_manual" / manual_name

        if not manual_path.exists():
            raise FileNotFoundError(manual_path)

        manual = Image.open(manual_path).convert("L")

    return {"image": image, "fov_mask": fov_mask, "manual": manual}


