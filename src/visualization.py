import numpy as np
import matplotlib.pyplot as plt


    
def show_channels(sample, figsize=(11, 10)):
    """
    Displays the original image, 
    together with red, blue and green channels
    """
    image = np.asarray(sample["image"])
    
    # channels 
    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]
    
    fig, ax = plt.subplots(2, 2, figsize=figsize)
    
    ax[0,0].imshow(image)
    ax[0,0].set_title("Original image")
    
    ax[0,1].imshow(red, cmap="gray")
    ax[0,1].set_title("Red channel")
    
    ax[1,0].imshow(green, cmap="gray")
    ax[1,0].set_title("Green channel")
    
    ax[1,1].imshow(blue, cmap="gray")
    ax[1,1].set_title("Blue channel")
    
    for a in ax.ravel():
        a.axis("off")
    
    plt.tight_layout()
    plt.show()
    

def show_sample(sample, figsize=(15, 10)):
    """
    Display the original image, green channel,
    FOV mask and manual vessel annotation
    """
    image = np.asarray(sample["image"])
    fov_mask = np.asarray(sample["fov_mask"])
    manual = sample["manual"]

    # green channel
    green = image[:, :, 1]

    # convert masks into binary arrays
    fov_binary = fov_mask > 0

    fig, ax = plt.subplots(2, 3, figsize=figsize)

    ax[0, 0].imshow(image)
    ax[0, 0].set_title("Original RGB image")

    ax[0, 1].imshow(green, cmap="gray")
    ax[0, 1].set_title("Green channel")

    ax[0, 2].imshow(fov_binary, cmap="gray")
    ax[0, 2].set_title("Field of View")

    # manual annotation, if available
    if manual is not None:

        manual = np.asarray(manual)
        manual_binary = manual > 0

        ax[1, 0].imshow(manual_binary, cmap="gray")
        ax[1, 0].set_title("Manual annotation")

        # Annotation overlay
        ax[1, 1].imshow(green, cmap="gray")
        ax[1, 1].imshow(
            np.ma.masked_where(~manual_binary, manual_binary),
            cmap="winter", alpha=0.6)
        ax[1, 1].set_title("Vessel annotation overlay")

    else:
        ax[1, 0].set_title("Manual annotation unavailable")
        ax[1, 1].set_visible(False)

    # FOV overlay
    ax[1, 2].imshow(green, cmap="gray")
    ax[1, 2].imshow(
        np.ma.masked_where(~fov_binary, fov_binary),
        cmap="viridis", alpha=0.25)
    ax[1, 2].set_title("FOV overlay")

    for a in ax.ravel():
        a.axis("off")

    plt.tight_layout()
    plt.show()
    
def vessel_contrast(sample, figsize=(25, 10)):
    """
    Visualize the intensity contrast between retinal vessels
    and background using the manual annotation
    Analysis is restricted to the FOV
    """
    image = np.asarray(sample["image"])
    fov_mask = np.asarray(sample["fov_mask"])
    manual = np.asarray(sample["manual"])

    fov = fov_mask > 0
    vessels = manual > 0

    # ensure that vessel and background pixels are inside FOV
    vessel_pixels = vessels & fov
    background_pixels = (~vessels) & fov

    channels = {
        "Red": image[:, :, 0],
        "Green": image[:, :, 1],
        "Blue": image[:, :, 2]}


    # plot intensity distributions
    fig, ax = plt.subplots(1, 3, figsize=figsize)

    for axis, (name, channel) in zip(ax, channels.items()):

        vessel_values = channel[vessel_pixels]
        background_values = channel[background_pixels]

        axis.hist(background_values, bins=100, 
                  density=True, alpha=0.5, label="Background")

        axis.hist(vessel_values, bins=100,
            density=True, alpha=0.5,label="Vessels")

        axis.set_title(f"{name} channel")
        axis.set_xlabel("Intensity")
        axis.set_ylabel("Density")
        axis.legend()

    plt.tight_layout()
    plt.show()
    
    
def compare_segmentation(sample, segmentation, method, figsize=(15, 10)):
    """
    Visually compares the produced segmentation with ground truth
    """
    image = np.asarray(sample["image"])
    manual = sample["manual"]
    
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    
    ax[0].imshow(image, cmap="gray")
    ax[0].set_title("Input image")
    
    ax[1].imshow(segmentation, cmap="gray")
    ax[1].set_title(f"{method} segmentation")
    
    ax[2].imshow(manual, cmap="gray")
    ax[2].set_title("Ground truth")
    
    for a in ax.ravel():
        a.axis("off")
    
    plt.tight_layout()
    plt.show()

    
