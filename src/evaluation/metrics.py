import numpy as np



def _prepare_masks(y_true, y_pred, fov_mask=None, threshold=0.5):
    """
    Convert ground truth and predictions into binary masks
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    true_binary = y_true > 0
    pred_binary = y_pred >= threshold

    if fov_mask is not None:

        fov_mask = np.asarray(fov_mask)

        valid_pixels = fov_mask > 0

        true_binary = true_binary[valid_pixels]
        pred_binary = pred_binary[valid_pixels]

    else:
        true_binary = true_binary.ravel()
        pred_binary = pred_binary.ravel()

    return true_binary, pred_binary


def _confusion_counts(y_true, y_pred):
    """Calculate the four elements of the confusion matrix"""

    tp = np.sum(y_true & y_pred)
    tn = np.sum(~y_true & ~y_pred)
    fp = np.sum(~y_true & y_pred)
    fn = np.sum(y_true & ~y_pred)

    return tp, tn, fp, fn


def _safe_divide(numerator, denominator):
    """Return zero when the denominator is zero."""

    if denominator == 0:
        return 0.0

    return numerator / denominator


# Segmentation metrics


def segmentation_metrics(y_true, y_pred, fov_mask=None, threshold=0.5):
    """
    Evaluate a binary segmentation against its ground truth

    y_true : manual annotation
    y_pred : predicted segmentation
    fov_mask : pixels outside the FOV are excluded
    threshold : threshold used to binarize predictions
    """
    true_binary, pred_binary = _prepare_masks(y_true, y_pred, fov_mask, threshold)

    tp, tn, fp, fn = _confusion_counts(true_binary, pred_binary)

    # Basic metrics
    accuracy = _safe_divide(tp + tn, 
                            tp + tn + fp + fn)
    
    sensitivity = _safe_divide(tp, 
                               tp + fn)
    
    specificity = _safe_divide(tn, 
                               tn + fp)
    
    precision = _safe_divide(tp, 
                             tp + fp)

    # dice coefficient
    dice = _safe_divide(2 * tp, 
                        2 * tp + fp + fn)

    # intersection over union
    iou = _safe_divide(tp, 
                       tp + fp + fn)

    # balanced accuracy
    balanced_accuracy = (sensitivity + specificity) / 2


    return {
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "dice": float(dice),
        "f1_score": float(dice),
        "iou": float(iou),
        "balanced_accuracy": float(balanced_accuracy),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn)
}


def dice_score(y_true, y_pred, fov_mask=None, threshold=0.5):
    """Calculate the Dice coefficient"""
    return segmentation_metrics(y_true, y_pred, fov_mask, threshold)["dice"]


def sensitivity(y_true, y_pred, fov_mask=None, threshold=0.5):
    """Calculate sensitivity"""
    return segmentation_metrics(y_true, y_pred, fov_mask, threshold)["sensitivity"]


def specificity(y_true, y_pred, fov_mask=None, threshold=0.5):
    """Calculate specificity"""
    return segmentation_metrics(y_true, y_pred, fov_mask, threshold)["specificity"]


def precision(y_true, y_pred, fov_mask=None, threshold=0.5):
    """Calculate precision"""

    return segmentation_metrics(y_true, y_pred, fov_mask, threshold)["precision"]
