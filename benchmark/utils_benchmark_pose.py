"""AUC of pose errors for pose benchmarking."""

import numpy as np

# NumPy 2.0 renamed trapz to trapezoid, and 2.4 dropped the old name.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def compute_recall(errors):
    """Compute the recall for the errors. From Pixel-Perfect SfM.

    Args:
        errors: numpy array or errors.

    Returns:
        errors: sorted errors.
        recall: recall for each.
    """
    num_elements = len(errors)
    sort_idx = np.argsort(errors)
    errors = np.array(errors.copy())[sort_idx]
    recall = (np.arange(num_elements) + 1) / num_elements  # cumsum accuracy?
    return errors, recall


def compute_AUC(errors, thresholds, min_error=None):
    """Compute the AUC for one array of errors. From Pixel-Perfect SfM.

    Args:
        errors: numpy array or errors.
        thresholds: list of thresholds for the AUC computation.
        min_error: minimum error to consider.

    Returns:
        aucs: list with the AUC values for each threshold.

    Note:
        - It is computed as the defined integral of the recall over the error.
    """
    n_errors = len(errors)

    errors, recall = compute_recall(errors)

    if min_error is not None:
        min_index = np.searchsorted(errors, min_error, side="right")
        min_score = min_index / n_errors
        recall = np.r_[min_score, min_score, recall[min_index:]]
        errors = np.r_[0, min_error, errors[min_index:]]
    else:
        recall = np.r_[0, recall]
        errors = np.r_[0, errors]

    aucs = []
    for t in thresholds:  # [1,3,5]
        last_index = np.searchsorted(
            errors, t, side="right"
        )  # index of the first element >= t
        r = np.r_[recall[:last_index], recall[last_index - 1]]  # error < t
        e = np.r_[errors[:last_index], t]
        auc = _trapezoid(r, x=e) / t  # ?
        aucs.append(auc * 100)
    return aucs
