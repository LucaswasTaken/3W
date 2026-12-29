from ._classification import (
    accuracy_score,
    balanced_accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
)

from ._event_detection import (
    SoftEDResult,
    event_onsets,
    softed_evaluation,
    softed_f1_score,
    softed_precision_score,
    softed_recall_score,
)

from ._regression import explained_variance_score

__all__ = [
    "accuracy_score",
    "balanced_accuracy_score",
    "average_precision_score",
    "precision_score",
    "recall_score",
    "f1_score",
    "roc_auc_score",
    "matthews_corrcoef",
    "SoftEDResult",
    "event_onsets",
    "softed_evaluation",
    "softed_precision_score",
    "softed_recall_score",
    "softed_f1_score",
    "explained_variance_score",
]
