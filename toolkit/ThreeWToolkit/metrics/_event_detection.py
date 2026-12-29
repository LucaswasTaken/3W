"""SoftED metrics for the time-tolerant evaluation of event detection.

Sample-wise metrics treat a detection that is five seconds late and an
event that was never detected in the same way. SoftED replaces the
hit-or-miss decision by a degree of membership that decreases linearly
with the temporal distance between a detection and an event.

References:
    R. Salles, J. Lima, M. Reis, R. Coutinho, E. Pacitti, F. Masseglia,
    R. Akbarinia, C. Chen, J. Garibaldi, F. Porto, E. Ogasawara.
    SoftED: Metrics for soft evaluation of time series event detection.
    Computers & Industrial Engineering, 198, 110728, 2024.
    https://doi.org/10.1016/j.cie.2024.110728
"""

from dataclasses import dataclass
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, validate_call

_validate_config = ConfigDict(arbitrary_types_allowed=True)

Tolerance = Annotated[float, Field(gt=0, allow_inf_nan=False)]
ZeroDivision = Annotated[float, Field(ge=0, le=1)]


@dataclass(frozen=True)
class SoftEDResult:
    """Soft confusion matrix and the metrics derived from it.

    Attributes:
        tp: Soft true positives, the sum of the detection scores.
        fp: Soft false positives, the sum of one minus each score.
        fn: Soft false negatives, the number of events minus ``tp``.
        tn: Soft true negatives, the number of samples without an event
            minus ``fp``.
        precision: ``tp`` divided by the number of detections.
        recall: ``tp`` divided by the number of events.
        f1: Harmonic mean of ``precision`` and ``recall``.
        detection_scores: Score in [0, 1] of each detection, in
            temporal order.
    """

    tp: float
    fp: float
    fn: float
    tn: float
    precision: float
    recall: float
    f1: float
    detection_scores: np.ndarray


def _to_indicator(values: np.ndarray | pd.Series | list, name: str) -> np.ndarray:
    """Convert a per-sample indicator to a one-dimensional bool array."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if not np.isin(array, [0, 1]).all():
        raise ValueError(
            f"{name} must contain only 0/1 or boolean values, with 1 at the "
            "instant of each event. Use event_onsets to convert labels."
        )
    return array.astype(bool)


def _score_detections(
    events: np.ndarray, detections: np.ndarray, k: float
) -> np.ndarray:
    """Score each detection, given sorted sample positions.

    Implements Equations 4 to 9 of the SoftED paper: each detection is
    attributed to its closest event, and only the closest detection of
    each event keeps its membership as score.
    """
    scores = np.zeros(len(detections))
    if len(events) == 0 or len(detections) == 0:
        return scores

    # Distance to the last event before (or at) and to the first event
    # after each detection. A missing neighbor is infinitely far.
    following = np.searchsorted(events, detections, side="right")
    padded = np.concatenate(([-np.inf], events, [np.inf]))
    distance_before = detections - padded[following]
    distance_after = padded[following + 1] - detections

    # A detection halfway between two events belongs to both of them.
    to_before = distance_before <= distance_after
    to_after = distance_after <= distance_before
    detection_index = np.concatenate(
        (np.flatnonzero(to_before), np.flatnonzero(to_after))
    )
    event_index = np.concatenate((following[to_before] - 1, following[to_after]))
    distance = np.concatenate((distance_before[to_before], distance_after[to_after]))

    # Closest detection of each event. The earliest one wins a tie.
    order = np.lexsort((detection_index, distance, event_index))
    _, first = np.unique(event_index[order], return_index=True)
    representatives = order[first]
    scores[detection_index[representatives]] = np.maximum(
        1 - distance[representatives] / k, 0
    )
    return scores


@validate_call(config=_validate_config)
def event_onsets(
    labels: np.ndarray | pd.Series | list,
    normal_label: int = 0,
    include_initial: bool = False,
) -> np.ndarray:
    """
    Mark the samples in which a labeled series leaves normal operation.

    The 3W Dataset labels every sample of an event, while SoftED expects
    a single instant per event. This function converts the former into
    the latter. It works for annotated labels and for predicted ones.

    The change from a transient label (e.g. 101) to the corresponding
    steady label (e.g. 1) is not a new event. Missing labels repeat the
    last known label, so they neither create nor split events.

    In some series the first known label is already of an event, as in
    all instances of severe slugging and flow instability of the 3W
    Dataset. The beginning of that event was not recorded, so by default
    it has no onset. For predictions, use ``include_initial=True``,
    because an alarm that is on from the first sample is a detection.

    Args:
        labels: Label of each sample.
        normal_label: Label of normal operation. Default is 0.
        include_initial: Whether a series whose first known label is not
                         normal has an onset at that sample. Default is
                         False.

    Returns:
        Array of 0s and 1s with the length of ``labels``, with 1 at the
        first sample of each event.

    Raises:
        ValueError: If ``labels`` is not one-dimensional.
    """
    if np.ndim(labels) != 1:
        raise ValueError("labels must be one-dimensional.")
    series = pd.Series(labels).reset_index(drop=True).astype("Float64")
    known = series.ffill().dropna()
    abnormal = (known != normal_label).to_numpy(dtype=np.int8)
    if len(abnormal) == 0:
        return np.zeros(len(series), dtype=np.int8)
    before = 0 if include_initial else abnormal[0]
    onsets = np.zeros(len(series), dtype=np.int8)
    onsets[len(series) - len(abnormal) :] = np.diff(abnormal, prepend=before) == 1
    return onsets


@validate_call(config=_validate_config)
def softed_evaluation(
    y_true: np.ndarray | pd.Series | list,
    y_pred: np.ndarray | pd.Series | list,
    k: Tolerance = 15,
    zero_division: ZeroDivision = 0.0,
) -> SoftEDResult:
    """
    Evaluate event detections with the SoftED metrics.

    A detection at the instant of an event scores 1. The score decreases
    linearly with the distance to the event and reaches 0 at ``k``
    samples, before or after it. Each detection is attributed to its
    closest event, and each event rewards only its closest detection.
    The other detections score 0 and count as false positives.

    SoftED is symmetric: it does not reward a detection for coming
    before the event. With ``k=1`` it is equal to the usual evaluation,
    in which only detections at the exact sample count.

    Args:
        y_true: Indicator of events, with 1 at the instant of each event
                and 0 elsewhere. See ``event_onsets``.
        y_pred: Indicator of detections, in the same format.
        k: Tolerance, in samples. It should represent how far from the
           event a detection is still useful. Default is 15, the value
           adopted in the original paper.
        zero_division: Value of the precision when there are no
                       detections, of the recall when there are no
                       events, and of the F1 when there are neither.
                       Default is 0.

    Returns:
        The soft confusion matrix, the metrics and the score of each
        detection.

    Raises:
        ValueError: If inputs are not one-dimensional indicators of the
                    same length, or if ``k`` is not positive.
    """
    true_indicator = _to_indicator(y_true, "y_true")
    pred_indicator = _to_indicator(y_pred, "y_pred")
    if len(true_indicator) != len(pred_indicator):
        raise ValueError(
            "y_true and y_pred must have the same length, got "
            f"{len(true_indicator)} and {len(pred_indicator)}."
        )

    events = np.flatnonzero(true_indicator)
    detections = np.flatnonzero(pred_indicator)
    scores = _score_detections(events, detections, k)

    num_events, num_detections = len(events), len(detections)
    tp = float(scores.sum())
    fp = num_detections - tp
    total = num_events + num_detections
    return SoftEDResult(
        tp=tp,
        fp=fp,
        fn=num_events - tp,
        tn=len(true_indicator) - num_events - fp,
        precision=tp / num_detections if num_detections else zero_division,
        recall=tp / num_events if num_events else zero_division,
        f1=2 * tp / total if total else zero_division,
        detection_scores=scores,
    )


@validate_call(config=_validate_config)
def softed_precision_score(
    y_true: np.ndarray | pd.Series | list,
    y_pred: np.ndarray | pd.Series | list,
    k: Tolerance = 15,
    zero_division: ZeroDivision = 0.0,
) -> float:
    """
    Compute the SoftED precision. See ``softed_evaluation``.

    Args:
        y_true: Indicator of events, with 1 at the instant of each event.
        y_pred: Indicator of detections, in the same format.
        k: Tolerance, in samples. Default is 15.
        zero_division: Value returned when there are no detections.

    Returns:
        Soft precision.

    Raises:
        ValueError: If inputs are invalid.
    """
    return softed_evaluation(y_true, y_pred, k, zero_division).precision


@validate_call(config=_validate_config)
def softed_recall_score(
    y_true: np.ndarray | pd.Series | list,
    y_pred: np.ndarray | pd.Series | list,
    k: Tolerance = 15,
    zero_division: ZeroDivision = 0.0,
) -> float:
    """
    Compute the SoftED recall. See ``softed_evaluation``.

    Args:
        y_true: Indicator of events, with 1 at the instant of each event.
        y_pred: Indicator of detections, in the same format.
        k: Tolerance, in samples. Default is 15.
        zero_division: Value returned when there are no events.

    Returns:
        Soft recall.

    Raises:
        ValueError: If inputs are invalid.
    """
    return softed_evaluation(y_true, y_pred, k, zero_division).recall


@validate_call(config=_validate_config)
def softed_f1_score(
    y_true: np.ndarray | pd.Series | list,
    y_pred: np.ndarray | pd.Series | list,
    k: Tolerance = 15,
    zero_division: ZeroDivision = 0.0,
) -> float:
    """
    Compute the SoftED F1 score. See ``softed_evaluation``.

    Args:
        y_true: Indicator of events, with 1 at the instant of each event.
        y_pred: Indicator of detections, in the same format.
        k: Tolerance, in samples. Default is 15.
        zero_division: Value returned when there are neither events nor
                       detections.

    Returns:
        Soft F1 score.

    Raises:
        ValueError: If inputs are invalid.
    """
    return softed_evaluation(y_true, y_pred, k, zero_division).f1
