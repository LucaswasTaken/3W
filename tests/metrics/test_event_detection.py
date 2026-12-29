"""Tests for the SoftED event detection metrics."""

import numpy as np
import pandas as pd
import pytest

from ThreeWToolkit.metrics import (
    SoftEDResult,
    event_onsets,
    f1_score,
    precision_score,
    recall_score,
    softed_evaluation,
    softed_f1_score,
    softed_precision_score,
    softed_recall_score,
)


def indicator(positions: list[int], length: int = 10_000) -> np.ndarray:
    """Build a per-sample indicator with 1 at the given positions."""
    values = np.zeros(length, dtype=int)
    values[positions] = 1
    return values


def scores_from_paper(events: list[int], detections: list[int], k: float) -> np.ndarray:
    """Literal and slow transcription of Equations 4 to 9 of the paper."""

    def membership(detection: int, event: int) -> float:
        return max(
            min((detection - (event - k)) / k, ((event + k) - detection) / k), 0.0
        )

    scores = np.zeros(len(detections))
    for event in events:
        attributed = []
        for index, detection in enumerate(detections):
            value = membership(detection, event)
            if value > 0 and value == max(membership(detection, e) for e in events):
                attributed.append((value, index))
        if attributed:
            best_value = max(value for value, _ in attributed)
            best_index = min(i for value, i in attributed if value == best_value)
            scores[best_index] = best_value
    return scores


class TestEventOnsets:
    def test_transient_and_steady_labels_are_one_event(self):
        """A 3W instance goes from normal to transient to steady state."""
        labels = [0, 0, 101, 101, 1, 1, 1]
        np.testing.assert_array_equal(event_onsets(labels), [0, 0, 1, 0, 0, 0, 0])

    def test_event_after_return_to_normal(self):
        """Each departure from normal operation is a new event."""
        np.testing.assert_array_equal(
            event_onsets([0, 4, 4, 0, 0, 4]), [0, 1, 0, 0, 0, 1]
        )

    @pytest.mark.parametrize(
        "labels,position", [([3, 3, 0, 3], 0), ([np.nan, np.nan, 4, 4, 0, 4], 2)]
    )
    def test_series_starting_abnormal(self, labels: list, position: int):
        """An event without a recorded beginning has no onset by default."""
        expected = np.zeros(len(labels), dtype=int)
        expected[-1] = 1
        np.testing.assert_array_equal(event_onsets(labels), expected)

        expected[position] = 1
        np.testing.assert_array_equal(
            event_onsets(labels, include_initial=True), expected
        )

    @pytest.mark.parametrize("include_initial", [False, True])
    def test_series_starting_normal(self, include_initial: bool):
        """The option only affects series that start abnormal."""
        np.testing.assert_array_equal(
            event_onsets([np.nan, 0, 0, 1], include_initial=include_initial),
            [0, 0, 0, 1],
        )

    @pytest.mark.parametrize(
        "labels",
        [
            [np.nan, 0, np.nan, 1, np.nan, 1],
            pd.Series([None, 0, None, 1, None, 1], dtype="Int16"),
            pd.Series([None, 0, None, 1, None, 1], index=range(50, 56)),
        ],
    )
    def test_missing_labels(self, labels: list | pd.Series):
        """Missing labels neither create nor split events."""
        np.testing.assert_array_equal(event_onsets(labels), [0, 0, 0, 1, 0, 0])

    def test_custom_normal_label(self):
        """The label of normal operation can be changed."""
        np.testing.assert_array_equal(
            event_onsets([9, 9, 0, 0], normal_label=9), [0, 0, 1, 0]
        )

    def test_no_event_and_empty(self):
        """Series without events have no onsets."""
        assert event_onsets([0, 0, 0]).sum() == 0
        assert event_onsets([np.nan, np.nan]).tolist() == [0, 0]
        assert len(event_onsets([])) == 0

    def test_input_is_unchanged(self):
        """The labels passed by the user are not modified."""
        labels = pd.Series([np.nan, 0.0, 101.0, np.nan])
        original = labels.copy()
        event_onsets(labels)
        pd.testing.assert_series_equal(labels, original)

    def test_rejects_two_dimensions(self):
        """Only one label per sample is accepted."""
        with pytest.raises(ValueError, match="one-dimensional"):
            event_onsets(np.zeros((3, 2)))


class TestSoftedEvaluation:
    def test_worked_example(self):
        """Two events, one good, one fair and one spurious detection."""
        result = softed_evaluation(
            indicator([1000, 5000]), indicator([1010, 3000, 5060]), k=100
        )

        assert isinstance(result, SoftEDResult)
        np.testing.assert_allclose(result.detection_scores, [0.9, 0.0, 0.4])
        assert result.tp == pytest.approx(1.3)
        assert result.fp == pytest.approx(1.7)
        assert result.fn == pytest.approx(0.7)
        assert result.tn == pytest.approx(10_000 - 2 - 1.7)
        assert result.precision == pytest.approx(1.3 / 3)
        assert result.recall == pytest.approx(1.3 / 2)
        assert result.f1 == pytest.approx(2 * 1.3 / 5)

    @pytest.mark.parametrize(
        "offset,expected",
        [(0, 1.0), (5, 0.95), (50, 0.5), (99, 0.01), (100, 0.0), (101, 0.0)],
    )
    def test_membership_is_linear_and_symmetric(self, offset: int, expected: float):
        """Early and late detections at the same distance score the same."""
        event = indicator([1000])
        late = softed_evaluation(event, indicator([1000 + offset]), k=100)
        early = softed_evaluation(event, indicator([1000 - offset]), k=100)
        assert late.tp == pytest.approx(expected)
        assert early.tp == pytest.approx(expected)

    def test_only_closest_detection_is_rewarded(self):
        """Repeated detections of one event are false positives."""
        result = softed_evaluation(
            indicator([1000]), indicator([990, 1005, 1020]), k=100
        )
        np.testing.assert_allclose(result.detection_scores, [0.0, 0.95, 0.0])
        assert result.fn == pytest.approx(0.05)

    def test_detection_is_not_reassigned_to_farther_event(self):
        """A detection competes only for its closest event.

        Both detections are closer to the event at 1000. The one at 1040
        is within the tolerance of the event at 1090, but does not
        represent it.
        """
        result = softed_evaluation(
            indicator([1000, 1090]), indicator([1000, 1040]), k=100
        )
        np.testing.assert_allclose(result.detection_scores, [1.0, 0.0])

    def test_detection_between_two_events(self):
        """An equidistant detection has a single score."""
        result = softed_evaluation(indicator([1000, 1100]), indicator([1050]), k=100)
        np.testing.assert_allclose(result.detection_scores, [0.5])
        assert result.recall == pytest.approx(0.25)

    def test_equidistant_detection_represents_the_free_event(self):
        """A tie belongs to both events, so it may represent either."""
        result = softed_evaluation(
            indicator([1000, 1100]), indicator([1000, 1050]), k=100
        )
        np.testing.assert_allclose(result.detection_scores, [1.0, 0.5])

    def test_tied_detections(self):
        """The earliest of two equally distant detections is rewarded."""
        result = softed_evaluation(indicator([1000]), indicator([990, 1010]), k=100)
        np.testing.assert_allclose(result.detection_scores, [0.9, 0.0])

    @pytest.mark.parametrize("seed", range(20))
    def test_matches_equations_of_the_paper(self, seed: int):
        """Random crowded series agree with the literal equations."""
        rng = np.random.default_rng(seed)
        length = 120
        y_true = (rng.random(length) < rng.uniform(0, 0.3)).astype(int)
        y_pred = (rng.random(length) < rng.uniform(0, 0.3)).astype(int)
        k = int(rng.integers(1, 40))

        result = softed_evaluation(y_true, y_pred, k=k)

        expected = scores_from_paper(
            np.flatnonzero(y_true).tolist(), np.flatnonzero(y_pred).tolist(), k
        )
        np.testing.assert_allclose(result.detection_scores, expected, atol=1e-12)
        assert result.tp <= y_true.sum()
        assert result.tp + result.fp == pytest.approx(y_pred.sum())
        assert result.tp + result.fn == pytest.approx(y_true.sum())
        assert result.tp + result.fp + result.fn + result.tn == pytest.approx(length)
        assert result.tn >= 0

    def test_unit_tolerance_is_the_usual_evaluation(self):
        """With k=1 only detections at the exact sample count."""
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, 200)
        y_pred = rng.integers(0, 2, 200)
        result = softed_evaluation(y_true, y_pred, k=1)
        assert result.precision == pytest.approx(precision_score(y_true, y_pred))
        assert result.recall == pytest.approx(recall_score(y_true, y_pred))
        assert result.f1 == pytest.approx(f1_score(y_true, y_pred))

    def test_default_tolerance(self):
        """The default is the value adopted in the paper."""
        assert softed_evaluation(indicator([100]), indicator([103])).tp == (
            pytest.approx(0.8)
        )

    @pytest.mark.parametrize("zero_division", [0.0, 1.0])
    @pytest.mark.parametrize("events,detections", [([], [10]), ([10], []), ([], [])])
    def test_zero_division(
        self, events: list[int], detections: list[int], zero_division: float
    ):
        """Undefined ratios are replaced by zero_division."""
        result = softed_evaluation(
            indicator(events), indicator(detections), zero_division=zero_division
        )
        assert result.precision == (0.0 if detections else zero_division)
        assert result.recall == (0.0 if events else zero_division)
        assert result.f1 == (0.0 if events or detections else zero_division)

    @pytest.mark.parametrize("convert", [list, pd.Series, np.asarray])
    def test_accepted_containers(self, convert):
        """Lists, Series and arrays give the same result."""
        y_true = convert([False, True, False, False])
        y_pred = convert([0.0, 0.0, 1.0, 0.0])
        assert softed_evaluation(y_true, y_pred, k=2).tp == pytest.approx(0.5)

    @pytest.mark.parametrize("k", [0, -5, float("nan"), float("inf")])
    def test_rejects_invalid_tolerance(self, k: float):
        """The tolerance is a positive number of samples."""
        with pytest.raises(ValueError):
            softed_evaluation([0, 1], [0, 1], k=k)

    def test_rejects_labels(self):
        """Labels must be converted to onsets first."""
        with pytest.raises(ValueError, match="event_onsets"):
            softed_evaluation([0, 101, 1], [0, 1, 0])

    @pytest.mark.parametrize(
        "y_true,y_pred",
        [
            ([0, 1], [0, 1, 0]),
            ([0, np.nan], [0, 1]),
            (np.zeros((2, 2)), np.zeros((2, 2))),
            ("01", [0, 1]),
        ],
    )
    def test_rejects_invalid_input(self, y_true, y_pred):
        """Inputs are one-dimensional indicators of the same length."""
        with pytest.raises(ValueError):
            softed_evaluation(y_true, y_pred)


class TestSoftedScores:
    def test_scores_match_evaluation(self):
        """The scalar functions return the fields of the evaluation."""
        y_true = indicator([1000, 5000])
        y_pred = indicator([1010, 3000, 5060])
        result = softed_evaluation(y_true, y_pred, k=100)
        for function, expected in [
            (softed_precision_score, result.precision),
            (softed_recall_score, result.recall),
            (softed_f1_score, result.f1),
        ]:
            value = function(y_true, y_pred, k=100)
            assert isinstance(value, float)
            assert value == pytest.approx(expected)

    def test_from_labels_of_an_instance(self):
        """Labels of a 3W instance are evaluated through their onsets."""
        labels = np.repeat([0, 101, 1], [300, 200, 500])
        predicted = np.repeat([0, 1], [312, 688])
        score = softed_f1_score(
            event_onsets(labels), event_onsets(predicted, include_initial=True), k=60
        )
        assert score == pytest.approx(0.8)
