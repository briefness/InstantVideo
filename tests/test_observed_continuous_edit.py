"""Offline interval measurements from the production sample grid."""
import pytest

from pipeline.film_rhythm import _continuous_bounds, _longest_run
from pipeline.media_selection import duration_evidence_samples


def _policy():
    return {'time_basis': 'sample-bounds-v1', 'timing_observation': 'sample-indices-v2'}


def _event(statuses):
    return {'event_id': 1, 'sampled_timing': {
        'effect_sample': 1, 'reaction_sample': 1, 'end_sample': len(statuses),
        'activity_samples': statuses}}


def test_four_retained_six_second_clips_prove_seventeen_second_continuous_run():
    # Represents dance/relay/rescue equally: observations, not genre labels, own timing.
    times = duration_evidence_samples(6.)
    lower, upper = [], []
    offset = 0.
    for _ in range(4):
        lo, hi = _continuous_bounds([_event(['active'] * len(times))], _policy(), times, 6., offset, 6.)
        lower += lo
        upper += hi
        offset += 6.
    assert _longest_run(lower) == _longest_run(upper) == 24.


def test_same_cumulative_duration_with_break_or_unknown_cannot_certify_continuity():
    times = duration_evidence_samples(6.)
    lo1, _ = _continuous_bounds([_event(['active'] * len(times))], _policy(), times, 6., 0., 6.)
    # A retained gap and an unknown-only next clip cannot be bridged by summation.
    lo2, hi2 = _continuous_bounds([_event(['unknown'] * len(times))], _policy(), times, 6., 7., 6.)
    assert _longest_run(lo1 + lo2) == pytest.approx(6.)
    assert _longest_run(hi2) == pytest.approx(6.)


def test_distant_isolated_frames_cannot_certify_the_time_between_them():
    times = duration_evidence_samples(6.)
    with pytest.raises(ValueError, match='完整逐样本'):
        _continuous_bounds([_event(['active', 'active'])], _policy(), [times[0], times[-1]], 6., 0., 6.)
    statuses = ['unknown'] * len(times)
    statuses[0] = statuses[-1] = 'active'
    low, high = _continuous_bounds([_event(statuses)], _policy(), times, 6., 0., 6.)
    assert _longest_run(low) == 0.
    assert _longest_run(high) == 6.
