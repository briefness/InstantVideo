from copy import deepcopy

import numpy as np

from tools.offline_sample_activity import measure_v2, partial_v2_replay, sample_pixels, v1_issues


def test_pixels_remain_proxy_and_never_become_semantic_labels():
    frames = [np.zeros((2, 2), dtype=np.uint8), np.full((2, 2), 20, dtype=np.uint8)]
    result = sample_pixels(frames, 1, [0, 1])
    assert [row["semantic_activity_status"] for row in result] == ["unknown", "unknown"]
    assert result[0]["motion_proxy"] is None
    assert result[1]["motion_proxy"]["changed_pixel_fraction"] == 1


def test_non_integral_timestamp_uses_production_floor_addressing():
    frames = [np.full((1, 1), value, dtype=np.uint8) for value in range(5)]
    result = sample_pixels(frames, 2, [0, 1.49])
    assert result[1]["decoded_frame_index"] == 2


def test_partial_replay_keeps_isolated_points_and_unknown_gaps():
    response = {
        "observations": {"goal/units:1:0": {"status": "satisfied", "sample_indices": [2, 4]}},
        "action_event_evidence": [{
            "event_id": 1, "causal_order_valid": True, "scope_valid": True,
            "time_window_valid": True,
            "sampled_timing": {"start_sample": 1, "effect_sample": 2,
                "reaction_sample": 4, "end_sample": 5,
                "active_sample_runs": [{"first_sample": 1, "last_sample": 5}]},
        }],
    }
    original = deepcopy(response)
    replay = partial_v2_replay(response, 5)[0]
    assert replay["identified_active_point_samples"] == [2, 4]
    assert replay["v2_candidate"]["activity_samples"] == ["unknown", "active", "unknown", "active", "unknown"]
    assert "start_sample" not in replay["v2_candidate"]
    assert response == original


def test_contiguous_known_points_are_not_merged_by_offline_replay():
    response = {
        "observations": {"goal/units:1:0": {"status": "satisfied", "sample_indices": [2, 3]}},
        "action_event_evidence": [{
            "event_id": 1, "causal_order_valid": True, "scope_valid": True,
            "time_window_valid": True,
            "sampled_timing": {"start_sample": 1, "effect_sample": 2,
                "reaction_sample": 3, "end_sample": 4, "active_sample_runs": []},
        }],
    }
    candidate = partial_v2_replay(response, 4)[0]["v2_candidate"]
    assert candidate["activity_samples"] == ["unknown", "active", "active", "unknown"]
    assert "active_sample_runs" not in candidate


def test_missing_support_or_flags_leaves_every_sample_unknown():
    response = {
        "observations": {"goal": {"status": "unknown", "sample_indices": [2, 3]}},
        "action_event_evidence": [{
            "event_id": 1, "causal_order_valid": None, "scope_valid": True,
            "time_window_valid": True,
            "sampled_timing": {"start_sample": 1, "effect_sample": 2,
                "reaction_sample": 3, "end_sample": 4, "active_sample_runs": []},
        }],
    }
    replay = partial_v2_replay(response, 4)[0]
    assert replay["identified_active_point_samples"] == []
    assert replay["v2_candidate"]["activity_samples"] == ["unknown"] * 4


def test_invalid_legacy_span_is_reported_without_repair():
    timing = {"start_sample": 5, "effect_sample": 7, "reaction_sample": 9,
              "end_sample": 10, "active_sample_runs": [{"first_sample": 1, "last_sample": 24}]}
    assert v1_issues(timing, 25) == ["active_run_outside_event_or_unordered"]


def test_actual_v2_measurement_keeps_unknown_bounds_uncertain():
    replay = [{"event_id": 1, "v2_candidate": {
        "effect_sample": 2, "reaction_sample": 3, "end_sample": 4,
        "activity_samples": ["unknown"] * 4}}]
    policy = {"duration": 3, "min_interaction_seconds": 1,
              "result_hold_seconds": 0, "time_basis": "sample-bounds-v1",
              "timing_observation": "sample-indices-v2"}
    result = measure_v2(replay, [0, 1, 2, 3], policy)["measurement"]
    assert result["status"] == "uncertain"
    assert result["interaction_seconds"][0] == 0


def test_unrelated_satisfied_goal_cannot_support_event_points():
    response = {
        "observations": {
            "/intent/completion_goals/unrelated@0:1/units:1:2": {
                "status": "satisfied", "sample_indices": [2, 3]},
        },
        "action_event_evidence": [{
            "event_id": 1, "causal_order_valid": True, "scope_valid": True,
            "time_window_valid": True,
            "sampled_timing": {"start_sample": 1, "effect_sample": 2,
                "reaction_sample": 3, "end_sample": 4, "active_sample_runs": []},
        }],
    }
    replay = partial_v2_replay(response, 4, shot_id=1,
                               event_references={1: {"/intent/completion_goals/related"}})[0]
    assert replay["supporting_observation_keys"] == []
    assert replay["identified_active_point_samples"] == []


def test_archived_v2_statuses_are_validated_and_retained_verbatim():
    timing = {"effect_sample": 2, "reaction_sample": 3, "end_sample": 4,
              "activity_samples": ["inactive", "active", "unknown", "inactive"]}
    response = {"observations": {}, "action_event_evidence": [
        {"event_id": 1, "sampled_timing": deepcopy(timing)}]}
    replay = partial_v2_replay(response, 4)
    assert replay[0]["provenance"] == "archived-sample-indices-v2-original"
    assert replay[0]["v2_candidate"] == timing
    assert replay[0]["identified_active_point_samples"] == [2]
    assert response["action_event_evidence"][0]["sampled_timing"] == timing
