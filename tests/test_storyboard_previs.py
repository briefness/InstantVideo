import json
import pytest

from tools.storyboard_previs import _forearm_length, _wrist, compile_storyboard, export_storyboard
from tools.blocking_animatic import FPS, stage_at


def test_partial_legacy_timing_cannot_replace_authored_times():
    board = {"shots": [{"shot_id": 1, "duration": 4, "action_beats": [
        {"actor": "A", "start_seconds": 0, "end_seconds": 1},
        {"actor": "A"},
    ]}]}
    with pytest.raises(ValueError, match="时间码"):
        compile_storyboard(board)


def test_compiles_all_shots_with_carried_stage_and_source_camera():
    board = {"aspect_ratio": "16:9", "shots": [
        {"shot_id": 1, "duration": 2, "camera": {"primary_movement": "fixed", "start_framing": "wide shot"},
         "action_beats": [{"actor": "A", "target": "B", "start_seconds": 0, "end_seconds": 2,
                           "effect_at_seconds": .7, "reaction_at_seconds": 1.3, "response_kind": "evasion",
                           "interaction_geometry": {"interaction_mode": "directed_path", "effect_motion": "sweep"}}]},
        {"shot_id": 2, "duration": 2, "camera": {"primary_movement": "fixed", "start_framing": "medium shot"},
         "action_beats": [{"actor": "B", "target": "A", "start_seconds": 0, "end_seconds": 2,
                           "effect_at_seconds": .7, "reaction_at_seconds": 1.3, "response_kind": "deflection",
                           "interaction_geometry": {"interaction_mode": "direct_contact", "must_share_frame": True}}]},
    ]}
    scores = compile_storyboard(board)
    assert len(scores) == 2
    assert scores[0]["camera"]["camera_movement"] == "fixed"
    carried, _ = stage_at(scores[0], scores[0]["duration"])
    assert scores[1]["bodies"]["A"]["root"] == pytest.approx(carried["A"])
    assert scores[0]["beats"][0]["keys"]["gesture"] != [0, 0]


def test_export_has_complete_timeline(tmp_path):
    board = {"aspect_ratio": "16:9", "shots": [
        {"shot_id": 1, "duration": 2, "action_beats": [{"actor": "A", "target": "B", "start_seconds": 0,
         "end_seconds": 2, "effect_at_seconds": .7, "reaction_at_seconds": 1.3, "response_kind": "evasion",
         "interaction_geometry": {"interaction_mode": "directed_path"}}]},
    ]}
    source = tmp_path / "storyboard.json"
    source.write_text(json.dumps(board), encoding="utf-8")
    output = export_storyboard(source, tmp_path / "previs")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["total_duration"] == 2
    assert manifest["total_frames"] == 48
    assert (output / "previs.mp4").is_file()


def test_normalizes_close_framing_and_reconstructs_legacy_timing_for_objects():
    board = {"aspect_ratio": "16:9", "characters": [{"name": "arm", "mobility": "other"}], "shots": [
        {"shot_id": 1, "duration": 3, "scene_id": "workshop",
         "camera": {"primary_movement": "fixed", "start_framing": "close up"},
         "action_beats": [{"actor": "arm", "target": "hatch", "action": "move"}]},
    ]}
    score = compile_storyboard(board)[0]
    assert score["camera"]["camera_framing"]["start"] == "close detail shot"
    assert score["timing_source"] == "legacy_even_allocation"
    assert score["bodies"]["arm"]["kind"] == "object"
    assert score["bodies"]["hatch"]["kind"] == "object"
    assert score["beats"][0]["keys"]["gesture"] != [0, 0]


def test_repeated_contact_beats_keep_bodies_separate_and_reachable():
    beats = [
        {"actor": "A", "target": "B", "start_seconds": i, "end_seconds": i + 1,
         "effect_at_seconds": i + .4, "reaction_at_seconds": i + .7,
         "response_kind": "deflection", "interaction_geometry": {"interaction_mode": "direct_contact", "must_share_frame": True}}
        for i in range(4)
    ]
    score = compile_storyboard({"aspect_ratio": "16:9", "characters": [
        {"name": "A", "mobility": "bipedal"}, {"name": "B", "mobility": "bipedal"}],
        "shots": [{"shot_id": 1, "duration": 4, "action_beats": beats}]})[0]
    minimum = (score["bodies"]["A"]["size"][0] + score["bodies"]["B"]["size"][0]) / 2
    for frame in range(4 * FPS):
        roots, _ = stage_at(score, frame / FPS)
        assert abs(roots["A"][0] - roots["B"][0]) + 1e-9 >= minimum
    for beat in score["beats"]:
        roots, _ = stage_at(score, beat["accent"])
        _, gestures = stage_at(score, beat["accent"])
        hands = [_wrist(score["bodies"][name], roots[name], gestures[name], score["aspect"])
                 for name in ("A", "B")]
        forearm = min(_forearm_length(score["bodies"][name], score["aspect"]) for name in ("A", "B"))
        assert abs(hands[0][0] - hands[1][0]) <= .25 * forearm
