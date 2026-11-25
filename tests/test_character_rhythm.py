"""Shared action-team rhythm reaches both prompt profiles and offline blocking."""

from copy import deepcopy

from pipeline.film_crew import character_rhythm_projection
from pipeline.provider_materials import material_prompt
from pipeline.provider_prompt import compile_normal_provider_prompt, compile_policy_safe_prompt
from tools.blocking_animatic import frame_at
from tools.storyboard_previs import compile_storyboard
import cv2
import numpy as np


def rhythm_story():
    from test_action_sequence import sequence_story
    story = sequence_story()
    story["characters"] = [
        {"name": "attacker", "mobility": "bipedal"},
        {"name": "defender", "mobility": "bipedal"},
    ]
    shot = story["shots"][0]
    shot["production_slot"] = {"choreography": "flexible", "performance_team": "action"}
    shot["performer_qualities"] = {"attacker": "punctuated", "defender": "sustained"}
    return story


def test_role_exchange_has_distinct_actor_and_response_rhythm_in_both_payload_prompts():
    story = rhythm_story()
    shot = story["shots"][0]
    rhythm = character_rhythm_projection(shot)
    assert rhythm["control_medium"] == "provider_prompt_text"
    attacker, defender = rhythm["performers"]
    assert [event["role"] for event in attacker["events"]] == ["act", "respond"]
    assert [event["role"] for event in defender["events"]] == ["respond", "act"]
    normal = compile_normal_provider_prompt(shot, story, has_observed_start=False)
    safe = compile_policy_safe_prompt(shot, storyboard=story, has_state_reference=False,
                                      image_role=None, reference_count=0)
    for prompt in (normal, safe):
        assert "Character rhythm is prompt-text direction only" in prompt
        assert "attacker: land a sharp accent" in prompt
        assert "defender: carry momentum" in prompt
        assert "beat 1 act 0-2.5s: accent at 1s" in prompt
        assert "beat 2 act 2.5-4.5s: accent at 3s" in prompt
    # Material assembly preserves the prompt verbatim: no new image/video control is claimed.
    bound = material_prompt(normal, {"bindings": []})
    assert normal in bound and "skeleton" in normal


def test_offline_rhythm_bias_changes_role_motion_but_exact_contracts_remain_unchanged():
    story = rhythm_story()
    score = compile_storyboard(story)[0]
    assert score["character_rhythm"]["control_medium"] == "provider_prompt_text"
    assert score["beats"][0]["performance_bias"] != score["beats"][1]["performance_bias"]
    swapped_story = rhythm_story()
    # Keep the actor fixed: only the target's response quality may change this
    # silhouette around its authored reaction mark.
    swapped_story["shots"][0]["performer_qualities"] = {"attacker": "punctuated", "defender": "punctuated"}
    swapped = compile_storyboard(swapped_story)[0]
    beat = score["beats"][0]
    assert score["beats"][0]["response_performance_bias"] != swapped["beats"][0]["response_performance_bias"]
    reaction = (beat["accent"] + beat["react"]) / 2
    assert np.mean(cv2.absdiff(frame_at(score, reaction, (480, 270)),
                               frame_at(swapped, reaction, (480, 270)))) > .1
    exact = deepcopy(story["shots"][0])
    exact["production_slot"]["choreography"] = "exact"
    assert character_rhythm_projection(exact) is None
    assert "Character rhythm is prompt-text direction only" not in compile_normal_provider_prompt(
        exact, story, has_observed_start=False)
