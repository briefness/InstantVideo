"""DAG dependency analyzer and wave-based parallel shot scheduler.

Inspired by ViMax, AgentCut, and DirectorAgent:
Breaks strict linear serialization by computing the true continuity dependency DAG across
shots and grouping independent shots into concurrent execution waves bounded by
`MAX_CONCURRENT_GENERATIONS`.

Continuity safety invariants:
- `seamless` continuation shots ALWAYS depend on `idx - 1` (need true tail frame).
- Same-scene shots without pre-generated anchors ALWAYS depend on `idx - 1` (need tail/state).
- Shots referencing a character with no pre-generated canonical anchor depend on the first
  earlier shot introducing that character (so identity extraction completes first).
- Shots participating in strict sequential goal-allocation / observed-continuation protocols
  stay dependent on `idx - 1` unless decoupled by pre-generated keyframe anchors.
- Cross-scene cuts with anchored characters, character-free insert shots, and pre-anchored
  `intentional_cut` shots fan out cleanly in parallel waves!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from pipeline.storyboard import _scene_id


@dataclass(frozen=True)
class ShotScheduleNode:
    index: int
    shot_id: int
    depends_on: tuple[int, ...]
    uses_previous_handoff: bool


def analyze_shot_dependencies(
    shots: list[dict],
    *,
    pregenerated_characters: Iterable[str] = (),
    pregenerated_anchor_shot_ids: Iterable[int] = (),
) -> list[ShotScheduleNode]:
    """Build an acyclic dependency list (by shot index) preserving all continuity contracts."""
    anchored_chars = {str(name).strip() for name in pregenerated_characters if str(name).strip()}
    anchored_shots = {int(sid) for sid in pregenerated_anchor_shot_ids}
    first_char_shot: dict[str, int] = {}
    nodes: list[ShotScheduleNode] = []

    for idx, shot in enumerate(shots):
        shot_id = int(shot.get("shot_id", idx + 1))
        deps: set[int] = set()
        uses_prev = False
        continuity = str(shot.get("continuity_from_previous") or "").strip().lower()
        shot_chars = [str(c).strip() for c in (shot.get("characters") or []) if str(c).strip()]
        has_own_anchor = shot_id in anchored_shots or bool(shot.get("_keyframe_anchor_path"))

        if idx > 0:
            prev = shots[idx - 1]
            same_scene = _scene_id(shot) == _scene_id(prev)
            is_seamless = continuity == "seamless"
            has_strict_continuation = bool(
                shot.get("reference_view")
                or shot.get("observed_origin")
                or (
                    shot.get("result_admission") == "reviewed-results-v1"
                    and not has_own_anchor
                )
                or (
                    shot.get("completion_policy") == "goal-allocation-v1"
                    and not has_own_anchor
                )
            )
            # Same-scene shots, seamless shots, and observed-continuation shots ALWAYS require
            # the previous shot's real tail frame & observed end state. Even with pre-generated
            # anchors, never break same-scene continuity by parallelizing adjacent same-scene shots.
            if is_seamless or has_strict_continuation or same_scene:
                deps.add(idx - 1)
                uses_prev = True

            # Unanchored characters depend on the earliest shot that establishes them.
            for name in shot_chars:
                if name not in anchored_chars and name in first_char_shot:
                    deps.add(first_char_shot[name])

        for name in shot_chars:
            first_char_shot.setdefault(name, idx)

        nodes.append(
            ShotScheduleNode(
                index=idx,
                shot_id=shot_id,
                depends_on=tuple(sorted(deps)),
                uses_previous_handoff=uses_prev,
            )
        )
    return nodes


def plan_shot_waves(
    shots: list[dict],
    *,
    pregenerated_characters: Iterable[str] = (),
    pregenerated_anchor_shot_ids: Iterable[int] = (),
    parallel_enabled: bool = True,
) -> list[list[ShotScheduleNode]]:
    """Topologically group shots into parallel execution waves (preserving canonical order)."""
    nodes = analyze_shot_dependencies(
        shots,
        pregenerated_characters=pregenerated_characters,
        pregenerated_anchor_shot_ids=pregenerated_anchor_shot_ids,
    )
    if not nodes:
        return []
    if not parallel_enabled:
        return [[node] for node in nodes]

    completed: set[int] = set()
    remaining = list(nodes)
    waves: list[list[ShotScheduleNode]] = []
    while remaining:
        ready = [node for node in remaining if all(dep in completed for dep in node.depends_on)]
        if not ready:
            # Defensive fallback (DAG is strictly forward-indexed so this never triggers)
            ready = [remaining[0]]
        waves.append(ready)
        ready_indices = {node.index for node in ready}
        completed.update(ready_indices)
        remaining = [node for node in remaining if node.index not in ready_indices]
    return waves
