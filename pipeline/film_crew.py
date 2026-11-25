"""Production assignments own staging decisions, never delivery policy or plot."""
from typing import Literal

CrewMode = Literal['auto','action','wuxia','off']
PerformanceTeam = Literal['action','wuxia']
MotionQuality = Literal['even','sustained','suspended','punctuated']

ACTION = '动作指导统筹同场人物和物体的路径、同时表演、剪辑点动势与快慢；优先让事件及其结果在机位内读得清。'
WUXIA = '武术指导负责虚构银幕身法。以角色各自的运动质感组织蓄放、空间路线和变化，同一角色跨镜延续。创作招式时交代可见的起势、变化和余势，保留合演、错拍及停顿的自由。'
QUALITIES = {'even':(0,0),'sustained':(-1,1),'suspended':(2,-1),'punctuated':(3,-2)}


def select_team(mode, intent):
    if mode not in ('auto','action','wuxia','off',None):
        raise ValueError('未知动作组配置')
    if mode in (None,'off'):
        return None
    if mode!='auto':
        return mode
    direction = intent.get('creative_direction') or {}
    if 'wuxia_kinetic' in direction.get('references',[]):
        return 'wuxia'
    if intent.get('content_focus')=='action' or set(direction.get('methods',[])) & {
            'movement_phrasing','musical_phrasing','physical_problem_solving'}:
        return 'action'
    return None


def assignment(team):
    return ACTION + (' '+WUXIA if team=='wuxia' else '') if team else ''


def cast_direction(qualities):
    return '；'.join(f'{actor} — {quality}' for actor,quality in qualities.items())


_RHYTHM_WORDS = {
    'even': 'keep an even, continuous weight through the phrase',
    'sustained': 'carry momentum through the accent and release late into the settle',
    'suspended': 'hold the preparation briefly, then release into the accent and recover early',
    'punctuated': 'land a sharp accent, then recover cleanly before the next exchange',
}


def character_rhythm_projection(shot: dict) -> dict | None:
    """A provider-text rhythm plan; never claim an uploaded motion control medium."""
    from pipeline.performance import flexible_choreography
    slot = shot.get('production_slot') or {}
    qualities = shot.get('performer_qualities') or {}
    if (not flexible_choreography(shot) or not slot.get('performance_team')
            or not isinstance(qualities, dict)):
        return None
    performers = {}
    for index, beat in enumerate(shot.get('action_beats') or [], 1):
        if beat.get('activity') != 'interaction':
            continue
        start, effect, reaction, end = (beat.get(key) for key in
                                         ('start_seconds', 'effect_at_seconds', 'reaction_at_seconds', 'end_seconds'))
        if not all(type(value) in (int, float) for value in (start, effect, reaction, end)):
            continue
        actor, target = beat.get('actor'), beat.get('target')
        if actor in qualities:
            performers.setdefault(actor, []).append({
                'beat': index, 'role': 'act', 'start_seconds': start, 'accent_seconds': effect,
                'settle_seconds': end, 'counterpart': target or '',
            })
        if target in qualities:
            performers.setdefault(target, []).append({
                'beat': index, 'role': 'respond', 'start_seconds': effect, 'accent_seconds': reaction,
                'settle_seconds': end, 'counterpart': actor or '',
            })
    rows = []
    for name, quality in qualities.items():
        events = performers.get(name, [])
        if quality not in _RHYTHM_WORDS or not events:
            continue
        rows.append({'performer': name, 'quality': quality, 'weight_instruction': _RHYTHM_WORDS[quality],
                     'events': events})
    return {'version': 'character-rhythm-v1', 'control_medium': 'provider_prompt_text', 'performers': rows} if rows else None


def apply_character_rhythm(score: dict, shot: dict) -> None:
    rhythm = character_rhythm_projection(shot)
    if rhythm:
        score['character_rhythm'] = rhythm
        for performer in rhythm['performers']:
            for mark in performer['events']:
                beat = score['beats'][mark['beat'] - 1]
                channel = 'performance_bias' if mark['role'] == 'act' else 'response_performance_bias'
                beat[channel] = list(QUALITIES[performer['quality']])


def character_rhythm_instruction(rhythm: dict | None) -> str:
    if not rhythm:
        return ''
    lines = []
    for row in rhythm['performers']:
        events = '; '.join(
            f"beat {event['beat']} {event['role']} {event['start_seconds']:g}-{event['settle_seconds']:g}s: "
            f"accent at {event['accent_seconds']:g}s with {event['counterpart'] or 'the scene'}"
            for event in row['events'])
        lines.append(f"{row['performer']}: {row['weight_instruction']}; {events}")
    return ('Character rhythm is prompt-text direction only, not a skeleton, motion-control file, or provider mode change: '
            + ' | '.join(lines))
