import json

from pipeline.film_crew import select_team


def test_assignment_and_cast_quality_survive_planning_and_reach_the_previs(tmp_path):
    from copy import deepcopy
    from pathlib import Path
    from pipeline.action_authoring import format_authoring_slots
    from pipeline.production_plan import build_production_plan, apply_production_plan
    from pipeline.successor_previs import prepare_control,CHANNELS
    from tools.blocking_animatic import stage_at
    run = Path(__file__).resolve().parents[1]/'output/20261119_131931_947424-from-002-from-002'
    if not run.exists():
        import pytest
        pytest.skip('private production archive')
    story = json.loads((run/'result_admission.json').read_text())['execution_storyboard']
    intent = story['production_plan']['director_intent']
    plan = build_production_plan(intent['content_focus'],24,intent=intent,performance_team='wuxia')
    assert '武术指导' in format_authoring_slots(plan)
    a,b = [c['name'] for c in story['characters']][:2]
    for c in story['characters']:
        c['screen_quality'] = 'punctuated' if c['name']==a else 'sustained'
    apply_production_plan(story,plan)
    shot = json.loads((run/'continuations/shot_002.json').read_text())['execution_shot']
    shot.update(performer_qualities=story['shots'][1]['performer_qualities'],production_slot=plan['slots'][1])
    keys = {f'b{i+1}':{k:([2,-2] if k=='gesture' else [0,0]) for k in CHANNELS}
            for i in range(len(shot['action_beats']))}
    active = shot['action_beats'][0]['actor']
    first = prepare_control(shot,keys,tmp_path)['score']
    other = deepcopy(shot)
    other['performer_qualities'][active] = 'even'
    second = prepare_control(other,keys,tmp_path)['score']
    t = first['beats'][0]['accent']/2
    import numpy as np
    assert not np.allclose(stage_at(first,t)[1][active],stage_at(second,t)[1][active])
    assert first['beats'][0]['accent']==second['beats'][0]['accent']


def test_auto_selection_and_explicit_configuration():
    from web_server import _parse_create_payload
    from pipeline.models import RunOptions
    from pydantic import ValidationError
    import pytest
    intent = {'creative_direction':{'references':['wuxia_kinetic']}}
    assert select_team('auto',intent)=='wuxia'
    assert select_team('auto',{'creative_direction':{'methods':['musical_phrasing']}})=='action'
    assert select_team('auto',{}) is None and select_team('off',intent) is None
    assert _parse_create_payload({'request':'短片','crew':'wuxia'}).crew=='wuxia'
    assert 'crew' not in RunOptions(request='archive').model_dump()
    with pytest.raises((ValueError,ValidationError)):
        _parse_create_payload({'request':'test','crew':'typo'})
