"""冻结的原文不是单镜画面。原始证据、原片和判定不改写。"""
import json
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    monkeypatch.setattr(socket.socket, 'connect', lambda *_: pytest.fail('offline only'))


def test_real_single_clip_does_not_receive_joint_verdict_question(tmp_path):
    from pipeline.semantic_review import _review_contract
    from pipeline.causality import compile_action_contract
    from pipeline.observation_support import support_input
    from pipeline.temporal_evidence import sample_clip
    root = Path(__file__).resolve().parents[1]/'output/20261119_120847_220480'
    if not root.exists():
        pytest.skip('原片未随仓库分发')
    shot = json.loads((root/'result_admission.json').read_text())['execution_storyboard']['shots'][0]
    saved = json.loads(next((root/'semantic_reviews/support').glob('*.json')).read_text())
    raw = json.loads(next((root/'semantic_reviews').glob('*.evidence.json')).read_text())
    key, = raw['unresolved_criteria']
    source = saved['input']['payload']['cases'][key]['requirement']['goal_context']['action']
    observed = sample_clip(str(root/'shots/shot_001.mp4'), shot, scope='current_clip',
                           timestamps=raw['sample_timestamps'])
    assert observed['manifest'] == saved['input']['payload']['visual_evidence']
    assert saved['assessment']['details'][key]['witness']['issue'] == 'scope_ambiguity'
    catalog = compile_action_contract(shot).review_projection['completion_contract']
    assert source not in json.dumps(_review_contract(shot), ensure_ascii=False)
    case = support_input(catalog, raw['response'])['cases'][key]
    assert source not in json.dumps(case, ensure_ascii=False)
    assert shot['action_beats'][5]['actor'] in str(case)
    from pipeline.review_schedule import scheduled_goals
    story = json.loads((root/'result_admission.json').read_text())['execution_storyboard']
    deferred = next(task for task in scheduled_goals(story) if task['goal'] == source)
    assert deferred['evidence_joins'] == [[1,2],[2,3],[3,4]]


def scoped_story(topic, extent, owners=(9, 4, 7)):
    goal = {'goal':topic,'basis':'user','evidence':topic,'review_scope':extent}
    ref = '/intent/completion_goals/0'
    req = {'reference':ref,'start':0,'end':len(topic)}
    return {'production_plan':{'director_intent':{'authoring_protocol':'scene-units-v1','source_request':topic,
            'completion_goals':[goal]}}, 'shots':[{'shot_id':sid,'action_beats':[{'completion_intent':{
            'requirements':[req] if sid in owners else []}}]} for sid in (9,4,7)]}


@pytest.mark.parametrize('topic,extent,members,expected', [
    ('转身后保持双人的移动方向','cut',(9,4,7),[[9,4],[4,7]]),
    ('货物从交出到签收','film',(7,),[[9,4,7]]),
    ('到达安全平台','shot',(7,),[]),
    ('交接后从另一侧看包裹','cut',(4,),[[9,4]]),
])
def test_schedule_follows_frozen_scope_and_edit_order(topic, extent, members, expected):
    from pipeline.review_schedule import scheduled_goals
    tasks = scheduled_goals(scoped_story(topic, extent, members))
    assert [t['shots'] for t in tasks] == expected
    assert all(t['goal'] == topic for t in tasks)


def test_one_side_cannot_prove_a_cut_or_film():
    from pipeline.assembly_review import verify_assembly_decision
    from pipeline.semantic_review import SemanticReviewUnavailableError
    from pipeline.review_schedule import scheduled_goals
    decision = {'verdict':'fulfilled','evidence':['9:9'],'finding':'可见单侧落点'}
    for extent in ('cut', 'film'):
        task = scheduled_goals(scoped_story('连续移动', extent))[0]
        with pytest.raises(SemanticReviewUnavailableError, match='所有参与镜头'):
            verify_assembly_decision(task, decision)
        with pytest.raises(SemanticReviewUnavailableError, match='所有参与镜头'):
            verify_assembly_decision(task, dict(decision,verdict='violated'))
    task = scheduled_goals(scoped_story('连续移动', 'cut'))[0]
    with pytest.raises(SemanticReviewUnavailableError, match='实际切点'):
        verify_assembly_decision(task, dict(decision,evidence=['9:1','4:9']))
    verify_assembly_decision(task, dict(decision,evidence=['9:9','4:1']))
    for verdict in ('unknown','violated'):
        with pytest.raises((ValueError,RuntimeError), match=verdict):
            verify_assembly_decision(task, dict(decision,verdict=verdict,evidence=['9:9','4:1']))


def test_unavailable_cut_fails_during_planning():
    from pipeline.review_schedule import scheduled_goals
    story = scoped_story('转场前后保持车辆行进方向', 'cut', (9,))
    story['shots'] = story['shots'][:1]
    with pytest.raises(ValueError, match='两个镜头'):
        scheduled_goals(story)
    two_cuts = scoped_story('交接处的运动方向', 'cut', (9,7))
    assert [t['shots'] for t in scheduled_goals(two_cuts)] == [[9,4],[4,7]]
    two_cuts['shots'][0]['action_beats'][0]['completion_intent']['requirements'][0]['scope'] = [
        {'shot_id':9,'beat_index':0},{'shot_id':7,'beat_index':0}]
    with pytest.raises(ValueError, match='非相邻镜头'):
        scheduled_goals(two_cuts)


def test_exact_motion_has_an_independent_film_goal_without_creative_allocation():
    from pipeline.review_schedule import scheduled_goals
    story = scoped_story('全程真实时间播放', 'film', ())
    intent = story['production_plan']['director_intent']
    intent.pop('authoring_protocol')
    intent['choreography'] = 'exact'
    story['shots'] = story['shots'][:1]
    assert scheduled_goals(story)[0]['shots'] == [9]
    intent['completion_goals'][0]['review_scope'] = 'cut'
    with pytest.raises(ValueError,match='两个镜头'):
        scheduled_goals(story)


def test_quantified_film_goal_cannot_be_approved_with_one_still_per_shot(tmp_path):
    from pipeline.assembly_review import review_assembly, verify_assembly_decision
    from pipeline.review_schedule import scheduled_goals
    from pipeline.semantic_review import SemanticReviewUnavailableError
    topic = '全片至少约17秒呈现双人合奏'
    story = scoped_story(topic, 'film')
    plan = story['production_plan']
    plan['min_interaction_seconds'] = 16.8
    decision = {'verdict': 'fulfilled', 'evidence': ['9:1', '4:1', '7:1'], 'finding': '四肢可见'}
    with pytest.raises(SemanticReviewUnavailableError, match='区间证据'):
        verify_assembly_decision(scheduled_goals(story)[0], decision)
    with pytest.raises(SemanticReviewUnavailableError, match='区间证据'):
        review_assembly(story, tmp_path/'missing.mp4', {}, {}, [], tmp_path,
                        observer=lambda *_: pytest.fail('missing duration evidence must stop before review'))
    plan['interaction_duration_requirement'] = {'seconds': 17., 'mode': 'continuous', 'evidence': topic}
    with pytest.raises(SemanticReviewUnavailableError, match='区间证据'):
        verify_assembly_decision(scheduled_goals(story)[0], decision)


def test_pairwise_support_needs_pixels_at_the_seam():
    from pipeline.support_witness import CURRENT_POLICY, decode_witnesses
    case = {'requirement_context':{'evidence_scopes':['previous','current']}}
    sources = [{'scope':scope,'frames':[{'index':i+1,'timestamp':t} for i,t in enumerate([0.,1.,2.])]}
               for scope in ('previous_clip','current_clip')]
    payload = {'cases':{'seam':case}, 'evidence_policy':CURRENT_POLICY,'visual_evidence':{'sources':sources}}
    def witness(refs):
        return {'decisions':{'seam':{'requirement':'fulfilled','issue':'none','finding':'offline','evidence':refs}}}
    for refs in (['current_clip:1'], ['previous_clip:1','current_clip:3']):
        with pytest.raises(ValueError, match='画面引用'):
            decode_witnesses(witness(refs),payload)
    assert decode_witnesses(witness(['previous_clip:3','current_clip:1']),payload)['seam']['verdict'] == 'supported'


def test_distinct_cut_requirements_stay_on_their_own_edges():
    from pipeline.review_schedule import scheduled_goals
    story = scoped_story('先拉远再推近', 'cut', (4,7))
    for shot, (start,end) in zip(story['shots'][1:],[(0,3),(3,6)]):
        req = shot['action_beats'][0]['completion_intent']['requirements'][0]
        shot['action_beats'][0]['completion_intent']['requirements'] = [dict(req,start=start,end=end)]
    tasks = scheduled_goals(story)
    assert [(t['goal'], t['shots']) for t in tasks if t['scope']=='cut'] == [
        ('先拉远',[9,4]),('再推近',[4,7])]
    assert tasks[-1]['goal'] == '先拉远再推近' and tasks[-1]['evidence_joins'] == [[9,4],[4,7]]


def test_incomplete_assembly_response_is_preserved_and_not_retried(tmp_path, monkeypatch):
    from pipeline.assembly_review import review_assembly
    from pipeline.semantic_review import SemanticReviewUnavailableError
    from test_full_production_flow import completion
    media = tmp_path/'edited'; media.write_bytes(b'offline fixture')
    monkeypatch.setattr('pipeline.assembly_review.sample_boards',lambda *_:{i:b'fixture' for i in (9,4,7)})
    calls = []
    def incomplete(*_):
        calls.append(True)
        response = completion({'verdict':'fulfilled'})
        response.choices[0].finish_reason = 'length'
        return response
    for _ in range(2):
        with pytest.raises(SemanticReviewUnavailableError, match='响应不完整'):
            review_assembly(scoped_story('合奏始终同步','film'), media, {9:0.,4:1.,7:2.},
                            {9:1.,4:1.,7:1.}, [('cut',0.)]*2, tmp_path, observer=incomplete)
    record = json.loads(next((tmp_path/'assembly_reviews').glob('*.json')).read_text())
    assert len(calls) == 1 and record['response']['choices'][0]['finish_reason'] == 'length'


def test_locally_assigned_shot_does_not_grade_unallocated_brief(monkeypatch):
    from pipeline.semantic_review import _review_contract
    from types import SimpleNamespace
    global_text = '最后两镜合起来能看出包裹更换了持有人。'
    local = {'kind':'completion','beat_id':1,'action':'收件人抬起包裹。'}
    projection = {'completion_contract':{'intent_policy':'goal-allocation-v1','criteria':{'lift':local}},
                  'performance_policy':{'creative_brief':global_text}}
    monkeypatch.setattr('pipeline.semantic_review.compile_action_contract',lambda *_:SimpleNamespace(review_projection=projection))
    monkeypatch.setattr('pipeline.camera_contract.compile_camera',lambda *_:({},{}))
    shot = {'production_slot':{'creative_brief':global_text,'duration':5}}
    view = _review_contract(shot)
    assert global_text not in json.dumps(view,ensure_ascii=False)
    assert view['completion_contract']['criteria']['lift']['action'] == local['action']
    assert shot['production_slot']['creative_brief'] == global_text


def test_crossfade_separates_independent_samples_and_invalid_timeline():
    from pipeline.assembly_review import timeline_samples
    samples = timeline_samples([9,4], {9:0.,4:1.5}, {9:2.,4:2.}, [('fade',.5)])
    assert samples[9][-1] < 1.5 and samples[4][0] == 2.
    with pytest.raises(ValueError):
        timeline_samples([9,4], {9:0.}, {9:2.,4:2.}, [('cut',0.)])


def test_dissolve_uses_real_blend_separately_from_both_sides(tmp_path):
    import cv2
    import numpy as np
    import subprocess
    from pipeline.assembly_review import review_assembly, verify_assembly_decision
    from pipeline.semantic_review import SemanticReviewUnavailableError
    from test_full_production_flow import completion
    story = scoped_story('前后两景交叠', 'cut', (4,))
    story['shots'] = story['shots'][:2]
    path = tmp_path/'fade.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=red:s=160x90:r=24:d=2',
        '-f','lavfi','-i','color=blue:s=160x90:r=24:d=2','-filter_complex',
        'xfade=transition=fade:duration=0.5:offset=1.5','-pix_fmt','yuv420p',str(path)],check=True)
    def observe(task, boards):
        assert task['source_order'] == [9,'9>4',4]
        strip = cv2.imdecode(np.frombuffer(boards['9>4'], dtype=np.uint8),cv2.IMREAD_COLOR)
        blue, _, red = strip[strip.shape[0]//2,strip.shape[1]//2]
        assert min(blue,red) > 60
        decision = {'verdict':'fulfilled','finding':'可见两景在剪辑过渡中叠合。','evidence':['9:9','4:1']}
        with pytest.raises(SemanticReviewUnavailableError,match='过渡区间'):
            verify_assembly_decision(task,decision)
        return completion(dict(decision,evidence=['9:9','9>4:2','4:1']))
    assert review_assembly(story,path,{9:0.,4:1.5},{9:2.,4:2.},[('fade',.5)],tmp_path,observer=observe)


from test_scheduled_production_flow import scheduled_services


@pytest.mark.asyncio
@pytest.mark.parametrize('topic,mode,verdict,extent', [
    ('双人舞','normal','unknown','film'), ('货物交接','reviewed','violated','cut'),
    ('绳索救援','normal','fulfilled','cut'), ('双人舞','reviewed','fulfilled','film')])
async def test_edited_pixels_gate_real_delivery(scheduled_services, monkeypatch, topic, mode, verdict, extent):
    from pipeline.orchestrator import VideoPipeline
    from test_full_production_flow import completion
    from pipeline.assembly_review import review_assembly
    brief, services = scheduled_services(topic)
    author = services.author.create
    def annotated_author(**request):
        response = author(**request)
        if request['response_format']['json_schema']['name'] == 'director_intent':
            intent = json.loads(response.choices[0].message.content)
            for goal in intent['completion_goals']:
                goal['review_scope'] = extent
            return completion(intent)
        return response
    services.author.create = annotated_author
    calls = []
    def annotated_film(task, boards):
        expected = [1,2,3] if extent == 'film' else [len(calls)+1,len(calls)+2]
        assert task['scope'] == extent and task['shots'] == expected
        assert all(boards[i].startswith(b'\xff\xd8') for i in task['shots'])
        calls.append(task)
        return completion({'verdict':verdict,'finding':'Synthetic annotation, testing delivery only.',
                'evidence':(['1:1','2:5','3:9'] if extent == 'film'
                            else [f'{expected[0]}:9',f'{expected[1]}:1'])})
    monkeypatch.setattr('pipeline.assembly_review.observe', annotated_film)
    run = VideoPipeline(resolution='480p', platforms=['youtube'], paid_take_budget=3,
                        take_policy='single_pass',delivery_mode=mode)
    if verdict == 'fulfilled':
        assert Path(await run.run(brief)).is_file()
    else:
        with pytest.raises((ValueError,RuntimeError), match=verdict):
            await run.run(brief)
        assert not (run.workspace/'final.mp4').exists()
    expected_calls = 2 if extent == 'cut' and verdict == 'fulfilled' else 1
    assert len(calls) == expected_calls and len(services.submissions) == 3
    saved = json.loads(next((run.workspace/'assembly_reviews').glob('*.json')).read_text())
    assert json.loads(saved['response']['choices'][0]['content'])['verdict'] == verdict
    assert (run.workspace/'visual_final.mp4').is_file()
    story = json.loads((run.workspace/'result_admission.json').read_text())['execution_storyboard']
    args = (story, run.workspace/'visual_final.mp4',
            run._calc_shot_start_times(story, run._transitions, run._shot_media_durations),
            run._shot_media_durations, run._transitions, run.workspace)
    if verdict == 'fulfilled':
        assert len(review_assembly(*args)) == expected_calls
    else:
        with pytest.raises((ValueError, RuntimeError),match=verdict):
            review_assembly(*args)
    assert len(calls) == expected_calls
