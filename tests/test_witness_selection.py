import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace as NS

import pytest

from pipeline.semantic_review import SemanticTakeReviewer
from test_contribution_witness import frames, opposite_motion
from test_scheduled_production_flow import scheduled_services


RUN = Path(__file__).resolve().parents[1]/'output/20261119_131931_947424'


@pytest.mark.parametrize('mode', ['normal','strict'])
def test_original_pixels_and_unedited_responses_at_review_boundary(tmp_path, mode):
    if not RUN.exists():
        pytest.skip('原始运行未随仓库分发')
    from test_full_production_flow import completion
    directory = RUN/'semantic_reviews'
    source = directory/'support/9e0a1f957e8337ce07431287b1424125d336a6cdf9205931cdd3ef87ec4a15dc.json'
    saved = json.loads(source.read_text())
    primary = json.loads(next((directory/'responses'/saved['input']['video_hash']).glob('*.json')).read_text())
    raw = json.loads(primary['attempts'][0]['choices'][0]['content'])
    answers = json.loads(saved['response']['choices'][0]['content'])
    story = json.loads((RUN/'result_admission.json').read_text())['execution_storyboard']
    shot = story['shots'][0]
    video = RUN/'shots/shot_001.mp4'
    with video.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    assert sorted(len(r['evidence']) for r in answers['decisions'].values()) == [7,10,11]
    calls = []
    def replay(**request):
        assert mode=='strict', '恢复已完成的两次观察不应调用服务'
        calls.append(request)
        if len(calls)==1:
            return completion(raw)
        assert len(calls)==2
        assert json.loads(request['messages'][-1]['content']) == saved['input']['payload']
        return completion(answers)
    if mode=='normal':
        shutil.copytree(directory,tmp_path/'semantic_reviews')
    reviewer = SemanticTakeReviewer(tmp_path, model=saved['input']['model'],review_mode=mode,
                                    client=NS(chat=NS(completions=NS(create=replay))))
    def review():
        return reviewer.review(str(video),shot,identity_crop_entities=shot['characters'],boundary_context={},
                               identity_reference_entities=[],identity_reference_paths=[])
    if mode=='strict':
        from pipeline.semantic_review import SemanticReviewUnavailableError
        with pytest.raises(SemanticReviewUnavailableError,match='采样精度不足以确认因果先后'):
            review()
        proof = json.loads(next((reviewer.cache_dir/'support').glob('*.json')).read_text())['proof']['decisions']
    else:
        from pipeline.review_policy import decide_review
        decision = decide_review(review(),mode)
        assert decision.allowed and decision.warnings
        assert decide_review(review(),mode)==decision
        cache = json.loads((tmp_path/'semantic_reviews'/f'{sha}.json').read_text())
        proof = cache['support_evidence']['decisions']
        assert (reviewer.cache_dir/'support'/source.name).read_bytes()==source.read_bytes()
    assert all(proof[k]['witness']==row for k,row in answers['decisions'].items())
    assert len(calls)==(0 if mode=='normal' else 2)


def test_old_response_with_another_violation_is_not_promoted(tmp_path):
    if not RUN.exists():
        pytest.skip('原始运行未随仓库分发')
    from pipeline.support_record import recoverable_selection
    path = RUN/'semantic_reviews/support/9e0a1f957e8337ce07431287b1424125d336a6cdf9205931cdd3ef87ec4a15dc.json'
    saved = json.loads(path.read_text())
    assert recoverable_selection(path,saved)
    choice = saved['response']['choices'][0]
    body = json.loads(choice['content'])
    next(iter(body['decisions'].values()))['evidence'][0]='current_clip:999'
    choice['content']=json.dumps(body)
    assert recoverable_selection(path,saved) is None


def test_saved_selection_cannot_lose_a_sample_on_resume(tmp_path,frames):
    from test_observation_provenance import inputs, response, arguments
    from test_director_intent import Responses
    from pipeline.observation_support import verify_support
    from pipeline.run_state import RunWorkspace
    catalog,raw = inputs()
    client = Responses(response())
    args = arguments(tmp_path,frames,client)
    verify_support(catalog,raw,**args)
    path = next((tmp_path/'support').glob('*.json'))
    saved = json.loads(path.read_text())
    saved['proof']['decisions']['g']['witness']['evidence'].pop()
    RunWorkspace._atomic_write_json(path,saved)
    with pytest.raises(ValueError,match='与原始响应引用或结论不符'):
        verify_support(catalog,raw,**args)
    assert len(client.calls)==1


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    monkeypatch.setattr(socket.socket,'connect',lambda *_:pytest.fail('offline only'))


def test_complete_dense_sparse_and_cross_source_sets_have_one_lossless_meaning():
    from pipeline.frame_selection import FrameSelection
    refs = [f'{s}:{i}' for s in ('previous_clip','current_clip') for i in range(1,65)]
    selection = FrameSelection(refs)
    assert selection.expand(['previous_clip:33..64','current_clip:1..16','current_clip:19'])==refs[32:80]+[refs[82]]
    assert selection.expand(dict.fromkeys(selection.groups,'*'))==refs
    assert selection.expand(refs)==refs
    for invalid in ([],['current_clip:1..4','current_clip:4'],['current_clip:3','current_clip:1'],
                    ['previous_clip:3'],['current_clip:65'],['previous_clip:64..current_clip:1']):
        with pytest.raises(ValueError):
            selection.expand(invalid)


def test_dense_contract_enforces_selection_with_provider_supported_enums():
    from pipeline.support_witness import CURRENT_POLICY, decision_schema, decode_witnesses, selection_contract
    from pipeline.llm_options import ark_output_schema
    from jsonschema import Draft202012Validator
    payload = {'cases':{f'goal{i}':{} for i in range(8)},'evidence_policy':CURRENT_POLICY,
        'visual_evidence':{'sources':[{'scope':s,'frames':[{'index':i} for i in range(1,65)]}
                                     for s in ('previous_clip','current_clip')]}}
    selection,packed,limit,budget = selection_contract(payload)
    assert packed and 32<=limit and budget<=8192
    value = {'decisions':{k:{'requirement':'fulfilled','issue':'none','finding':'visible',
                              'evidence':dict.fromkeys(selection.groups,'*')} for k in payload['cases']}}
    wire = Draft202012Validator(ark_output_schema(decision_schema(payload)))
    wire.validate(value)
    proof = decode_witnesses(value,payload,wire=True)
    assert all(row['witness']['evidence']==selection.addresses for row in proof.values())
    value['decisions']['goal0']['evidence']['g1']='AA'
    assert not wire.is_valid(value)


@pytest.mark.parametrize('topic', ['双人舞','货物交接'])
@pytest.mark.parametrize('mode', ['normal','reviewed'])
@pytest.mark.asyncio
async def test_full_delivery_with_dense_frame_citations(scheduled_services,topic,mode):
    from test_full_production_flow import completion
    from pipeline.orchestrator import VideoPipeline
    brief,services = scheduled_services(topic)
    create = services.create
    seen = []
    def observed(**request):
        response = create(**request)
        content = request['messages'][-1]['content']
        if isinstance(content,str):
            task = json.loads(content)
            if task.get('visual_evidence') and 'cases' in task:
                data = json.loads(response.choices[0].message.content)
                frames = task['visual_evidence']['sources'][-1]['frames']
                for row in data['decisions'].values():
                    earlier = [r for r in row['evidence'] if not r.startswith('current_clip:')]
                    refs = [f'current_clip:{f["index"]}' for f in frames]
                    row['evidence'] = earlier+(['current_clip:1..8',*refs[8:]] if topic=='双人舞' else refs)
                seen.append(len(frames))
                return completion(data)
        return response
    services.create = observed
    pipeline = VideoPipeline(resolution='480p',platforms=['youtube'],paid_take_budget=3,
                             take_policy='single_pass',delivery_mode=mode)
    final = await pipeline.run(brief)
    assert Path(final).is_file() and len(services.submissions)==len(seen)==3 and min(seen)>8
    assert await VideoPipeline.from_workspace(pipeline.workspace).run()==final
    assert len(services.submissions)==3


@pytest.mark.asyncio
async def test_real_workspace_recovers_to_next_continuation_without_a_provider_call(tmp_path,monkeypatch):
    if not RUN.exists():
        pytest.skip('原始运行未随仓库分发')
    from pipeline.orchestrator import VideoPipeline
    from pipeline.run_state import RunWorkspace
    from tools.seedance_api import SeedanceAPI
    workspace = tmp_path/'run'
    shutil.copytree(RUN,workspace)
    original = (RUN/'run_manifest.json').read_bytes()
    class NextEntry(BaseException):
        pass
    def stop(**request):
        content = request['messages'][-1]['content']
        entry = json.loads(content)
        assert entry['planned_shot']['shot_id']==2 and entry['motion_match']
        raise NextEntry
    forbidden = lambda *a,**kw: pytest.fail('existing footage must be reviewed offline')
    monkeypatch.setattr('pipeline.continuation.OpenAI',lambda **kw:NS(chat=NS(completions=NS(create=stop))))
    monkeypatch.setattr('pipeline.semantic_review.OpenAI',forbidden)
    for name in ('generate','poll_task','download_video'):
        monkeypatch.setattr(SeedanceAPI,name,forbidden)
    submitted = (workspace/'submission_requests/shot_002_attempt_001.json').exists()
    with pytest.raises(RuntimeError, match='Shot 2') if submitted else pytest.raises(NextEntry):
        await VideoPipeline.from_workspace(workspace).run()
    manifest = RunWorkspace.resume(workspace).manifest
    assert len(manifest.paid_take_budget.reservations)==(2 if submitted else 1) and manifest.shots['1'].review_warnings
    assert (RUN/'run_manifest.json').read_bytes()==original


@pytest.mark.parametrize(('fault','code'),[
    ('bad_ref','response_contract'),('wrong_json','invalid_json'),('length','output_limit'),
    ('no_response','no_response'),('refused','incomplete_or_refused')])
def test_diagnostics_distinguish_returned_content_and_absent_response(tmp_path,fault,code):
    from pipeline.observation_support import verify_support
    from pipeline.support_record import SupportFailure
    catalog = {'criteria':{'g':{'kind':'completion','action':'Package received.'}}}
    raw = {'observations':{'g':{'status':'satisfied','observation':'Package in receiver hands.',
                                'sample_indices':[1]}}}
    calls = []
    def create(**request):
        calls.append(request)
        if fault=='no_response':
            raise TimeoutError('sensitive connection details must stay out of diagnostics')
        return NS(choices=[NS(finish_reason='length' if fault=='length' else 'stop',message=NS(
            refusal='refusal' if fault=='refused' else None,
            content='!' if fault=='wrong_json' else '{"decisions":{"g":"invalid"}}'))])
    for _ in range(2):
        with pytest.raises(SupportFailure) as error:
            verify_support(catalog,raw,client=NS(chat=NS(completions=NS(create=create))),
                           model='offline',cache_dir=tmp_path,video_hash='same')
        assert error.value.code==code and 'sensitive' not in str(error.value)
    record = json.loads(next((tmp_path/'support').glob('*.json')).read_text())
    assert len(calls)==1 and ('response' in record)==(fault!='no_response')
