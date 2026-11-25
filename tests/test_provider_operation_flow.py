"""最新原始创作走正式入口，服务替身只重放历史产物与否定证据。"""
from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path

import pytest
import config

from pipeline.orchestrator import VideoPipeline
from pipeline.run_state import RunWorkspace
from test_director_intent import Responses
from test_goal_allocation import offline
from test_full_production_flow import completion
from test_presentation_flow import PresentationServices


class ReplayServices(PresentationServices):
    def create(self, **kwargs):
        content = kwargs['messages'][-1]['content']
        if isinstance(content, list):
            contract = json.JSONDecoder().raw_decode(content[0]['text'].split('Shot contract:\n', 1)[1])[0]
            self.reviews.append(contract)
            response = deepcopy(self.observations[len(self.reviews) - 1])
            # 新运行请求采样索引；仅逐项转换恰好落在当前请求采样点的历史证据。
            # 不做邻近吸附，不推断时长，不改变历史结论。
            from pipeline.sampled_timing import SAMPLE_FIELDS, SECOND_FIELDS, V2_CAUSAL_FIELDS
            times = {float(m[2]): int(m[1]) for part in content if (m := re.fullmatch(
                r'Current sample (\d+)(?: \(temporal midpoint\))? at ([\d.]+)s:', part.get('text', '')))}
            properties = kwargs['response_format']['json_schema']['schema']['properties']
            if 'sampled_timing' in properties['action_event_evidence']['items']['properties']:
                for event in response['action_event_evidence']:
                    indexed = {k: times[event.pop(s)] for k,s in zip(SAMPLE_FIELDS, SECOND_FIELDS)}
                    runs = event.pop('active_intervals')
                    timing = properties['action_event_evidence']['items']['properties']['sampled_timing']['properties']
                    if 'activity_samples' in timing:
                        statuses = ['inactive'] * timing['effect_sample']['maximum']
                        for run in runs:
                            for index in range(times[run['start_seconds']], times[run['end_seconds']] + 1):
                                statuses[index - 1] = 'active'
                        event['sampled_timing'] = {k: indexed[k] for k in V2_CAUSAL_FIELDS}
                        event['sampled_timing']['activity_samples'] = statuses
                    else:
                        event['sampled_timing'] = indexed
                        event['sampled_timing']['active_sample_runs'] = [
                            {'first_sample':times[v['start_seconds']], 'last_sample':times[v['end_seconds']]}
                            for v in runs]
            return completion(response)
        context = json.loads(content)
        if 'observed_state' in context:
            self.entries.append(context)
            return completion(deepcopy(self.entry))
        return super().create(**kwargs)


@pytest.mark.asyncio
async def test_formal_real_replay_keeps_failed_movie_failed_without_retry(tmp_path, monkeypatch):
    root = Path(__file__).parents[1] / 'output/20261112_184640_228865'
    if not root.is_dir():
        pytest.skip('本机真实运行不可用')
    names = ['storyboard.json', 'planning_semantic_review.json',
        'planning_intent_response.json', 'planning_identity_response.json',
        *(f'planning_shot_{i:03d}_response.json' for i in range(1, 5)), 'continuations/shot_002.json']
    records = {n: json.loads((root / n).read_text()) for n in names}
    hashes = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}
    sources = [root / f'shots/{n}.mp4' for n in ('shot_001', 'shot_002_rejected_1')]
    reviews = [json.loads((root / f'semantic_reviews/{hashlib.sha256(s.read_bytes()).hexdigest()}.json').read_text())
               for s in sources]
    responses = [json.loads(records[n]['content']) for n in names[2:-1]]
    unchanged = deepcopy(responses)
    services = ReplayServices(sources, Responses(*responses), verdict=records['planning_semantic_review.json']['verdict'])
    services.observations = [r['observation_response'] for r in reviews]
    services.entry = records['continuations/shot_002.json']['plan']
    for module in ('storyboard', 'planning_review', 'continuation', 'semantic_review', 'scene_binding'):
        monkeypatch.setattr(f'pipeline.{module}.OpenAI', lambda **_: services)
    monkeypatch.setattr('pipeline.generator.SeedanceAPI', lambda: services)
    monkeypatch.setattr(config, 'OUTPUT_DIR', tmp_path / 'runs')
    monkeypatch.setattr(config, 'LUTS_DIR', tmp_path / 'no-luts')
    monkeypatch.setattr(config, 'MUSIC_DIR', tmp_path / 'no-music')
    monkeypatch.setattr(config, 'ARK_API_KEY_SEEDANCE', 'offline-replay-service-key')
    intent = records['storyboard.json']['production_plan']['director_intent']
    pipeline = VideoPipeline(resolution='480p', platforms=['youtube'], planning_repair=False,
        paid_take_budget=4, take_policy='single_pass', style=intent['style_input'])
    # The archived v14 author never emitted performance keys. When used as a
    # *new* Fast planning response it must stop before the second SDK call.
    from pipeline.continuation import ContinuationUnavailableError
    with pytest.raises(ContinuationUnavailableError) as stopped:
        await pipeline.run(intent['source_request'])
    assert '预演关键帧必须逐拍对应冻结分镜' in str(stopped.value.__cause__)
    assert len(services.sdk_requests)==1 and services.sdk_requests[0]['model']=='doubao-seedance-2.0-fast'
    assert not (pipeline.workspace/'submission_requests/shot_002_attempt_001.json').exists()
    assert not (pipeline.workspace / 'final.mp4').exists()
    assert len(RunWorkspace.resume(pipeline.workspace).manifest.paid_take_budget.reservations)==1
    # Feed the two actually returned original movies to the current boundary
    # reviewer, using their own frozen contract, independently of new planning.
    from pipeline.review_policy import decide_review
    from pipeline.semantic_review import SemanticTakeReviewer
    shot = records['continuations/shot_002.json']['execution_shot']
    previous = json.loads((root/'result_admission.json').read_text())['execution_storyboard']['shots'][0]
    for mode in ('normal','strict'):
        reviewer = SemanticTakeReviewer(tmp_path/mode,review_mode=mode,client=object())
        verdict = reviewer.review(str(sources[1]),shot,previous_video_path=str(sources[0]),
            previous_shot=previous,previous_frame_path=str(root/'shots/shot_001_lastframe.jpg'))
        assert not verdict.action_handoff_valid and not decide_review(verdict,mode).allowed
    assert responses == unchanged
    assert all(hashlib.sha256((root / n).read_bytes()).hexdigest() == digest for n, digest in hashes.items())
