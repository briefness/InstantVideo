"""Read-only recovery of completed review calls and safe, stage-specific diagnostics."""
from dataclasses import dataclass
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

from pipeline.structured_response import load_unique_json


@dataclass
class SupportFailure(ValueError):
    code: str
    detail: str

    def __str__(self):
        return self.detail


def response_body(record):
    choices = record.get('choices') if isinstance(record,dict) else None
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        raise SupportFailure('invalid_envelope','核对响应已返回，候选数量或结构不符合契约')
    choice = choices[0]
    if choice.get('finish_reason')=='length':
        raise SupportFailure('output_limit','输出达到上限，未获得完整判定')
    if choice.get('finish_reason')!='stop' or choice.get('refused') is not False:
        raise SupportFailure('incomplete_or_refused','核对响应未完整结束或已被拒绝')
    try:
        return load_unique_json(choice['content'])
    except (KeyError,TypeError,ValueError) as exc:
        raise SupportFailure('invalid_json','核对响应已返回，正文不是完整且键唯一的 JSON') from exc


def bound_record(path, saved):
    digest = hashlib.sha256(json.dumps(saved['input'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return digest == path.stem == saved.get('input_hash')


def previous_failure(saved):
    prefix = '已有未完成或失败核对：'
    if saved.get('failure_detail'):
        return SupportFailure(saved['failure_code'],prefix+saved['failure_detail'])
    if 'response' not in saved:
        return SupportFailure('no_recorded_response',prefix+'未保存完整响应；不能确定调用结果')
    try:
        body = response_body(saved['response'])
    except SupportFailure as exc:
        return SupportFailure(exc.code,prefix+str(exc))
    schema = saved['input'].get('schema')
    if schema:
        err = next(Draft202012Validator(schema).iter_errors(body),None)
        if err:
            field = '/'.join(map(str,err.absolute_path)) or 'decisions'
            return SupportFailure('response_contract',prefix+f'响应已返回，记录中的证据契约不符（{field}，{err.validator}）')
    return SupportFailure('unverified_record',prefix+'已取得响应，缺少可采用的完整核对证明')


def verify_recorded_proof(saved):
    """A cached proof must expand to exactly what the independent call selected."""
    from pipeline.support_witness import decode_witnesses
    wire = bool(saved['input'].get('selection_protocol') and not saved.get('replayed_from'))
    expected = decode_witnesses(response_body(saved.get('response')),saved['input']['payload'],wire=wire,
                                schema=saved['input'].get('schema') if wire else None)
    decisions = saved.get('proof',{}).get('decisions',{})
    if (decisions.keys()!=expected.keys() or any(not isinstance(decisions[k],dict)
            or any(decisions[k].get(field)!=v for field,v in row.items()) for k,row in expected.items())):
        raise SupportFailure('proof_mismatch','已保存的核对证明与原始响应引用或结论不符')


def recoverable_selection(path, saved):
    """Replay only representation errors with one lossless selection of original frames."""
    from pipeline.support_witness import CURRENT_POLICY, decode_witnesses
    bound = saved['input']
    if (saved.get('state')!='failed' or saved.get('error_type')!='ValueError'
            or bound.get('payload',{}).get('evidence_policy')!=CURRENT_POLICY
            or not saved.get('source_observation_hash') or not bound_record(path,saved)):
        return None
    try:
        body = response_body(saved.get('response'))
        errors = list(Draft202012Validator(bound['schema']).iter_errors(body))
        if not errors:
            return None
        if bound.get('selection_protocol') == 'catalog-selection-v1' and saved.get('failure_code')=='response_contract':
            from pipeline.frame_selection import FrameSelection, subset_members
            from pipeline.support_witness import evidence_addresses
            groups = FrameSelection(evidence_addresses(bound['payload'])).groups
            equivalent = deepcopy(body)
            for e in errors:
                if e.validator!='enum' or len(e.path)!=4 or e.path[0]!='decisions' or e.path[2]!='evidence':
                    return None
                _, key, _, group = e.path
                members = subset_members(len(groups[group]))
                indices = members[e.instance]
                replacement = next((v for v in e.validator_value if members.get(v)==indices), None)
                if replacement is None:
                    return None
                equivalent['decisions'][key]['evidence'][group] = replacement
            if not Draft202012Validator(bound['schema']).is_valid(equivalent):
                return None
        elif (bound.get('selection_protocol') or saved.get('failure_code')
              or any(e.validator!='maxItems' or e.validator_value!=8 or len(e.path)!=3
                     or e.path[0]!='decisions' or e.path[-1]!='evidence' for e in errors)):
            return None
        decode_witnesses(body,bound['payload'])
        return body
    except (ValueError,KeyError,TypeError):
        return None


def primary_for_selection(cache_dir, marker):
    """Reconstruct a provider response only when the bound primary and secondary
    records both exist. No request, verdict, or historical file is rewritten."""
    if marker.get('response')!={} or not isinstance(marker.get('response_path'),str):
        return None
    candidates = []
    for path in (cache_dir/'support').glob('*.json'):
        if path.is_symlink() or path.stat().st_size>2_000_000:
            raise ValueError('核对历史记录不可确认')
        saved = load_unique_json(path.read_text())
        if not isinstance(saved,dict) or not isinstance(saved.get('input'),dict):
            raise ValueError('核对历史记录格式无效')
        if saved['input'].get('video_hash')==marker['video_hash'] and recoverable_selection(path,saved) is not None:
            candidates.append(saved)
    if len(candidates)!=1:
        return None
    # Resolve only inside this workspace, even when replaying a copied run.
    folder = cache_dir/'responses'/marker['video_hash']
    path = folder/Path(marker['response_path']).name
    if (not path.is_file() or path.resolve().parent!=cache_dir.resolve()/'responses'/marker['video_hash']
            or path.is_symlink() or path.stat().st_size>2_000_000):
        return None
    raw = load_unique_json(path.read_text())
    if (any(raw.get(k)!=marker[k] for k in ('contract_hash','evaluator_hash','video_hash'))
            or len(raw.get('attempts',[]))!=1):
        return None
    primary = raw['attempts'][0]
    if primary.get('model')!=candidates[0]['input']['model']:
        raise ValueError('初审原始响应与已绑定的模型不符')
    body = response_body(primary)
    digest = hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if digest!=candidates[0]['source_observation_hash']:
        raise ValueError('核对记录与初审原始响应的指纹不符')
    return path, primary


def primary_for_judgment(cache_dir, marker):
    """回放已完成的初审；独立证据另按相同原片、问题、模型及指纹做只读匹配。"""
    folder = cache_dir / 'responses' / marker['video_hash']
    if folder.resolve() != cache_dir.resolve() / 'responses' / marker['video_hash']:
        raise ValueError('初审响应目录不属于当前工作区')
    matches = []
    for path in folder.glob('*.json'):
        if path.is_symlink() or path.stat().st_size > 2_000_000:
            raise ValueError('初审响应不可验证')
        record = load_unique_json(path.read_text())
        if any(record[k] != marker[k] for k in ('contract_hash', 'evaluator_hash', 'video_hash')):
            continue
        attempts = record['attempts']
        if len(attempts) == 1 and response_body(attempts[0]) == marker['response']:
            matches.append((path, attempts[0]))
    if len(matches) != 1:
        raise ValueError('缺少唯一可复核的原始初审响应；未重复调用')
    return matches[0]
