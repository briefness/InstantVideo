"""重演核对覆盖实际输入的原视频，不把参考角色名误当作时序隔离能力。"""
import math

from pipeline.provider_materials import _source
from pipeline.readiness import GenerationReadinessError
from tools.sequence_reuse import measure_reuse, VERSION


def reference_sources(images: list[str], provenance: dict) -> list[dict]:
    bindings = (provenance.get('provider_materials') or {}).get('bindings', [])
    expected = {b['source_sha256'] for b in bindings if b.get('media_type') == 'video_url'}
    if len(expected) > 3:
        raise GenerationReadinessError('原视频参考范围超出正式请求上限')
    if not expected:
        return []
    found = {}
    for image in dict.fromkeys(images):
        source = _source(image)
        if source is None:
            continue
        observation, receipt = source
        digest = receipt['video_sha256']
        if digest in expected:
            found[digest] = {'path': observation['video'], 'sha256': digest, 'duration': receipt['duration']}
    if expected != found.keys():
        raise GenerationReadinessError('无法核对实际请求引用的原视频，不能只检查上一镜后宣称连续')
    return [found[key] for key in sorted(found)]


def measure_reference_reuse(previous: str, current: str, previous_duration: float,
                            current_duration: float, references: list[dict] | None = None) -> dict:
    if references is not None and (not isinstance(references, list) or len(references) > 3):
        raise ValueError('原视频核对来源数量无效')
    primary = measure_reuse(previous, current, previous_duration, current_duration)
    comparisons = [primary]
    seen = {primary['previous_sha256']}
    for source in references or []:
        if (not isinstance(source, dict) or set(source) != {'path', 'sha256', 'duration'}
                or not isinstance(source['path'], str) or not isinstance(source['sha256'], str)
                or len(source['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in source['sha256'])
                or type(source['duration']) not in (int, float)
                or not math.isfinite(source['duration']) or not 0 < source['duration'] <= 30):
            raise ValueError('原视频核对来源无效')
        if source['sha256'] in seen:
            continue
        result = measure_reuse(source['path'], current, source['duration'], current_duration)
        if result['previous_sha256'] != source['sha256']:
            raise ValueError('原视频核对来源内容已变化')
        comparisons.append(result)
        seen.add(source['sha256'])
    replay = next((r for r in comparisons if r['status'] in {'replayed_prefix', 'replayed_interval'}), None)
    return {**(replay or primary), 'version': VERSION,
            'scope': 'submitted-references-and-previous-v1', 'comparisons': comparisons}
