"""创建副作用的可追查证据；不记录异常正文、认证头或签名地址。"""
from pathlib import Path

from pipeline.diagnostic_utils import creation_diagnostic, identifier
from pipeline.errors import GenerationReadinessError
from pipeline.fs_utils import atomic_write_json


def record_submission_result(root: Path, shot_id: int, attempt: int, result: dict) -> None:
    """先持久化白名单结果，再改变本地预算或镜头状态；不覆盖历史结果。"""
    from pipeline.models import SubmissionDiagnosticState
    from pydantic import ValidationError
    diagnostic = result.get('submission_diagnostic')
    try:
        if diagnostic is not None:
            diagnostic = SubmissionDiagnosticState.model_validate(diagnostic).model_dump(
                mode='json', exclude_none=True)
    except ValidationError as exc:
        raise GenerationReadinessError('提交诊断不符合持久化契约；保留预算，停止生成') from exc
    payload = {'version': 'submission-result-v1', 'shot_id': shot_id, 'attempt': attempt,
               'status': result.get('status'), 'error_type': result.get('error_type'),
               'provider_task_id': identifier(result.get('provider_task_id')),
               'submission_diagnostic': diagnostic}
    path = Path(root) / 'submission_results' / f'shot_{shot_id:03d}_attempt_{attempt:03d}.json'
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise GenerationReadinessError('已有提交结果证据；未覆盖或重新生成')
        atomic_write_json(path, payload)
        path.chmod(0o600)
    except OSError as exc:
        raise GenerationReadinessError('提交结果证据无法保存；保留预算，停止生成') from exc
