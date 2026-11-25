"""A scoped, read-only public lease for one content-addressed blocking movie."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

from pipeline.errors import GenerationReadinessError
from pipeline.fs_utils import atomic_write_json
from tools.serve_motion_reference import reference_server
from tools.reference_video_url import MAX_VIDEO_REFERENCE_BYTES, ReferenceNotReady, verify_reference_video_url


def _startup_cause(line):
    """Extract transport evidence without retaining URLs, credentials or response bodies."""
    text = line.casefold()
    status = re.search(r'quick tunnel provisioning failed with status ([1-5]\d{2})\b', text)
    if status:
        return '注册接口返回 HTTP '+status[1]
    for markers, cause in (
            (('no such host', 'server misbehaving', 'temporary failure in name resolution'), 'DNS 解析失败'),
            (('x509:', 'certificate verify'), 'TLS 证书校验失败'),
            (('timeout', 'deadline exceeded'), '网络操作超时'),
            (('connection reset', ' eof'), '连接提前关闭'),
            (('connection refused',), '连接被拒绝'),
            (('failed to unmarshal quick tunnel',), '注册响应格式无效'),
            (('quick tunnel provisioning failed',), '注册接口拒绝分配')):
        if any(marker in text for marker in markers):
            return cause
    return None


def wait_public(url, sha, timeout=90):
    deadline = time.monotonic()+timeout
    delay = 1.
    while True:
        try:
            verify_reference_video_url(url,sha)
            return
        except ReferenceNotReady as exc:
            remaining = deadline-time.monotonic()
            if remaining<=0:
                raise GenerationReadinessError('同一预演地址在等待期内仍未公开可读') from exc
            time.sleep(min(delay,remaining))
            delay = min(delay*2,8.)
        except ValueError as exc:
            raise GenerationReadinessError(str(exc)) from exc


@contextmanager
def quick_tunnel(movie: Path, sha: str):
    binary = shutil.which('cloudflared')
    if not binary:
        raise GenerationReadinessError('动态预演托管需要 cloudflared 或已有的 HTTPS 静态服务')
    if (not re.fullmatch('[0-9a-f]{64}', sha) or movie.is_symlink()
            or not movie.is_file() or not 0 < movie.stat().st_size <= MAX_VIDEO_REFERENCE_BYTES):
        raise GenerationReadinessError('缺少可核验的本地动态预演文件')
    payload = movie.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise GenerationReadinessError('本地预演与冻结分镜的文件指纹不符')
    with reference_server(payload, sha) as server:
        origin = threading.Thread(target=server.serve_forever, daemon=True)
        process = subprocess.Popen([
            binary, 'tunnel', '--config', os.devnull, '--no-autoupdate', '--protocol', 'http2',
            '--metrics', '127.0.0.1:0', '--url', f'http://127.0.0.1:{server.server_port}'
        ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, errors='replace', env={key:os.environ[key] for key in
                ('PATH','HOME','TMPDIR','LANG','SSL_CERT_FILE','HTTPS_PROXY','https_proxy') if key in os.environ})
        ready = threading.Event()
        base = None
        registered = False
        cause = None
        def monitor():
            nonlocal base, registered, cause
            for line in process.stderr:
                cause = _startup_cause(line) or cause
                found = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com(?=[\s|]|$)', line)
                if found:
                    base = found[0]
                if 'Registered tunnel connection' in line:
                    registered = True
                if registered and base:
                    ready.set()
            ready.set()
        reader = threading.Thread(target=monitor, daemon=True)
        origin.start()
        reader.start()
        try:
            signaled = ready.wait(45)
            exit_code = process.poll()
            if not signaled or not base or not registered or exit_code is not None:
                stage = '连接边缘节点' if base else '获取公网地址'
                reason = cause or ('就绪等待超时' if not signaled else '进程输出结束，未报告具体原因')
                atomic_write_json(movie.with_suffix('.hosting-failure.json'), {
                    'observed_at':datetime.now(timezone.utc).isoformat(), 'sha256':sha,
                    'stage':'edge_registration' if base else 'allocation',
                    'exit_code':exit_code, 'cause':reason,
                })
                raise GenerationReadinessError(f'Cloudflare 临时托管未就绪（{stage}，{reason}）；已停止视频提交')
            url = f'{base}/{sha}.mp4'
            wait_public(url,sha)
            yield url
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(5)
                    except subprocess.TimeoutExpired:
                        pass
            reader.join(timeout=5)
            process.stderr.close()
            server.shutdown()
            origin.join(timeout=5)
