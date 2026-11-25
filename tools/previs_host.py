"""Keep one verified Quick Tunnel alive across a frozen preflight and a later resume."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import time

from pipeline.errors import GenerationReadinessError
from pipeline.sealed_receipt import read_sealed_json as _read, write_sealed_json as _write
from tools.reference_video_url import MAX_VIDEO_REFERENCE_BYTES, validate_public_video_url


LEASE_SECONDS = 3600


@contextmanager
def _lock(path, mode):
    fd = os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,mode)
        yield
    finally:
        os.close(fd)


def _check_movie(movie, sha):
    if (movie.name!=sha+'.mp4' or not re.fullmatch('[a-f0-9]{64}',sha) or movie.is_symlink()
            or not movie.is_file() or not 0<movie.stat().st_size<=MAX_VIDEO_REFERENCE_BYTES):
        raise GenerationReadinessError('冻结预演文件无效')
    with movie.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=sha:
            raise GenerationReadinessError('冻结预演文件指纹已变化')


def _check_receipt(record, sha):
    url = record.get('url')
    parts = validate_public_video_url(url)
    if (record.get('version')!=1 or record.get('sha256')!=sha or parts.path!=f'/{sha}.mp4'
            or not re.fullmatch(r'[a-z0-9-]+\.trycloudflare\.com',parts.hostname)
            or type(record.get('expires_at')) not in (int,float) or not math.isfinite(record['expires_at'])):
        raise GenerationReadinessError('预演租约与冻结文件不匹配')
    return record


def _terminate_prior_host(receipt: dict) -> None:
    pid = receipt.get('pid')
    if type(pid) is int and pid > 1 and pid != os.getpid():
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def prepare_host(movie, sha, *, renew=False):
    """Only an explicit preparation can publish a new persistent lease."""
    movie = Path(movie).absolute()
    _check_movie(movie,sha)
    state = movie.with_suffix('.lease.json')
    with _lock(movie.with_suffix('.prepare.lock'),fcntl.LOCK_EX):
        prior_receipt = None
        if state.exists() or state.is_symlink():
            prior_receipt = _check_receipt(_read(state),sha)
            if prior_receipt['expires_at']>time.time() and not renew:
                return prior_receipt
        proc = subprocess.Popen([sys.executable,'-m','tools.previs_host',str(movie),sha],
            cwd=Path(__file__).resolve().parents[1],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,start_new_session=True,text=True)
        try:
            if not select.select([proc.stdout],[],[],180)[0]:
                raise GenerationReadinessError('等待冻结预演托管超时')
            raw = proc.stdout.readline(4096)
            if not raw:
                raise GenerationReadinessError('预演托管进程在核验前退出')
            result = json.loads(raw)
            if 'error' in result:
                raise GenerationReadinessError(result['error'])
            receipt = _check_receipt(result,sha)
            if prior_receipt is not None:
                _terminate_prior_host(prior_receipt)
            _write(state,receipt)
            return receipt
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            raise
        finally:
            proc.stdout.close()


@contextmanager
def hosted_movie(movie,sha):
    from tools.previs_tunnel import quick_tunnel
    state = movie.with_suffix('.lease.json')
    if not state.exists() and not state.is_symlink():
        if movie.with_suffix('.hosting-failure.json').exists():
            raise GenerationReadinessError('此冻结预演已有托管失败记录，请执行冻结镜头预检以准备可复用链接')
        if movie.with_suffix('.prepare.lock').exists():
            raise GenerationReadinessError('冻结预演的托管记录缺失或准备未完成，请重新执行冻结镜头预检')
        with quick_tunnel(movie,sha) as url:
            yield url
        return
    with _lock(movie.with_suffix('.use.lock'),fcntl.LOCK_SH):
        receipt = _check_receipt(_read(state),sha)
        if receipt['expires_at']<=time.time():
            raise GenerationReadinessError('当前预演租约已过期，请重新执行冻结镜头预检')
        _check_movie(movie,sha)
        yield receipt['url']


def _serve(movie,sha):
    from tools.previs_tunnel import quick_tunnel
    def stop(*_):
        raise SystemExit(1)
    signal.signal(signal.SIGTERM,stop)
    with quick_tunnel(movie,sha) as url:
        receipt = dict(version=1,sha256=sha,url=url,expires_at=time.time()+LEASE_SECONDS,pid=os.getpid())
        print(json.dumps(receipt),flush=True)
        time.sleep(LEASE_SECONDS)
        # Allow a submission which entered before expiry to finish fetching.
        with _lock(movie.with_suffix('.use.lock'),fcntl.LOCK_EX):
            pass


if __name__=='__main__':
    try:
        _serve(Path(sys.argv[1]),sys.argv[2])
    except (ValueError,OSError) as exc:
        print(json.dumps({'error':str(exc) if isinstance(exc,ValueError) else '预演托管启动失败'}),flush=True)
        sys.exit(1)
