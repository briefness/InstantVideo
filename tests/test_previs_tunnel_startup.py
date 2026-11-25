import hashlib
import io
import json

import pytest

from tools import previs_tunnel


@pytest.mark.parametrize('line,reason', [
    ('failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": EOF', '连接提前关闭'),
    ('quick tunnel provisioning failed with status 429: private body', 'HTTP 429'),
    ('failed to request quick Tunnel: dial tcp: lookup api.trycloudflare.com: no such host', 'DNS'),
    ('no recent network activity: i/o timeout', '超时'),
])
def test_allocation_failure_keeps_safe_cause_and_never_rotates(tmp_path,monkeypatch,line,reason):
    sha = hashlib.sha256(b'frozen').hexdigest()
    movie = tmp_path/(sha+'.mp4')
    movie.write_bytes(b'frozen')
    starts = []
    class Child:
        stderr = io.StringIO('INF Requesting new quick Tunnel on trycloudflare.com...\n'
                             +line+' token=secret\n')
        def poll(self):
            return 1
    def start(*args,**kwargs):
        assert not starts, 'resume attempted another allocation'
        starts.append(args)
        return Child()
    monkeypatch.setattr(previs_tunnel.shutil,'which',lambda _: '/fake/cloudflared')
    monkeypatch.setattr(previs_tunnel.subprocess,'Popen',start)
    with pytest.raises(ValueError,match=reason) as exc:
        with previs_tunnel.quick_tunnel(movie,sha):
            pytest.fail('failed registration produced a URL')
    assert 'secret' not in str(exc.value) and len(starts)==1
    evidence=json.loads(movie.with_suffix('.hosting-failure.json').read_text())
    assert evidence['stage']=='allocation' and evidence['sha256']==sha and evidence['exit_code']==1
    assert reason in evidence['cause'] and 'secret' not in str(evidence)
    from tools.previs_host import hosted_movie
    with pytest.raises(ValueError,match='冻结镜头预检'):
        with hosted_movie(movie,sha):
            pytest.fail('resume tried to replace a failed host')
    assert len(starts)==1
