import hashlib
import time

import pytest

from pipeline.provider_materials import _write
from tools.previs_host import hosted_movie, prepare_host
from tools import previs_tunnel


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr('config.ARK_API_KEY_SEEDANCE','test-lease')
    sha = hashlib.sha256(b'plate').hexdigest()
    movie = tmp_path/(sha+'.mp4')
    movie.write_bytes(b'plate')
    url = f'https://one.trycloudflare.com/{sha}.mp4'
    state = movie.with_suffix('.lease.json')
    receipt = dict(version=1,sha256=sha,url=url,expires_at=time.time()+120)
    _write(state,receipt)
    monkeypatch.setattr('tools.previs_tunnel.quick_tunnel',lambda *_:pytest.fail('rotated endpoint'))
    return movie,sha,state,receipt


def test_formal_consumer_uses_prepared_url_or_fails_closed(frozen,monkeypatch):
    movie,sha,state,receipt = frozen
    monkeypatch.setattr('tools.previs_host.subprocess.Popen',lambda *_a,**_k:pytest.fail('new lease'))
    assert prepare_host(movie,sha)==receipt
    with hosted_movie(movie,sha) as prepared:
        assert prepared==receipt['url']
    _write(state,{**receipt,'expires_at':time.time()-1})
    with pytest.raises(ValueError,match='过期'):
        with hosted_movie(movie,sha):
            pytest.fail('expired lease admitted')


@pytest.mark.parametrize('damage',['missing','tampered','changed_file'])
def test_prepared_host_cannot_silently_replace_missing_or_changed_material(frozen,damage):
    movie,sha,state,_ = frozen
    prepare_host(movie,sha)
    if damage=='missing':
        state.unlink()
    elif damage=='tampered':
        state.write_text('{}')
    else:
        movie.write_bytes(b'other')
    with pytest.raises(ValueError):
        with hosted_movie(movie,sha):
            pytest.fail('broken receipt admitted')


def test_waits_on_registered_address_only_for_transient_readiness(monkeypatch):
    seen = []
    def verify(url,sha):
        seen.append((url,sha))
        if len(seen)==1:
            raise previs_tunnel.ReferenceNotReady('edge not ready')
        raise ValueError('digest mismatch')
    monkeypatch.setattr(previs_tunnel,'verify_reference_video_url',verify)
    monkeypatch.setattr(previs_tunnel.time,'sleep',lambda _: None)
    with pytest.raises(ValueError,match='digest mismatch'):
        previs_tunnel.wait_public('https://one.example/file','digest')
    assert seen==[('https://one.example/file','digest')]*2


def test_explicit_renewal_replaces_only_endpoint_after_verification(frozen, monkeypatch):
    from io import StringIO
    from types import SimpleNamespace
    import json
    from tools import previs_host
    movie, sha, _, previous = frozen
    updated = {**previous, 'url': f'https://two.trycloudflare.com/{sha}.mp4'}
    process = SimpleNamespace(stdout=StringIO(json.dumps(updated) + '\n'))
    monkeypatch.setattr(previs_host.select, 'select', lambda streams, *_: (streams, [], []))
    monkeypatch.setattr(previs_host.subprocess, 'Popen', lambda *a, **kw: process)
    assert prepare_host(movie, sha, renew=True) == updated
    with hosted_movie(movie, sha) as endpoint:
        assert endpoint == updated['url']
