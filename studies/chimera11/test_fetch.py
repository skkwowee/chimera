import hashlib
import io

import pytest
import study


@pytest.mark.parametrize("status", [200, 206])
def test_partial_recovery(tmp_path, monkeypatch, status):
    raw = b"PBDEMS2\0example"
    f = dict(path="map.dem", size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(study, "root", tmp_path)
    (tmp_path / "map.part").write_bytes(raw[:8])
    calls = []

    def response(req, timeout):
        calls.append(req.get_header("Range"))
        stream = io.BytesIO(raw[8:] if status == 206 else raw)
        stream.status = status
        stream.headers = {"Content-Range": "bytes 8-14/15"}
        return stream

    monkeypatch.setattr(study, "urlopen", response)
    study.fetch(f)
    study.fetch(f)
    assert calls == ["bytes=8-"]
    assert (tmp_path / "map.dem").read_bytes() == raw
