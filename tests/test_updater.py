import hashlib
import io
import pytest
from dubber import updater


def release(version, dev=False, checksum_asset=True, digest=None):
    name = f"DUBBER_Setup_{version}.exe"
    tag = "v"+version
    url = updater.BASE+tag+"/"+name
    assets = [{"name":name,"size":4,"browser_download_url":url}]
    if checksum_asset:
        assets.append({"name":name+".sha256","browser_download_url":url+".sha256"})
    if digest:
        assets[0]["digest"] = digest
    return {"tag_name":tag,"prerelease":dev,"assets":assets}


def test_channels():
    releases = [release("0.3.2"), release("0.3.10", True), release("0.3.9", True)]
    assert updater.select_update(releases,"0.3.1")["version"] == "0.3.2"
    assert updater.select_update(releases,"0.3.1",True)["version"] == "0.3.10"
    assert updater.select_update(releases,"0.3.10",True) is None


def test_reject_untrusted_or_incomplete_release():
    r = release("0.3.2")
    r["assets"][0]["browser_download_url"] = "https://example.org/setup.exe"
    assert updater.select_update([r],"0.3.1",True) is None
    r = release("0.3.2")
    r["assets"].pop()
    assert updater.select_update([r],"0.3.1",True) is None


@pytest.mark.parametrize("valid",[True,False])
def test_download_checksum(tmp_path,monkeypatch,valid):
    update = updater.select_update([release("0.3.2")],"0.3.1")
    payload = b"test"
    digest = hashlib.sha256(payload if valid else b"wrong").hexdigest()
    monkeypatch.setattr(updater,"request",lambda url:io.BytesIO(
        digest.encode() if url.endswith(".sha256") else payload))
    if valid:
        path = updater.download_update(update,tmp_path)
        assert path.read_bytes() == payload
    else:
        with pytest.raises(ValueError):
            updater.download_update(update,tmp_path)
        assert not list(tmp_path.iterdir())



def test_existing_release_uses_github_asset_digest():
    digest = hashlib.sha256(b"test").hexdigest()
    update = updater.select_update(
        [release("0.3.5", checksum_asset=False, digest="sha256:"+digest)],
        "0.3.4",
    )
    assert update is not None
    assert update["checksum_url"] is None
    assert update["checksum"] == digest


def test_reject_release_without_checksum_asset_or_api_digest():
    assert updater.select_update(
        [release("0.3.5", checksum_asset=False)], "0.3.4"
    ) is None


def test_download_using_github_api_digest(tmp_path, monkeypatch):
    payload = b"test"
    digest = hashlib.sha256(payload).hexdigest()
    update = updater.select_update(
        [release("0.3.5", checksum_asset=False, digest="sha256:"+digest)],
        "0.3.4",
    )
    monkeypatch.setattr(updater, "request", lambda url: io.BytesIO(payload))
    path = updater.download_update(update, tmp_path)
    assert path.read_bytes() == payload
