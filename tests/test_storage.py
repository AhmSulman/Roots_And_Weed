"""okf.storage: picker start folder, output folder and permission choice."""
import os
import sys
import types

import pytest

from okf import storage


def test_desktop_browse_root_is_home(monkeypatch):
    monkeypatch.setattr(storage, "_platform", lambda: "linux")
    assert storage.browse_root() == os.path.expanduser("~")


def test_desktop_output_dir_is_next_to_app(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "_platform", lambda: "win")
    monkeypatch.setattr(storage, "DESKTOP_OUTPUT_DIR", str(tmp_path / "okf_output"))
    out = storage.output_dir()
    assert out == str(tmp_path / "okf_output") and os.path.isdir(out)
    stems = storage.sub_dir("stems")
    assert stems == os.path.join(out, "stems") and os.path.isdir(stems)


def test_desktop_permission_is_granted_immediately(monkeypatch):
    monkeypatch.setattr(storage, "_platform", lambda: "macosx")
    got = []
    storage.request_storage_permission(got.append)
    assert got == [True]


def test_android_writes_to_music_okf_when_writable(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "_platform", lambda: "android")
    monkeypatch.setattr(storage, "browse_root", lambda: str(tmp_path))
    assert storage.output_dir() == str(tmp_path / "Music" / "OKF")


def test_android_falls_back_when_music_not_writable(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "_platform", lambda: "android")
    monkeypatch.setattr(storage, "browse_root", lambda: str(tmp_path))
    monkeypatch.setattr(storage, "_is_writable", lambda p: False)
    fallback = tmp_path / "Android" / "data" / "pkg" / "files" / "OKF"
    monkeypatch.setattr(storage, "_android_fallback_dir", lambda: str(fallback))
    assert storage.output_dir() == str(fallback) and fallback.is_dir()


@pytest.mark.parametrize(
    "sdk, expected",
    [
        (36, ["android.permission.READ_MEDIA_AUDIO"]),
        (33, ["android.permission.READ_MEDIA_AUDIO"]),
        (32, ["android.permission.READ_EXTERNAL_STORAGE"]),
        (30, ["android.permission.READ_EXTERNAL_STORAGE"]),
        (29, ["android.permission.READ_EXTERNAL_STORAGE", "android.permission.WRITE_EXTERNAL_STORAGE"]),
        (24, ["android.permission.READ_EXTERNAL_STORAGE", "android.permission.WRITE_EXTERNAL_STORAGE"]),
    ],
)
def test_android_permission_choice_by_sdk(monkeypatch, sdk, expected):
    monkeypatch.setattr(storage, "_android_sdk_int", lambda: sdk)
    assert storage._storage_permissions() == expected


def _fake_android_permissions(monkeypatch, already, grant):
    calls = {}
    mod = types.ModuleType("android.permissions")
    mod.check_permission = lambda p: p in already
    def request_permissions(perms, cb):
        calls["asked"] = list(perms)
        cb(perms, [grant(p) for p in perms])
    mod.request_permissions = request_permissions
    pkg = types.ModuleType("android")
    pkg.permissions = mod
    monkeypatch.setitem(sys.modules, "android", pkg)
    monkeypatch.setitem(sys.modules, "android.permissions", mod)
    return calls


def test_android_requests_and_reports_read_grant(monkeypatch):
    monkeypatch.setattr(storage, "_platform", lambda: "android")
    monkeypatch.setattr(storage, "_android_sdk_int", lambda: 29)
    # Read granted, legacy write refused: the picker still opens.
    calls = _fake_android_permissions(
        monkeypatch, already=set(), grant=lambda p: p.endswith("READ_EXTERNAL_STORAGE"))
    got = []
    storage.request_storage_permission(got.append)
    assert calls["asked"][0] == "android.permission.READ_EXTERNAL_STORAGE"
    assert got == [True]


def test_android_denied_read_reports_false(monkeypatch):
    monkeypatch.setattr(storage, "_platform", lambda: "android")
    monkeypatch.setattr(storage, "_android_sdk_int", lambda: 34)
    _fake_android_permissions(monkeypatch, already=set(), grant=lambda p: False)
    got = []
    storage.request_storage_permission(got.append)
    assert got == [False]


def test_android_skips_prompt_when_already_granted(monkeypatch):
    monkeypatch.setattr(storage, "_platform", lambda: "android")
    monkeypatch.setattr(storage, "_android_sdk_int", lambda: 34)
    calls = _fake_android_permissions(
        monkeypatch, already={"android.permission.READ_MEDIA_AUDIO"}, grant=lambda p: True)
    got = []
    storage.request_storage_permission(got.append)
    assert got == [True] and "asked" not in calls
