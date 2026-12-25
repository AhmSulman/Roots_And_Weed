"""
Where the app looks for audio and where it writes results.

Desktop: browse from the home folder, write to ./okf_output next to main.py.

Android: the home folder is the app's private sandbox, which the user can't
browse into or see from other apps. So we
  * start the file picker at shared storage (/storage/emulated/0),
  * ask for the audio-read permission first (READ_MEDIA_AUDIO on Android 13+,
    READ_EXTERNAL_STORAGE before that), and
  * write into Music/OKF, where file managers, DAWs and music players see it.
    Android 11+ lets any app create media files there without a permission.
    On Android 10 and older that needs WRITE_EXTERNAL_STORAGE; if it isn't
    granted (or a device refuses), fall back to the app's own external folder
    (Android/data/<package>/files/OKF), which is still reachable over USB and
    from most file managers.
"""
import os

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESKTOP_OUTPUT_DIR = os.path.join(APP_DIR, "okf_output")


def _platform():
    try:
        from kivy.utils import platform
    except Exception:  # pragma: no cover - Kivy always present in the app
        return "desktop"
    return platform


def _android_sdk_int():
    from jnius import autoclass

    return autoclass("android.os.Build$VERSION").SDK_INT


def _is_writable(path):
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".okf_write_test")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
        return True
    except OSError:
        return False


def browse_root():
    """Folder the file picker opens in."""
    if _platform() == "android":
        try:
            from android.storage import primary_external_storage_path

            root = primary_external_storage_path()
            if root and os.path.isdir(root):
                return root
        except Exception:
            pass
        return "/storage/emulated/0"
    return os.path.expanduser("~")


def _android_fallback_dir():
    from jnius import autoclass

    activity = autoclass("org.kivy.android.PythonActivity").mActivity
    ext = activity.getExternalFilesDir(None)
    base = ext.getAbsolutePath() if ext is not None else activity.getFilesDir().getAbsolutePath()
    return os.path.join(base, "OKF")


def output_dir():
    """Base folder for converted files, stems and recordings (created if missing)."""
    if _platform() != "android":
        os.makedirs(DESKTOP_OUTPUT_DIR, exist_ok=True)
        return DESKTOP_OUTPUT_DIR
    music = os.path.join(browse_root(), "Music", "OKF")
    if _is_writable(music):
        return music
    fallback = _android_fallback_dir()
    os.makedirs(fallback, exist_ok=True)
    return fallback


def sub_dir(name):
    path = os.path.join(output_dir(), name)
    os.makedirs(path, exist_ok=True)
    return path


def _storage_permissions():
    """Permissions needed to read audio files (and, on old Android, write Music/)."""
    sdk = _android_sdk_int()
    if sdk >= 33:
        return ["android.permission.READ_MEDIA_AUDIO"]
    perms = ["android.permission.READ_EXTERNAL_STORAGE"]
    if sdk <= 29:
        perms.append("android.permission.WRITE_EXTERNAL_STORAGE")
    return perms


def request_storage_permission(callback):
    """Calls callback(granted: bool). Asks at runtime on Android, no-op elsewhere.

    `granted` reflects the read permission only: the picker is still useful
    without the old-Android write permission (output falls back, see above).
    """
    if _platform() != "android":
        callback(True)
        return
    from android.permissions import check_permission, request_permissions

    perms = _storage_permissions()
    if all(check_permission(p) for p in perms):
        callback(True)
        return

    def _on_result(permissions, grants):
        result = dict(zip(permissions, grants))
        callback(bool(result.get(perms[0], False)))

    request_permissions(perms, _on_result)
