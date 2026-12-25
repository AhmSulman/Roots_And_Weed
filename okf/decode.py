"""
One audio loader for every format: file -> (float32 samples in [-1, 1], sr).

    decode(path, target_sr=22050, mono=True) -> (y, sr)

y has shape (n,) when mono, else (n, channels). Format is detected from the
file's content where possible, not only its extension.

Backends, tried in order:

  1. WAV (PCM 8/16/24/32-bit, float 32/64, extensible): okf.audio_analysis's
     built-in parser. No dependency, works everywhere, including Android.
  2. Android: the OS media stack (MediaExtractor + MediaCodec via pyjnius),
     i.e. whatever the phone itself can play -- MP3, M4A/AAC, FLAC, OGG
     Vorbis, Opus, AMR, 3GP... No native library added to the APK.
  3. Desktop, `soundfile` (libsndfile >= 1.1): MP3, FLAC, OGG/Opus, AIFF,
     CAF, W64 and more. Small wheel, no external program.
  4. Desktop, ffmpeg -- the system one on PATH, else the binary shipped in
     the `imageio-ffmpeg` wheel: everything else (M4A/AAC, WMA, WebM, MP4
     audio, AC3, ...). Raw float PCM is piped out of ffmpeg; no temp file.
"""

import os
import shutil
import subprocess

import numpy as np

from okf.audio_analysis import _resample, load_wav

# Offered in file pickers. Decoding isn't limited to these -- anything a
# backend can open works -- but this keeps the picker readable.
SUPPORTED_EXTENSIONS = [
    ".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".mp4",
    ".aif", ".aiff", ".aifc", ".caf", ".wma", ".webm", ".3gp", ".amr", ".w64",
]


class DecodeError(Exception):
    pass


def _platform():
    try:
        from kivy.utils import platform
    except ImportError:  # decoding must not require Kivy (tests, CLI use)
        return "desktop"
    return platform


def _looks_like_wav(path):
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError as e:
        raise DecodeError(f"Cannot open {path}: {e}") from e
    return len(head) == 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"


def _finish(y, sr, target_sr, mono):
    """Common tail: float32, downmix, resample."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if mono and y.ndim == 2:
        y = y.mean(axis=1)
    if target_sr and sr != target_sr and len(y):
        y = _resample(y, sr, target_sr)
        sr = target_sr
    if len(y) == 0:
        raise DecodeError("The file decoded to zero samples")
    return np.clip(y, -1.0, 1.0).astype(np.float32), int(sr)


def decode(path, target_sr=22050, mono=True):
    if not os.path.isfile(path):
        raise DecodeError(f"File not found: {path}")

    if _looks_like_wav(path):
        try:
            return load_wav(path, target_sr=target_sr, mono=mono)
        except ValueError:
            pass  # unusual WAV codec (ADPCM, mu-law, ...): let a full decoder try

    if _platform() == "android":
        return _decode_android(path, target_sr, mono)

    errors = []
    try:
        return _decode_soundfile(path, target_sr, mono)
    except DecodeError as e:
        errors.append(str(e))
    try:
        return _decode_ffmpeg(path, target_sr, mono)
    except DecodeError as e:
        errors.append(str(e))
    raise DecodeError(
        f"Could not decode {os.path.basename(path)}. " + " / ".join(errors)
    )


# -- desktop: soundfile ----------------------------------------------------

def _decode_soundfile(path, target_sr, mono):
    try:
        import soundfile as sf
    except (ImportError, OSError):
        raise DecodeError("soundfile is not installed")
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:  # sf.LibsndfileError / RuntimeError / TypeError
        raise DecodeError(f"soundfile: {e}")
    return _finish(y, sr, target_sr, mono)


# -- desktop: ffmpeg ---------------------------------------------------------

def find_ffmpeg():
    """Path to an ffmpeg binary (PATH first, then imageio-ffmpeg's), or None."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if exe and os.path.isfile(exe) else None
    except Exception:
        return None


def _probe_channels(exe, path):
    """Channel count from ffmpeg's banner (ffprobe isn't always shipped)."""
    proc = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True)
    text = proc.stderr.decode(errors="replace")
    for line in text.splitlines():
        if "Audio:" in line:
            if "mono" in line:
                return 1
            if "stereo" in line:
                return 2
            for token in line.split(","):
                token = token.strip()
                if token.endswith("channels") and token.split()[0].isdigit():
                    return int(token.split()[0])
            return 2
    raise DecodeError("ffmpeg found no audio stream in the file")


def _decode_ffmpeg(path, target_sr, mono):
    exe = find_ffmpeg()
    if not exe:
        raise DecodeError(
            "no ffmpeg available (pip install imageio-ffmpeg, or install ffmpeg on PATH)"
        )
    channels = 1 if mono else _probe_channels(exe, path)
    cmd = [exe, "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", str(channels)]
    if target_sr:
        cmd += ["-ar", str(target_sr)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flash on Windows
    proc = subprocess.run(cmd, capture_output=True, creationflags=creationflags)
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode(errors="replace").strip()[-400:]
        raise DecodeError(f"ffmpeg: {msg or 'no audio decoded'}")

    y = np.frombuffer(proc.stdout, dtype="<f4")
    y = y[: len(y) // channels * channels]
    if channels > 1:
        y = y.reshape(-1, channels)
    sr = target_sr if target_sr else _ffmpeg_native_rate(exe, path)
    return _finish(y, sr, None, mono)


def _ffmpeg_native_rate(exe, path):
    proc = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True)
    for line in proc.stderr.decode(errors="replace").splitlines():
        if "Audio:" in line:
            for token in line.split(","):
                token = token.strip()
                if token.endswith("Hz") and token.split()[0].isdigit():
                    return int(token.split()[0])
    raise DecodeError("ffmpeg did not report a sample rate")


# -- Android: MediaExtractor + MediaCodec ------------------------------------

def _decode_android(path, target_sr, mono):
    try:
        from jnius import autoclass
    except ImportError as e:
        raise DecodeError("pyjnius is unavailable (Android decoding runs only in the APK)") from e

    MediaExtractor = autoclass("android.media.MediaExtractor")
    MediaCodec = autoclass("android.media.MediaCodec")
    MediaFormat = autoclass("android.media.MediaFormat")
    BufferInfo = autoclass("android.media.MediaCodec$BufferInfo")

    extractor = MediaExtractor()
    try:
        extractor.setDataSource(path)
    except Exception as e:
        extractor.release()
        raise DecodeError(f"Android can't open this file: {e}") from e

    track, fmt = -1, None
    for i in range(extractor.getTrackCount()):
        f = extractor.getTrackFormat(i)
        mime = f.getString(MediaFormat.KEY_MIME)
        if mime and mime.startswith("audio/"):
            track, fmt = i, f
            break
    if track < 0:
        extractor.release()
        raise DecodeError("No audio track found in the file")

    extractor.selectTrack(track)
    mime = fmt.getString(MediaFormat.KEY_MIME)
    sr = fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
    channels = fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)

    try:
        codec = MediaCodec.createDecoderByType(mime)
    except Exception as e:
        extractor.release()
        raise DecodeError(f"This phone has no decoder for {mime}") from e

    codec.configure(fmt, None, None, 0)
    codec.start()
    info = BufferInfo()
    timeout_us = 10000
    chunks = []
    input_done = output_done = False
    try:
        while not output_done:
            if not input_done:
                in_index = codec.dequeueInputBuffer(timeout_us)
                if in_index >= 0:
                    in_buf = codec.getInputBuffer(in_index)
                    size = extractor.readSampleData(in_buf, 0)
                    if size < 0:
                        codec.queueInputBuffer(in_index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        input_done = True
                    else:
                        codec.queueInputBuffer(in_index, 0, size, extractor.getSampleTime(), 0)
                        extractor.advance()

            out_index = codec.dequeueOutputBuffer(info, timeout_us)
            if out_index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED:
                # The decoder's real output rate/channels can differ from the container's.
                out_fmt = codec.getOutputFormat()
                sr = out_fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                channels = out_fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            elif out_index >= 0:
                if info.size > 0:
                    out_buf = codec.getOutputBuffer(out_index)
                    out_buf.position(info.offset)
                    out_buf.limit(info.offset + info.size)
                    data = bytearray(info.size)
                    out_buf.get(data)  # pyjnius copies the Java byte[] back
                    chunks.append(bytes(data))
                codec.releaseOutputBuffer(out_index, False)
                if info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM:
                    output_done = True
    finally:
        codec.stop()
        codec.release()
        extractor.release()

    pcm = b"".join(chunks)
    y = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        y = y[: len(y) // channels * channels].reshape(-1, channels)
    return _finish(y, sr, target_sr, mono)
