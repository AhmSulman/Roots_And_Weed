"""Every common audio format decodes and analyzes the same (okf.decode)."""

import subprocess
import wave

import numpy as np
import pytest

from okf import decode as dec
from okf.audio_analysis import AudioAnalyzer
from okf.mp3_convert import ConversionError, convert_to_wav

SR = 44100


def _cadence(sr=SR, stereo=True):
    """Am - Dm - E - Am, twice, harmonic-rich tones."""
    chords = [(57, 60, 64, 45), (62, 65, 69, 50), (64, 68, 71, 52), (57, 60, 64, 45)] * 2
    t = np.arange(sr) / sr
    parts = []
    for c in chords:
        y = np.zeros_like(t)
        for m in c:
            f = 440.0 * 2 ** ((m - 69) / 12.0)
            y += sum(0.6 ** (h - 1) * np.sin(2 * np.pi * f * h * t) for h in range(1, 6))
        parts.append(y * np.exp(-1.5 * t))
    y = np.concatenate(parts)
    y = (y / np.abs(y).max() * 0.7).astype(np.float32)
    return np.stack([y, y * 0.8], axis=1) if stereo else y


@pytest.fixture(scope="module")
def source_wav(tmp_path_factory):
    path = tmp_path_factory.mktemp("src") / "cadence.wav"
    y = _cadence()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((y * 32767).astype("<i2").tobytes())
    return str(path)


FFMPEG = dec.find_ffmpeg()

# extension -> extra ffmpeg encoder args
FORMATS = {
    ".mp3": ["-c:a", "libmp3lame", "-b:a", "128k"],
    ".flac": ["-c:a", "flac"],
    ".ogg": ["-c:a", "libvorbis", "-q:a", "4"],
    ".opus": ["-c:a", "libopus", "-b:a", "96k"],
    ".m4a": ["-c:a", "aac", "-b:a", "128k"],
    ".aiff": ["-c:a", "pcm_s16be"],
    ".wma": ["-c:a", "wmav2", "-b:a", "128k"],
}


def _encode(source, out, args):
    if not FFMPEG:
        pytest.skip("no ffmpeg available to create test files")
    proc = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", source, *args, str(out)], capture_output=True)
    if proc.returncode != 0:
        pytest.skip(f"this ffmpeg can't encode {out.suffix}: {proc.stderr[-200:]!r}")
    return str(out)


@pytest.mark.parametrize("ext", list(FORMATS))
def test_format_decodes_and_detects_key(tmp_path, source_wav, ext):
    path = _encode(source_wav, tmp_path / f"cadence{ext}", FORMATS[ext])

    y, sr = dec.decode(path, target_sr=22050, mono=True)
    assert sr == 22050 and y.ndim == 1 and y.dtype == np.float32
    assert len(y) / sr == pytest.approx(8.0, abs=0.15)  # codecs pad a little
    assert 0.3 < np.abs(y).max() <= 1.0

    result = AudioAnalyzer.analyze_file(path)
    assert result["key"] == "A Minor"


@pytest.mark.parametrize("ext", [".flac", ".m4a"])
def test_decode_keeps_stereo_and_native_rate_when_asked(tmp_path, source_wav, ext):
    path = _encode(source_wav, tmp_path / f"s{ext}", FORMATS[ext])
    y, sr = dec.decode(path, target_sr=None, mono=False)
    assert sr == SR
    assert y.ndim == 2 and y.shape[1] == 2
    # right channel was written at 0.8x the left
    ratio = np.abs(y[:, 1]).max() / np.abs(y[:, 0]).max()
    assert ratio == pytest.approx(0.8, abs=0.05)


def test_ffmpeg_fallback_when_soundfile_missing(tmp_path, source_wav, monkeypatch):
    path = _encode(source_wav, tmp_path / "c.mp3", FORMATS[".mp3"])

    def no_soundfile(*a, **k):
        raise dec.DecodeError("soundfile is not installed")

    monkeypatch.setattr(dec, "_decode_soundfile", no_soundfile)
    y, sr = dec.decode(path, target_sr=22050)
    assert len(y) / sr == pytest.approx(8.0, abs=0.15)


def test_float_wav_goes_through_builtin_parser(tmp_path, monkeypatch):
    import struct

    y = _cadence(stereo=False)[: SR]
    data = y.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, SR, SR * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path = tmp_path / "f.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)

    # Must not need soundfile or ffmpeg at all (that's what Android relies on).
    monkeypatch.setattr(dec, "_decode_soundfile", lambda *a: pytest.fail("soundfile used"))
    monkeypatch.setattr(dec, "_decode_ffmpeg", lambda *a: pytest.fail("ffmpeg used"))
    out, sr = dec.decode(str(path), target_sr=None)
    assert np.allclose(out, y, atol=1e-6)


def test_garbage_file_gives_clear_error(tmp_path):
    path = tmp_path / "notes.mp3"
    path.write_bytes(b"this is not audio" * 100)
    with pytest.raises(dec.DecodeError, match="Could not decode notes.mp3"):
        dec.decode(str(path))
    with pytest.raises(Exception, match="Analysis failed"):
        AudioAnalyzer.analyze_file(str(path))


def test_missing_file():
    with pytest.raises(dec.DecodeError, match="File not found"):
        dec.decode("does/not/exist.flac")


def test_convert_to_wav_preserves_rate_and_channels(tmp_path, source_wav):
    src = _encode(source_wav, tmp_path / "c.flac", FORMATS[".flac"])
    out = convert_to_wav(src, str(tmp_path / "out" / "c.wav"))
    with wave.open(out, "rb") as wf:
        assert wf.getframerate() == SR
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2


def test_convert_to_wav_wraps_decode_errors(tmp_path):
    bad = tmp_path / "x.m4a"
    bad.write_bytes(b"\x00" * 64)
    with pytest.raises(ConversionError):
        convert_to_wav(str(bad), str(tmp_path / "x.wav"))
