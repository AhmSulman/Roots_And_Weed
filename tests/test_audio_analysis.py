import numpy as np
import pytest

from okf.audio_analysis import (
    MAJOR_PROFILE,
    MINOR_PROFILE,
    PITCH_CLASSES,
    AudioAnalyzer,
    _chroma_from_magnitude,
    _estimate_tempo,
    _onset_envelope,
    _resample,
    _stft_magnitude,
    detect_key,
    load_wav,
    to_flat_notation,
)


# -- load_wav -----------------------------------------------------------------

def test_load_wav_mono_pcm16_roundtrips_amplitude(wav_factory):
    path = wav_factory(freq=440.0, sr=22050, duration=1.0)
    y, sr = load_wav(path, target_sr=22050)
    assert sr == 22050
    assert len(y) == pytest.approx(22050, abs=2)
    assert np.max(np.abs(y)) <= 1.0
    assert np.max(np.abs(y)) > 0.3  # our test tone has amplitude 0.5


def test_load_wav_stereo_downmixes_to_mono(wav_factory):
    path = wav_factory(stereo=True, sr=22050, duration=1.0)
    y, sr = load_wav(path, target_sr=22050, mono=True)
    assert y.ndim == 1


def test_load_wav_resamples_when_target_differs(wav_factory):
    path = wav_factory(sr=44100, duration=1.0)
    y, sr = load_wav(path, target_sr=22050)
    assert sr == 22050
    assert len(y) == pytest.approx(22050, abs=2)


def _write_raw_wav(path, samples, sr, tag, bits, extensible=False, extra_chunk=False):
    """Write a WAV by hand so we can produce formats the stdlib `wave` can't."""
    import struct
    n_channels = samples.shape[1] if samples.ndim == 2 else 1
    flat = samples.reshape(-1)
    if tag == 3:
        data = flat.astype("<f4" if bits == 32 else "<f8").tobytes()
    elif bits == 24:
        v = np.round(np.clip(flat, -1, 1) * 8388607).astype(np.int32)
        b = v.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
        data = b.tobytes()
    else:
        data = (np.clip(flat, -1, 1) * 32767).astype("<i2").tobytes()
    block_align = n_channels * bits // 8
    if extensible:
        guid_tail = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt = struct.pack("<HHIIHH", 0xFFFE, n_channels, sr, sr * block_align, block_align, bits)
        fmt += struct.pack("<HHI", 22, bits, 0) + struct.pack("<H", tag) + guid_tail
    else:
        fmt = struct.pack("<HHIIHH", tag, n_channels, sr, sr * block_align, block_align, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if extra_chunk:
        meta = b"odd"  # odd size exercises the RIFF pad byte
        body += b"LIST" + struct.pack("<I", len(meta)) + meta + b"\x00"
    body += b"data" + struct.pack("<I", len(data)) + data
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    return str(path)


def _tone(sr, duration=0.5, amp=0.5, freq=440.0):
    t = np.arange(int(sr * duration)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float64)


@pytest.mark.parametrize("bits", [32, 64])
def test_load_wav_ieee_float(tmp_path, bits):
    sig = _tone(48000)
    path = _write_raw_wav(tmp_path / "f.wav", sig, 48000, tag=3, bits=bits)
    y, sr = load_wav(path, target_sr=None)
    assert sr == 48000
    assert len(y) == len(sig)
    assert np.allclose(y, sig, atol=1e-6)


def test_load_wav_float_stereo_extensible_with_extra_chunk(tmp_path):
    sig = _tone(48000)
    stereo = np.stack([sig, -sig * 0.5], axis=1)
    path = _write_raw_wav(
        tmp_path / "fx.wav", stereo, 48000, tag=3, bits=32, extensible=True, extra_chunk=True
    )
    y, sr = load_wav(path, target_sr=None, mono=False)
    assert y.shape == stereo.shape
    assert np.allclose(y, stereo, atol=1e-6)
    y_mono, sr = load_wav(path, target_sr=22050, mono=True)
    assert sr == 22050 and y_mono.ndim == 1


def test_load_wav_float_out_of_range_is_clipped(tmp_path):
    sig = np.array([0.0, 1.5, -2.0, np.nan, 0.25])
    path = _write_raw_wav(tmp_path / "hot.wav", sig, 22050, tag=3, bits=32)
    y, _ = load_wav(path, target_sr=None)
    assert np.allclose(y, [0.0, 1.0, -1.0, 0.0, 0.25])


def test_load_wav_pcm24(tmp_path):
    sig = _tone(44100, amp=0.9)
    path = _write_raw_wav(tmp_path / "p24.wav", sig, 44100, tag=1, bits=24)
    y, sr = load_wav(path, target_sr=None)
    assert np.allclose(y, sig, atol=1e-6)
    assert y.min() < -0.85  # negative samples decode with correct sign


def test_load_wav_rejects_non_wav(tmp_path):
    path = tmp_path / "x.wav"
    path.write_bytes(b"ID3 not a wav file at all")
    with pytest.raises(ValueError):
        load_wav(str(path))


def test_analyze_file_accepts_float_wav(tmp_path):
    sig = _tone(48000, duration=3.0)
    path = _write_raw_wav(tmp_path / "a.wav", sig, 48000, tag=3, bits=32)
    result = AudioAnalyzer.analyze_file(path)
    assert result["sample_rate"] == 22050
    assert result["duration"] == pytest.approx(3.0, abs=0.01)


# -- _resample ------------------------------------------------------------

def test_resample_identity_returns_same_length():
    y = np.random.randn(1000).astype(np.float32)
    out = _resample(y, 22050, 22050)
    assert len(out) == len(y)


def test_resample_empty_array_returns_empty():
    out = _resample(np.array([], dtype=np.float32), 22050, 44100)
    assert len(out) == 0


def test_resample_halves_length_when_downsampling():
    y = np.random.randn(1000).astype(np.float32)
    out = _resample(y, 44100, 22050)
    assert len(out) == pytest.approx(500, abs=2)


# -- STFT / onset -----------------------------------------------------------

def test_stft_magnitude_shape_matches_fft_bins():
    y = np.random.randn(22050).astype(np.float32)
    S = _stft_magnitude(y, n_fft=2048, hop_length=512)
    assert S.shape[0] == 1025  # 2048 // 2 + 1
    assert S.shape[1] > 0
    assert np.all(S >= 0)


def test_onset_envelope_is_normalized_0_to_1():
    y = np.random.randn(22050).astype(np.float32)
    S = _stft_magnitude(y)
    env = _onset_envelope(S, sr=22050, hop_length=512)
    assert env.min() >= 0.0
    assert env.max() <= 1.0 + 1e-6


# -- tempo --------------------------------------------------------------

def test_estimate_tempo_detects_click_track_bpm(wav_factory):
    path = wav_factory(freq=110.0, sr=22050, duration=6.0, click_bpm=120.0)
    y, sr = load_wav(path, target_sr=22050)
    S = _stft_magnitude(y)
    env = _onset_envelope(S, sr, 512)
    bpm, confidence = _estimate_tempo(env, sr, 512)
    # Octave-tolerant: 120 BPM may be detected as 60/120/240 depending on
    # which harmonic the autocorrelation favors, but it must be one of them.
    assert any(abs(bpm - target) < 5 for target in (60.0, 120.0, 240.0))
    assert confidence > 0


def test_estimate_tempo_returns_default_when_no_range_available():
    env = np.zeros(3)
    bpm, confidence = _estimate_tempo(env, sr=22050, hop_length=512)
    assert bpm == 120.0
    assert confidence == 0.0


# -- chroma / key ---------------------------------------------------------

def test_chroma_peaks_at_correct_pitch_class_for_a440(wav_factory):
    path = wav_factory(freq=440.0, sr=22050, duration=2.0)
    y, sr = load_wav(path, target_sr=22050)
    S = _stft_magnitude(y, n_fft=2048, hop_length=512)
    chroma = _chroma_from_magnitude(S, sr, n_fft=2048)
    chroma_avg = chroma.mean(axis=1)
    a_index = PITCH_CLASSES.index("A")
    assert int(np.argmax(chroma_avg)) == a_index


@pytest.mark.parametrize("i,pitch", list(enumerate(PITCH_CLASSES)))
def test_detect_key_recovers_exact_major_profile(i, pitch):
    profile = np.roll(MAJOR_PROFILE, i)
    key_name, is_minor, score, confidence, alt = detect_key(profile)
    assert key_name == f"{pitch} Major"
    assert is_minor is False
    assert confidence > 0


def test_detect_key_recovers_exact_minor_profile():
    profile = np.roll(MINOR_PROFILE, 3)  # D# / Eb Minor
    key_name, is_minor, score, confidence, alt = detect_key(profile)
    assert is_minor is True
    assert key_name == "D# Minor"


def test_detect_key_best_score_beats_alternate():
    profile = np.roll(MAJOR_PROFILE, 0)
    key_name, is_minor, score, confidence, alt = detect_key(profile)
    assert score >= 0
    assert confidence >= 0  # best is never worse than the runner-up


# -- flat notation --------------------------------------------------------

@pytest.mark.parametrize(
    "sharp,flat",
    [("C#", "Db"), ("D#", "Eb"), ("F#", "Gb"), ("G#", "Ab"), ("A#", "Bb")],
)
def test_to_flat_notation_converts_sharps(sharp, flat):
    assert to_flat_notation(f"{sharp} Major") == f"{flat} Major"


def test_to_flat_notation_leaves_naturals_unchanged():
    assert to_flat_notation("C Major") == "C Major"
    assert to_flat_notation("E Minor") == "E Minor"


# -- full pipeline --------------------------------------------------------

def test_analyze_file_returns_expected_keys(wav_factory):
    path = wav_factory(freq=220.0, sr=22050, duration=2.0, click_bpm=100.0)
    result = AudioAnalyzer.analyze_file(path)
    for key in (
        "bpm", "bpm_confidence", "key", "is_minor", "key_confidence",
        "alternate_key", "duration", "sample_rate", "waveform_data",
    ):
        assert key in result


def test_analyze_file_waveform_data_capped_at_1000_samples(wav_factory):
    path = wav_factory(duration=5.0)
    result = AudioAnalyzer.analyze_file(path)
    assert len(result["waveform_data"]) <= 1000


def test_analyze_file_handles_silence_without_crashing(wav_factory):
    path = wav_factory(silence=True, duration=1.0)
    result = AudioAnalyzer.analyze_file(path)
    assert result["bpm"] > 0
    assert all(abs(v) <= 1.0 for v in result["waveform_data"])


def test_analyze_file_raises_wrapped_exception_for_bad_path():
    with pytest.raises(Exception, match="Analysis failed"):
        AudioAnalyzer.analyze_file("this/path/does/not/exist.wav")
