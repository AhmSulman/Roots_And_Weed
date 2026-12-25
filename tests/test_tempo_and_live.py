"""Tempo estimator (octave choice, drifting tempo) and live mic key detection."""

import wave

import numpy as np
import pytest

from okf.audio_analysis import (
    AudioAnalyzer,
    _onset_envelopes,
    _stft_magnitude,
    estimate_tempo_details,
    tempo_confidence_label,
)
from okf.live_input import LiveKeyDetector, LiveKeySession, MicrophoneUnavailable

SR = 22050


def _clicks(times, dur, freq=3000.0, decay=0.01, amp=0.9):
    y = np.zeros(int(dur * SR))
    n = int(0.05 * SR)
    tt = np.arange(n) / SR
    burst = amp * np.exp(-tt / decay) * np.sin(2 * np.pi * freq * tt)
    for t in times:
        i = int(t * SR)
        m = min(n, len(y) - i)
        if m > 0:
            y[i:i + m] += burst[:m]
    return y


def _steady(bpm, dur=20.0, **kw):
    return _clicks(np.arange(0, dur, 60.0 / bpm), dur, **kw)


def _tempo(y):
    S = _stft_magnitude(y.astype(np.float32), 2048, 512)
    full, low = _onset_envelopes(S, SR, 2048, 512)
    return estimate_tempo_details(full, SR, 512, onset_low=low)


# -- tempo -------------------------------------------------------------------

@pytest.mark.parametrize("bpm", [70, 90, 100, 120, 128, 140, 150, 170])
def test_steady_click_track_exact_octave(bpm):
    rng = np.random.default_rng(0)
    d = _tempo(_steady(bpm) + 0.01 * rng.standard_normal(int(20 * SR)))
    assert d["bpm"] == pytest.approx(bpm, rel=0.02)
    assert d["stable"] is True
    assert tempo_confidence_label(d["confidence"], d["stable"]) == "High"


def test_eighth_note_hats_over_quarter_bass_reports_the_beat():
    # The case that used to fail: subdivisions at 2x the felt tempo.
    y = _steady(92, freq=60.0, decay=0.08) + 0.4 * _steady(184, freq=6000.0, decay=0.005)
    assert _tempo(y)["bpm"] == pytest.approx(92, rel=0.02)


def test_accelerating_performance_gives_rising_curve_and_is_not_stable():
    times, t = [], 0.0
    while t < 30.0:  # 80 -> 110 BPM over 30 s
        times.append(t)
        t += 60.0 / (80.0 + 30.0 * t / 30.0)
    d = _tempo(_clicks(times, 30.0))
    curve = np.array(d["curve"])
    assert d["stable"] is False
    assert curve[-1] > curve[0] + 10
    assert np.all(np.diff(curve) >= -1.0)  # monotone up to smoothing noise
    assert 85 <= d["bpm"] <= 105
    assert d["bpm_low"] < d["bpm"] < d["bpm_high"]
    assert tempo_confidence_label(d["confidence"], d["stable"]) != "High"


def test_analyze_file_exposes_tempo_range_and_labels(tmp_path):
    path = tmp_path / "c.wav"
    y = _steady(120, dur=12.0)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    r = AudioAnalyzer.analyze_file(str(path))
    assert r["bpm"] == pytest.approx(120, rel=0.02)
    assert r["tempo_stable"] is True
    assert r["bpm_confidence_label"] in ("High", "Medium", "Low")
    assert r["key_confidence_label"] in ("High", "Medium", "Low")
    assert len(r["tempo_curve"]) >= 1


# -- live key detection --------------------------------------------------------

def _tone_chord(midis, dur, amp=0.2):
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for m in midis:
        f = 440.0 * 2 ** ((m - 69) / 12.0)
        y += sum(0.6 ** (h - 1) * np.sin(2 * np.pi * f * h * t) for h in range(1, 6))
    return amp * y * np.exp(-1.5 * t)


def _a_minor_cadence():
    # Am - Dm - E - Am, twice
    chords = [(57, 60, 64, 45), (62, 65, 69, 50), (64, 68, 71, 52), (57, 60, 64, 45)] * 2
    y = np.concatenate([_tone_chord(c, 1.0) for c in chords])
    return (y / np.abs(y).max() * 0.8).astype(np.float32)


def test_live_detector_matches_file_analysis_when_fed_in_chunks():
    det = LiveKeyDetector()
    y = _a_minor_cadence()
    for i in range(0, len(y), 4410):  # 200 ms chunks
        det.feed(y[i:i + 4410])
    est = det.estimate()
    assert est["key"] == "A Minor"
    assert est["relative_key"] == "C Major"
    assert est["confidence_label"] in ("High", "Medium", "Low")


def test_live_detector_ignores_silence():
    det = LiveKeyDetector()
    det.feed(np.zeros(SR * 5, dtype=np.float32))
    assert det.estimate() is None
    assert det.elapsed == pytest.approx(5.0)

    # Silence before and after music must not change the answer.
    y = _a_minor_cadence()
    det.feed(y)
    det.feed(np.zeros(SR * 5, dtype=np.float32))
    assert det.estimate()["key"] == "A Minor"


class _FakeMic:
    """Serves an array in 100 ms chunks at a non-analysis rate, like real hardware."""

    sample_rate = 44100

    def __init__(self, y_22k):
        x = np.linspace(0, len(y_22k) / SR, int(len(y_22k) * 2), endpoint=False)
        self._y = np.interp(x, np.arange(len(y_22k)) / SR, y_22k).astype(np.float32)
        self._pos = 0
        self.closed = False

    def read(self):
        chunk = self._y[self._pos:self._pos + 4410]
        self._pos += 4410
        if chunk.size == 0:  # loop forever like a live input
            self._pos = 0
            return self.read()
        return chunk

    def close(self):
        self.closed = True


def test_session_stops_at_max_seconds_and_saves_wav(tmp_path):
    mic = _FakeMic(_a_minor_cadence())
    updates, done = [], []
    out = tmp_path / "rec.wav"
    session = LiveKeySession(
        on_update=updates.append,
        on_done=lambda state, err: done.append((state, err)),
        max_seconds=12.0,
        save_path=str(out),
        mic_factory=lambda: mic,
    )
    session.UPDATE_INTERVAL = 0.0
    session.start()
    session._thread.join(timeout=30)

    state, err = done[0]
    assert err is None
    assert state["elapsed"] == pytest.approx(12.0, abs=0.05)
    assert state["progress"] == pytest.approx(1.0)
    assert state["key"] == "A Minor"
    assert mic.closed
    assert updates
    with wave.open(str(out), "rb") as wf:
        assert wf.getframerate() == SR
        assert wf.getnframes() / SR == pytest.approx(12.0, abs=0.05)


def test_session_reports_missing_microphone():
    def _no_mic():
        raise MicrophoneUnavailable("no device")

    done = []
    session = LiveKeySession(lambda s: None, lambda s, e: done.append((s, e)), mic_factory=_no_mic)
    session.start()
    session._thread.join(timeout=5)
    assert done == [(None, "no device")]
