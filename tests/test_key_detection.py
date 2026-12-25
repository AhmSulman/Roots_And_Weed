"""
End-to-end key detection on synthesized music.

Each case renders real note combinations -- chord progressions with a bass
note, and scale melodies -- as harmonic-rich tones (5 partials, like a
plucked/struck instrument), writes them to a WAV and runs the full
AudioAnalyzer.analyze_file() pipeline the app uses. Every one of the 24 keys
is covered.

The Aeolian loop i-VI-III-VII (e.g. Am-F-C-G) uses exactly the same chords
as its relative major's vi-IV-I-V, so no pitch-histogram method can tell the
two apart -- its pitch content *is* the relative major. For it the test
accepts either key and checks the result reports the other as relative_key.
"""

import wave

import numpy as np
import pytest

from okf.audio_analysis import PITCH_CLASSES, AudioAnalyzer, to_flat_notation

SR = 22050
MAJ = (0, 4, 7)
MIN = (0, 3, 7)

MAJOR_PROGRESSIONS = {
    "I-IV-V-I": [(0, MAJ), (5, MAJ), (7, MAJ), (0, MAJ)],
    "I-vi-IV-V": [(0, MAJ), (9, MIN), (5, MAJ), (7, MAJ)],
    "ii-V-I": [(2, MIN), (7, MAJ), (0, MAJ), (0, MAJ)],
}
MINOR_PROGRESSIONS = {
    "i-iv-V-i": [(0, MIN), (5, MIN), (7, MAJ), (0, MIN)],  # harmonic minor V
    "i-iv-v-i": [(0, MIN), (5, MIN), (7, MIN), (0, MIN)],  # natural minor
    "i-VI-III-VII": [(0, MIN), (8, MAJ), (3, MAJ), (10, MAJ)],  # ambiguous
}
AMBIGUOUS = {"i-VI-III-VII"}

MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11, 12]
HARMONIC_MINOR_SCALE = [0, 2, 3, 5, 7, 8, 11, 12]


def _note(midi, dur, amp=0.2):
    t = np.arange(int(dur * SR)) / SR
    f = 440.0 * 2 ** ((midi - 69) / 12.0)
    y = sum(0.6 ** (h - 1) * np.sin(2 * np.pi * f * h * t) for h in range(1, 6) if f * h < SR / 2)
    env = np.minimum(1.0, t / 0.01) * np.exp(-1.5 * t)
    return amp * y * env


def _progression(tonic, chords):
    parts = []
    for offset, quality in chords * 2:
        root = 48 + tonic + offset
        notes = [root + i for i in quality] + [root - 12]  # triad + bass
        parts.append(sum(_note(m, 1.0) for m in notes))
    return np.concatenate(parts)


def _scale(tonic, steps):
    seq = steps + steps[::-1]
    return np.concatenate([_note(60 + tonic + s, 0.35) + _note(48 + tonic, 0.35, 0.15) for s in seq])


def _write(path, y):
    y = y / np.max(np.abs(y)) * 0.8
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((y * 32767).astype("<i2").tobytes())
    return str(path)


def _relative(tonic, minor):
    if minor:
        return f"{PITCH_CLASSES[(tonic + 3) % 12]} Major"
    return f"{PITCH_CLASSES[(tonic + 9) % 12]} Minor"


def _cases():
    for tonic in range(12):
        for minor in (False, True):
            progs = MINOR_PROGRESSIONS if minor else MAJOR_PROGRESSIONS
            for name in list(progs) + ["scale"]:
                yield pytest.param(tonic, minor, name, id=f"{PITCH_CLASSES[tonic]}{'m' if minor else ''}-{name}")


def _render(tonic, minor, name):
    if name == "scale":
        return _scale(tonic, HARMONIC_MINOR_SCALE if minor else MAJOR_SCALE)
    progs = MINOR_PROGRESSIONS if minor else MAJOR_PROGRESSIONS
    return _progression(tonic, progs[name])


@pytest.mark.parametrize("tonic,minor,name", list(_cases()))
def test_key_detected_from_note_combinations(tmp_path, tonic, minor, name):
    path = _write(tmp_path / "k.wav", _render(tonic, minor, name))
    result = AudioAnalyzer.analyze_file(path)

    expected = to_flat_notation(f"{PITCH_CLASSES[tonic]} {'Minor' if minor else 'Major'}")
    relative = to_flat_notation(_relative(tonic, minor))

    if name in AMBIGUOUS:
        assert result["key"] in (expected, relative)
        assert {result["key"], result["relative_key"]} == {expected, relative}
    else:
        assert result["key"] == expected, (
            f"{name}: got {result['key']} (alt {result['alternate_key']}, "
            f"conf {result['key_confidence']})"
        )
        assert result["is_minor"] is minor


def test_key_confidence_is_high_for_clear_cadence(tmp_path):
    path = _write(tmp_path / "c.wav", _progression(0, MAJOR_PROGRESSIONS["I-IV-V-I"]))
    result = AudioAnalyzer.analyze_file(path)
    assert result["key"] == "C Major"
    assert result["key_confidence_label"] == "High"


def test_bass_notes_resolve_to_correct_pitch_class(tmp_path):
    # C#2 (69.3 Hz) used to fall into the 2048-point FFT bin labelled C.
    path = _write(tmp_path / "b.wav", np.concatenate([_note(37, 1.0) for _ in range(4)]))
    from okf.audio_analysis import KEY_HOP, KEY_N_FFT, _key_chroma, _stft_magnitude, load_wav

    y, sr = load_wav(path)
    chroma = _key_chroma(_stft_magnitude(y, KEY_N_FFT, KEY_HOP), sr, KEY_N_FFT).mean(axis=1)
    assert PITCH_CLASSES[int(np.argmax(chroma))] == "C#"
