"""
Pure NumPy BPM + musical-key detector.

Ported from the original librosa-based implementation in
Octave_live_wire/backing_track_creator/audio_analyser.py, then rebuilt on
raw NumPy (STFT, onset envelope, autocorrelation tempo, chroma) instead of
librosa. That drops librosa/numba/scipy/audioread/soundfile as hard
dependencies -- none of them have reliable python-for-android recipes, so
this file is what makes the Android build possible at all. It also fixes
two real accuracy issues in the original:

1. Tempo octave errors: naive autocorrelation/beat trackers commonly lock
   onto 2x or 0.5x the true BPM (e.g. reporting 184 instead of 92). This
   version scores every octave of the dominant period on full-band and
   low-band (bass/kick) onsets with a mild 120 BPM prior, and works on 8 s
   windows so a drifting, un-metronomed performance still yields a tempo
   curve (see estimate_tempo_details).
2. Key detection used a raw dot product against the Krumhansl-Schmuckler
   profiles, which is biased by the chroma vector's absolute energy.
   Textbook Krumhansl-Schmuckler compares *correlation* (mean-centered),
   which is what's implemented here -- plus a confidence score (gap
   between the best and second-best key) so a caller can tell a confident
   "F# Minor" from a coin-flip between two relative keys.

WAV is parsed natively (directly with `struct`), so the Android build has
zero third-party decoding dependencies. Every other format (MP3, FLAC,
M4A, OGG, ...) is decoded by okf.decode, which AudioAnalyzer.analyze_file
uses for all input.
"""

import struct

import numpy as np

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Key profiles: Albrecht & Shanahan (2013), pitch-class distributions measured
# from a corpus of real pieces. On a synthetic test set of chord progressions
# in all 24 keys they beat the classic Krumhansl-Kessler (1982) probe-tone
# profiles (kept below for reference) by a wide margin; Krumhansl-Kessler
# tends to drift to the dominant key.
MAJOR_PROFILE = np.array(
    [0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081]
)
MINOR_PROFILE = np.array(
    [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052]
)
KRUMHANSL_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
KRUMHANSL_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

# Key detection uses its own, longer STFT. With 2048 points at 22.05 kHz the
# bins are 10.8 Hz apart while bass notes are ~4 Hz apart, so e.g. C#2
# (69.3 Hz) landed in the bin labelled C -- the main cause of wrong keys.
# 8192 points gives 2.7 Hz bins; key needs no time resolution, so the hop
# grows with it and the cost stays about the same.
KEY_N_FFT = 8192
KEY_HOP = 2048
KEY_FMIN = 55.0    # A1
KEY_FMAX = 2000.0  # above this, partials outnumber fundamentals

# Calibrated on tests/test_key_detection.py (see key_confidence_label).
KEY_CONFIDENCE_HIGH = 0.15
KEY_CONFIDENCE_MEDIUM = 0.05

FLAT_EQUIVALENTS = {
    "C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb",
}


_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE


def _read_wav_chunks(path):
    """Parse a RIFF/WAVE file. Returns (format_tag, channels, sr, bits, raw_bytes).

    Handles what the stdlib `wave` module rejects: IEEE float (format 3,
    the default export of most DAWs), 24-bit PCM, and WAVE_FORMAT_EXTENSIBLE
    headers (resolved to the sub-format's real tag).
    """
    with open(path, "rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError("Not a RIFF/WAVE file")

        fmt = None
        raw = None
        while True:
            chunk_header = f.read(8)
            if len(chunk_header) < 8:
                break
            chunk_id = chunk_header[:4]
            size = struct.unpack("<I", chunk_header[4:])[0]
            if chunk_id == b"fmt ":
                body = f.read(size)
                if len(body) < 16:
                    raise ValueError("Truncated WAV fmt chunk")
                tag, channels, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
                if tag == _WAVE_FORMAT_EXTENSIBLE:
                    if len(body) < 26:
                        raise ValueError("Truncated WAVE_FORMAT_EXTENSIBLE header")
                    tag = struct.unpack("<H", body[24:26])[0]
                fmt = (tag, channels, sr, bits)
            elif chunk_id == b"data":
                raw = f.read(size)  # tolerate a truncated final chunk
            else:
                f.seek(size, 1)
            if size & 1:
                f.seek(1, 1)  # chunks are word-aligned
            if fmt is not None and raw is not None:
                break

    if fmt is None:
        raise ValueError("WAV file has no fmt chunk")
    if raw is None:
        raise ValueError("WAV file has no data chunk")
    return fmt + (raw,)


def _decode_samples(raw, tag, bits):
    """Convert raw little-endian sample bytes to float32 in [-1, 1]."""
    if tag == _WAVE_FORMAT_IEEE_FLOAT:
        if bits == 32:
            y = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4")
        elif bits == 64:
            y = np.frombuffer(raw[: len(raw) // 8 * 8], dtype="<f8")
        else:
            raise ValueError(f"Unsupported float WAV bit depth: {bits}")
        y = np.nan_to_num(y.astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(y, -1.0, 1.0)

    if tag != _WAVE_FORMAT_PCM:
        raise ValueError(f"Unsupported WAV format tag: {tag} (only PCM and float are supported)")

    if bits == 8:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if bits == 16:
        return np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    if bits == 24:
        b = np.frombuffer(raw[: len(raw) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        return v.astype(np.float32) / 8388608.0
    if bits == 32:
        return np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"Unsupported PCM WAV bit depth: {bits}")


def load_wav(path, target_sr=22050, mono=True):
    """Decode a WAV file to a float32 NumPy array in [-1, 1], resampled to target_sr.

    Supports 8/16/24/32-bit integer PCM and 32/64-bit IEEE float, including
    WAVE_FORMAT_EXTENSIBLE headers.
    """
    tag, n_channels, sr, bits, raw = _read_wav_chunks(path)
    if n_channels < 1 or sr < 1:
        raise ValueError("Invalid WAV header (channels or sample rate is zero)")

    y = _decode_samples(raw, tag, bits)
    y = y[: len(y) // n_channels * n_channels]

    if n_channels > 1:
        y = y.reshape(-1, n_channels)
        if mono:
            y = y.mean(axis=1)

    if target_sr and sr != target_sr:
        y = _resample(y, sr, target_sr)
        sr = target_sr

    return y.astype(np.float32), sr


def _resample(y, sr_from, sr_to):
    if sr_from == sr_to or len(y) == 0:
        return y
    duration = len(y) / sr_from
    n_target = max(1, int(round(duration * sr_to)))
    x_old = np.linspace(0.0, duration, num=len(y), endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_target, endpoint=False)
    if y.ndim == 1:
        return np.interp(x_new, x_old, y).astype(np.float32)
    return np.stack(
        [np.interp(x_new, x_old, y[:, c]) for c in range(y.shape[1])], axis=1
    ).astype(np.float32)


def _stft_magnitude(y, n_fft=2048, hop_length=512):
    """Magnitude spectrogram, shape (n_fft // 2 + 1, n_frames)."""
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))

    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(y) - n_fft) // hop_length

    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_fft, n_frames),
        strides=(y.strides[0], y.strides[0] * hop_length),
    ).copy()
    frames *= window[:, None]

    spec = np.fft.rfft(frames, axis=0)
    return np.abs(spec)


def _onset_envelopes(S_mag, sr, n_fft, hop_length, n_bands=36, low_cut_hz=250.0):
    """Band-wise spectral-flux onset strength, as (full_band, low_band) envelopes.

    The spectrum is pooled into log-spaced bands and log-compressed relative to
    the loudest bin, so the noise floor can't generate fake onsets (the old
    version used 20*log10(S + 1e-6), where -120 dB hiss fluttered as loudly as
    real attacks). A 0.5 s moving-average subtraction keeps only the onsets
    that stand out from their surroundings. The low band (< low_cut_hz, the
    bass / kick region) is returned separately: it tends to mark the felt beat
    while the full band is dominated by faster subdivisions.

    Both envelopes are normalized to [0, 1]; low_band is None when the sample
    rate is too low to have any low-band bins.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    edges = np.geomspace(30.0, min(8000.0, sr / 2.0), n_bands + 1)

    bands, is_low = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            bands.append(S_mag[mask].sum(axis=0))
            is_low.append(hi <= low_cut_hz)
    if not bands:
        empty = np.zeros(S_mag.shape[1])
        return empty, None
    bands = np.array(bands)
    is_low = np.array(is_low)

    log_bands = np.log1p(1000.0 * bands / (bands.max() + 1e-12))
    flux = np.maximum(np.diff(log_bands, axis=1), 0.0)
    flux = np.concatenate([np.zeros((flux.shape[0], 1)), flux], axis=1)

    k = max(1, int(round(0.5 * sr / hop_length)))
    kernel = np.ones(k) / k

    def _finish(env):
        env = env - np.convolve(env, kernel, mode="same")
        env = np.maximum(env, 0.0)
        peak = env.max()
        return env / peak if peak > 0 else env

    full = _finish(flux.mean(axis=0))
    low = _finish(flux[is_low].mean(axis=0)) if is_low.any() else None
    return full, low


def _onset_envelope(S_mag, sr, hop_length, n_fft=None):
    """Full-band onset strength envelope, one value per STFT frame, in [0, 1]."""
    if n_fft is None:
        n_fft = 2 * (S_mag.shape[0] - 1)
    return _onset_envelopes(S_mag, sr, n_fft, hop_length)[0]


def _normalized_autocorr(x):
    """Mean-removed, unbiased autocorrelation scaled so lag 0 == 1 (None if flat)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    x = x - x.mean()
    if n < 4 or not np.any(x):
        return None
    spec = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    ac = ac / (n - np.arange(n))  # unbiased: don't favor short lags
    return ac / (ac[0] + 1e-12)


def _tempogram(onset_env, frame_rate, max_lag, win_s=8.0, step_s=2.0):
    """Autocorrelation of overlapping windows: (rows, window_center_times)."""
    win = int(win_s * frame_rate)
    step = max(1, int(step_s * frame_rate))
    if len(onset_env) <= win:
        starts, win = [0], len(onset_env)
    else:
        starts = range(0, len(onset_env) - win + 1, step)

    rows, times = [], []
    for s in starts:
        ac = _normalized_autocorr(onset_env[s:s + win])
        if ac is None or len(ac) <= max_lag + 1:
            continue
        rows.append(ac[:max_lag + 2])
        times.append((s + win / 2.0) / frame_rate)
    return rows, times


def _peak_lag(ac, lo, hi):
    """Highest autocorrelation peak in [lo, hi], refined by parabolic interpolation."""
    lo = max(1, lo)
    hi = min(len(ac) - 2, hi)
    seg = ac[lo:hi + 1]
    j = int(np.argmax(seg))
    i = lo + j
    if 0 < j < len(seg) - 1:
        a, b, c = ac[i - 1], ac[i], ac[i + 1]
        d = a - 2.0 * b + c
        if d < 0:
            return i + 0.5 * (a - c) / d
    return float(i)


def _local_support(ac, lag, tol=0.03):
    """Best autocorrelation value within +-tol of `lag` (robust to sharp peaks)."""
    a = max(1, int(np.floor(lag * (1 - tol))))
    b = min(len(ac) - 1, int(np.ceil(lag * (1 + tol))))
    if b < a:
        return 0.0
    return max(0.0, float(ac[a:b + 1].max()))


def estimate_tempo_details(
    onset_env,
    sr,
    hop_length,
    onset_low=None,
    bpm_range=(40.0, 240.0),
    prior_center=120.0,
    prior_octaves=1.0,
):
    """
    Tempo estimate that copes with octave errors and with drifting tempo.

    1. Tempogram: autocorrelation over 8 s windows (2 s step). A free-tempo
       performance only repeats locally, so one whole-track autocorrelation
       smears the beat away; short windows keep it.
    2. Dominant period: peak of the mean tempogram.
    3. Octave choice: every power-of-two multiple of that period in range is
       scored by full-band + low-band support times a mild log-normal prior
       around 120 BPM. Starting from the fastest, a slower octave is taken
       only if it beats the current choice by >10% -- a pure pulse supports
       its half-tempo just as well, so ties go to the faster level.
    4. Tempo curve: per window, the strongest peak within +-25% of the chosen
       tempo (3-point median smoothed). The reported BPM is its median.

    Returns a dict: bpm, confidence, curve (list of BPM), curve_times (s),
    bpm_low / bpm_high (10th / 90th percentile of the curve), stable (bool).
    """
    default = {
        "bpm": 120.0, "confidence": 0.0, "curve": [], "curve_times": [],
        "bpm_low": 120.0, "bpm_high": 120.0, "stable": False,
    }
    frame_rate = sr / hop_length
    lo = int(np.floor(frame_rate * 60.0 / bpm_range[1]))
    hi = int(np.ceil(frame_rate * 60.0 / bpm_range[0]))
    if len(onset_env) <= lo + 2:
        return default

    max_lag = 2 * hi + 2
    rows, times = _tempogram(onset_env, frame_rate, max_lag)
    if not rows:
        # Clip too short for the full lag range: fall back to what fits.
        ac = _normalized_autocorr(onset_env)
        if ac is None or len(ac) <= lo + 2:
            return default
        rows, times = [ac], [len(onset_env) / frame_rate / 2.0]
        hi = min(hi, len(ac) - 2)
    mean_ac = np.mean([r[: min(len(r) for r in rows)] for r in rows], axis=0)
    hi = min(hi, len(mean_ac) - 2)
    if hi <= lo:
        return default

    mean_low = None
    if onset_low is not None:
        low_rows, _ = _tempogram(onset_low, frame_rate, max_lag)
        if low_rows:
            mean_low = np.mean([r[: min(len(r) for r in low_rows)] for r in low_rows], axis=0)

    def prior(b):
        return float(np.exp(-0.5 * (np.log2(b / prior_center) / prior_octaves) ** 2))

    def score(b):
        lag = frame_rate * 60.0 / b
        s = _local_support(mean_ac, lag)
        if mean_low is not None:
            s += _local_support(mean_low, lag)
        return s * prior(b)

    dominant = 60.0 * frame_rate / _peak_lag(mean_ac, lo, hi)
    c = dominant
    while c * 2.0 <= bpm_range[1]:
        c *= 2.0
    candidates = []
    while c >= bpm_range[0]:
        candidates.append(c)
        c /= 2.0
    if not candidates:
        candidates = [dominant]
    scores = {cand: score(cand) for cand in candidates}
    tempo = candidates[0]
    for cand in candidates[1:]:
        if scores[cand] > 1.1 * scores[tempo]:
            tempo = cand

    beat_lag = frame_rate * 60.0 / tempo
    band_lo = max(1, int(beat_lag / 1.25))
    band_hi = int(np.ceil(beat_lag * 1.25))
    curve, curve_times = [], []
    for row, t in zip(rows, times):
        if band_hi + 1 < len(row):
            curve.append(60.0 * frame_rate / _peak_lag(row, band_lo, band_hi))
            curve_times.append(t)
    curve = np.array(curve)
    if len(curve) >= 3:
        curve = np.array([np.median(curve[max(0, i - 1):i + 2]) for i in range(len(curve))])

    confidence = _local_support(mean_ac, beat_lag)
    if len(curve) == 0:
        return dict(default, bpm=float(tempo), confidence=confidence,
                    bpm_low=float(tempo), bpm_high=float(tempo), stable=True)

    bpm = float(np.median(curve))
    bpm_low, bpm_high = (float(v) for v in np.percentile(curve, [10, 90]))
    return {
        "bpm": bpm,
        "confidence": confidence,
        "curve": [float(v) for v in curve],
        "curve_times": [float(v) for v in curve_times],
        "bpm_low": bpm_low,
        "bpm_high": bpm_high,
        # Within +-4% of the median for 80% of the track -> treat as steady.
        "stable": (bpm_high - bpm_low) <= 0.08 * bpm,
    }


def _estimate_tempo(onset_env, sr, hop_length, bpm_range=(40, 240), onset_low=None):
    """(bpm, confidence) -- thin wrapper over estimate_tempo_details()."""
    d = estimate_tempo_details(onset_env, sr, hop_length, onset_low=onset_low, bpm_range=bpm_range)
    return d["bpm"], d["confidence"]


def _chroma_from_magnitude(S_mag, sr, n_fft):
    """Fold an STFT magnitude spectrogram into a 12-bin chromagram."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    freqs = freqs.copy()
    freqs[0] = freqs[1] * 0.5 if len(freqs) > 1 else 1.0

    midi = 69.0 + 12.0 * np.log2(freqs / 440.0)
    pitch_class = np.mod(np.round(midi), 12).astype(int)

    chroma = np.zeros((12, S_mag.shape[1]), dtype=np.float64)
    for pc in range(12):
        mask = pitch_class == pc
        if mask.any():
            chroma[pc] = S_mag[mask].sum(axis=0)
    return chroma


_KEY_CHROMA_PLAN_CACHE = {}


def _key_chroma_plan(sr, n_fft, fmin=KEY_FMIN, fmax=KEY_FMAX):
    """Per semitone in [fmin, fmax]: (pitch_class, bin_lo, bin_hi, interp)."""
    cache_key = (sr, n_fft, fmin, fmax)
    plan = _KEY_CHROMA_PLAN_CACHE.get(cache_key)
    if plan is not None:
        return plan
    bin_hz = sr / n_fft
    n_bins = n_fft // 2 + 1
    m_lo = int(np.ceil(69 + 12 * np.log2(fmin / 440.0)))
    m_hi = int(np.floor(69 + 12 * np.log2(min(fmax, sr / 2.0 * 0.95) / 440.0)))
    plan = []
    for m in range(m_lo, m_hi + 1):
        f = 440.0 * 2 ** ((m - 69) / 12.0)
        lo = int(np.ceil(f * 2 ** (-0.5 / 12) / bin_hz))
        hi = int(np.floor(f * 2 ** (0.5 / 12) / bin_hz))
        k = f / bin_hz
        i = int(k)
        if i + 1 >= n_bins:
            break
        plan.append((m % 12, lo, hi, (i, k - i)))
    _KEY_CHROMA_PLAN_CACHE[cache_key] = plan
    return plan


def _key_chroma(S_mag, sr, n_fft):
    """
    12 x n_frames chroma for key detection.

    Each semitone from A1 to ~B6 takes the strongest bin within +-half a
    semitone of its pitch (or, where a semitone is narrower than a bin,
    the magnitude interpolated at its exact frequency), and semitones are
    then folded into pitch classes. Using the peak rather than the sum keeps
    high octaves -- which span many more bins -- from outweighing the
    fundamentals.
    """
    chroma = np.zeros((12, S_mag.shape[1]), dtype=np.float64)
    for pc, lo, hi, (i, t) in _key_chroma_plan(sr, n_fft):
        if hi >= lo:
            v = S_mag[lo:hi + 1].max(axis=0)
        else:
            v = (1.0 - t) * S_mag[i] + t * S_mag[i + 1]
        chroma[pc] += v
    return chroma


def key_confidence_label(confidence):
    """'High' / 'Medium' / 'Low' from detect_key()'s best-vs-runner-up gap."""
    if confidence >= KEY_CONFIDENCE_HIGH:
        return "High"
    if confidence >= KEY_CONFIDENCE_MEDIUM:
        return "Medium"
    return "Low"


def tempo_confidence_label(confidence, stable=True):
    """'High' / 'Medium' / 'Low' from the beat's autocorrelation strength.

    A drifting (unstable) tempo is capped at Medium: the median BPM is a
    fair summary, but no single number describes the performance.
    """
    if confidence >= 0.5 and stable:
        return "High"
    if confidence >= 0.2:
        return "Medium"
    return "Low"


def detect_key(chroma_vector):
    """
    Krumhansl-Schmuckler key detection via Pearson correlation.

    Returns (key_name, is_minor, best_score, confidence, alternate_key).
    `confidence` is the correlation gap between the best and second-best
    key -- a low value means the piece sits ambiguously between two keys
    (usually relative major/minor, which share 6 of 7 scale tones).
    """
    x = chroma_vector - chroma_vector.mean()
    x_norm = np.linalg.norm(x) + 1e-8

    scores = {}
    for i, pitch in enumerate(PITCH_CLASSES):
        for mode, base_profile in (("Major", MAJOR_PROFILE), ("Minor", MINOR_PROFILE)):
            profile = np.roll(base_profile, i)
            p = profile - profile.mean()
            p_norm = np.linalg.norm(p) + 1e-8
            scores[f"{pitch} {mode}"] = float(np.dot(x, p) / (x_norm * p_norm))

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_key, best_score = ranked[0]
    alternate_key, alt_score = ranked[1]
    confidence = float(best_score - alt_score)
    is_minor = "Minor" in best_key
    return best_key, is_minor, best_score, confidence, alternate_key


def relative_key(key_name):
    """'A Minor' -> 'C Major', 'C Major' -> 'A Minor' (same notes, other mode)."""
    root, mode = key_name.split(" ", 1)
    sharp = {v: k for k, v in FLAT_EQUIVALENTS.items()}.get(root, root)
    i = PITCH_CLASSES.index(sharp)
    if mode == "Minor":
        return f"{PITCH_CLASSES[(i + 3) % 12]} Major"
    return f"{PITCH_CLASSES[(i + 9) % 12]} Minor"


def to_flat_notation(key_name):
    root, mode = key_name.split(" ", 1)
    return f"{FLAT_EQUIVALENTS.get(root, root)} {mode}"


class AudioAnalyzer:
    """Cross-platform (desktop + Android) BPM/key/waveform analyzer."""

    N_FFT = 2048
    HOP_LENGTH = 512

    @classmethod
    def analyze_file(cls, filepath, target_sr=22050):
        try:
            from okf.decode import decode  # local import: decode imports this module

            y, sr = decode(filepath, target_sr=target_sr, mono=True)
            if len(y) == 0:
                raise ValueError("Empty audio signal")

            S_mag = _stft_magnitude(y, n_fft=cls.N_FFT, hop_length=cls.HOP_LENGTH)

            onset_env, onset_low = _onset_envelopes(S_mag, sr, cls.N_FFT, cls.HOP_LENGTH)
            tempo = estimate_tempo_details(onset_env, sr, cls.HOP_LENGTH, onset_low=onset_low)

            S_key = _stft_magnitude(y, n_fft=KEY_N_FFT, hop_length=KEY_HOP)
            chroma = _key_chroma(S_key, sr, KEY_N_FFT)
            del S_key
            chroma_avg = chroma.mean(axis=1)
            chroma_norm = chroma_avg / (np.linalg.norm(chroma_avg) + 1e-8)

            key_name, is_minor, key_score, key_confidence, alternate_key = detect_key(
                chroma_norm
            )

            step = max(1, len(y) // 1000)
            samples = y[::step]
            max_abs = float(np.max(np.abs(samples))) if len(samples) else 1.0
            if max_abs == 0:
                max_abs = 1.0
            waveform_data = (samples / max_abs).astype(np.float32).tolist()

            duration = float(len(y) / sr)

            return {
                "bpm": round(tempo["bpm"], 2),
                "bpm_confidence": round(tempo["confidence"], 3),
                "bpm_low": round(tempo["bpm_low"], 1),
                "bpm_high": round(tempo["bpm_high"], 1),
                "tempo_stable": tempo["stable"],
                "tempo_curve": [round(v, 1) for v in tempo["curve"]],
                "key": to_flat_notation(key_name),
                "is_minor": is_minor,
                "key_confidence": round(key_confidence, 3),
                "key_confidence_label": key_confidence_label(key_confidence),
                "bpm_confidence_label": tempo_confidence_label(
                    tempo["confidence"], tempo["stable"]
                ),
                "alternate_key": to_flat_notation(alternate_key),
                "relative_key": to_flat_notation(relative_key(key_name)),
                "duration": duration,
                "sample_rate": int(sr),
                "waveform_data": waveform_data[:1000],
            }
        except Exception as e:
            raise Exception(f"Analysis failed: {str(e)}") from e
