# Algorithm notes: porting `audio_analyser.py` → `audio_analysis.py`

Thought process behind the rewrite, kept separate from the code so it doesn't
rot into stale comments.

## Why not just reuse the original file as-is

The original (`Octave_live_wire/backing_track_creator/audio_analyser.py`) is a
clean, correct Django-side implementation, but it leans on `librosa`, which
transitively pulls in `numba` (JIT compiler), `scipy`, `soundfile`,
`audioread`, and `matplotlib`. None of these have dependable
python-for-android recipes:

- `numba` needs LLVM at build time — no Android recipe exists, and building
  one is a multi-week project on its own.
- `scipy` *has* a p4a recipe but it's fragile and frequently breaks across
  NDK/API-level combinations.
- `soundfile`/`audioread` expect `libsndfile`/`ffmpeg`/`gstreamer` to be
  present on the system — none of that exists inside an Android app sandbox.
- `matplotlib` can theoretically be recipe-built for Android but it's heavy
  (fonts, backends) for a feature that's just "draw a waveform," which Kivy's
  own `Canvas`/`Line` can do natively and far more cheaply.

Given the goal is one codebase that builds for both Android (buildozer) and
Windows, keeping librosa as a hard dependency means the Android build either
fails outright or becomes a fragile, unmaintainable pile of custom p4a
recipes. So the analyzer was rewritten on NumPy alone — the one heavy
dependency that *does* have a stable, official p4a recipe.

## What changed algorithmically (not just "removed a library")

**1. BPM — octave choice and drifting tempo.**
The original calls `librosa.beat.beat_track` directly and trusts its output.
Beat trackers are well known to lock onto half or double the felt tempo.
The first rewrite re-scored 1x/2x/0.5x against one whole-track
autocorrelation, but in practice that rarely changed anything: the peak it
started from was by definition the best-supported, and on a real improvised
A-minor piece (felt ≈ 92 BPM) it reported 184 — the eighth notes.

`estimate_tempo_details()` now:
- builds the onset envelope from 36 log-spaced bands, log-compressed against
  the loudest bin (the old `20*log10(S + 1e-6)` let -120 dB noise-floor
  flutter count as onsets), plus a separate **low band (< 250 Hz)** — bass
  and kick mark the felt beat while the full band is dominated by
  subdivisions;
- uses a **tempogram** (autocorrelation of 8 s windows, 2 s apart) instead of
  one global autocorrelation, so a performance without a metronome, whose
  tempo drifts, still has a measurable local beat;
- scores every power-of-two octave of the dominant period by full-band +
  low-band support times a mild log-normal prior around 120 BPM, starting
  from the fastest and dropping an octave only if it wins by >10% (a pure
  pulse supports its half-tempo equally, so ties go to the faster level);
- tracks the beat per window within ±25% of the choice (parabolic peak
  interpolation — whole-frame lags alone quantize to ~7% steps) and reports
  the **median** plus the 10th–90th percentile range and a tempo curve.
  ±4% of the median over 80% of the track counts as "steady".

Verified on synthetic click tracks 70–170 BPM (exact octave), quarter-note
bass under eighth-note hats (reports the bass tempo), and an 80→110 BPM
accelerando (monotone curve) — see `tests/test_tempo_and_live.py`.

**2. Key detection — correlation instead of dot product.**
The original scores the Krumhansl-Schmuckler profiles with a raw dot product:
`np.dot(chroma_vector, profile)`. That's a bug-adjacent shortcut: the
Krumhansl-Schmuckler method is defined over the *correlation* between the
(mean-centered) chroma distribution and each key profile, not the raw inner
product. A dot product is biased toward whichever profile has the larger
overall magnitude/energy — for our profiles that's a mild but real bias
towards the tonic pitch class carrying more weight than it should relative to
the *shape* of the profile. Switching to Pearson correlation
(mean-center both vectors, normalize by their norms) is the textbook
approach and empirically more accurate on ambiguous material.

**3. Key confidence + alternate key (new).**
The original returns only the winning key with no notion of how confident
that pick was. Major/minor relative keys (e.g. C Major / A Minor) share 6 of
7 scale tones, so chroma-only detection is *structurally* unable to
distinguish them from pitch content alone — the correlation gap between the
top two candidates for such pieces is small by construction, not because the
algorithm is failing. Surfacing `key_confidence` (score gap between 1st and
2nd place) and `alternate_key` (the runner-up) turns a silent coin-flip into
visible information the UI can show the user ("F# Minor, or possibly A
Major") instead of asserting false certainty.

**4. Key detection — chroma that resolves bass notes, better profiles.**
A synthetic test set of real note combinations (I-IV-V-I, I-vi-IV-V, ii-V-I,
i-iv-V-i, i-iv-v-i, i-VI-III-VII and scales in all 24 keys, 5-partial
tones) scored only 52/96 with the original method. Causes and fixes:
- *Bass in the wrong bin.* With a 2048-point FFT at 22.05 kHz bins are
  10.8 Hz apart while low notes are ~4 Hz apart: C#2 (69.3 Hz) landed in the
  bin labelled C, so keys shifted by a semitone depending on the tonic. Key
  detection now runs its own 8192-point STFT (2.7 Hz bins; the hop grows to
  2048, so cost is unchanged — key needs no time resolution).
- *High octaves outweighed fundamentals.* Summing every bin into its pitch
  class lets a semitone at 4 kHz (~22 bins) swamp one at 100 Hz (<1 bin).
  `_key_chroma()` takes the peak bin per semitone from A1 to 2 kHz (or
  interpolates where a semitone is narrower than a bin), then folds.
- *Profiles.* Krumhansl-Kessler (1982) probe-tone profiles drift towards the
  dominant key; Albrecht & Shanahan (2013) corpus profiles do not.
Result: every unambiguous case correct (`tests/test_key_detection.py`).
The Aeolian loop i-VI-III-VII is the exception by nature — Am-F-C-G *is*
C major's vi-IV-I-V — so the app always shows the **relative key** next to
the result, and a High/Medium/Low **confidence label**.

**5. Every audio format, decoded in memory.**
`okf/decode.py` turns any file into one float32 array + sample rate:
WAV via the built-in parser (PCM 8–32-bit, float, extensible — no
dependency, so Android always has it); on Android everything else goes
through the OS `MediaExtractor`/`MediaCodec` (whatever the phone can play);
on desktop `soundfile` (MP3, FLAC, OGG/Opus, AIFF…) and then ffmpeg — on
PATH, or the binary shipped in the `imageio-ffmpeg` wheel — for M4A/AAC, WMA,
WebM and the rest. The Convert tab is now just "export as WAV".

## What's intentionally *not* claimed to be equivalent

This is not a bit-for-bit reimplementation of librosa's `chroma_stft` or
`beat_track` — it's a from-scratch STFT → onset-envelope → autocorrelation →
chroma-folding pipeline built to match the same conceptual pipeline with
NumPy-only primitives. On clean, rhythmically steady material the two should
agree closely; on ambiguous or highly syncopated material they may disagree
in ways neither is definitively "more correct" about — tempo/key estimation
from audio alone is inherently a best-effort signal, not ground truth.

## Stem separation follow-on (see `separation.py`)

The same constraint (no numba/scipy/torch on Android) is why stem separation
is split into two tiers rather than one implementation:

- **Desktop**: real Demucs (PyTorch) — best quality, four true stems
  (vocals/drums/bass/other), because torch installs fine via pip on
  Windows/Linux/macOS.
- **Android**: a DSP fallback (median-filter harmonic/percussive split +
  center-channel phase-cancellation vocal isolation) — genuinely functional,
  built from NumPy only, but a different quality tier and explicitly labeled
  as such in the UI rather than pretending it's Demucs-equivalent.

There is no way to get real Demucs *inside* the APK today: PyTorch has no
official Android build and no python-for-android recipe exists for it. Any
tool claiming otherwise for a buildozer/p4a project would either be lying
about what ships in the APK or shipping a multi-hundred-MB experimental
build unlikely to survive a GitHub Actions CI run.
