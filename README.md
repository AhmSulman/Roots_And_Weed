# OKF — Octave Key Finder

Cross-platform (Android + Windows) song **key finder**, **BPM finder**, and
**stem separator**, built with Kivy + KivyMD. Ported and rewritten from the
BPM/key algorithm in [Octave Live Wire](../Octave_live_wire) (Django app),
generalized into a standalone mobile/desktop app.

## What it does

- Opens **any common audio format**: WAV (incl. 24-bit and 32-bit float),
  MP3, M4A/AAC, FLAC, OGG, Opus, AIFF, WMA, … (`okf/decode.py`; Android uses
  the phone's own decoders). The **Convert** tab exports any of them as WAV.
- Detects a song's **BPM** and **musical key**, each with a High / Medium /
  Low **confidence label**. The key also shows its **relative key** (A Minor
  ↔ C Major share the same notes). For performances without a metronome the
  BPM card shows the median tempo, its range, and a tempo-over-time curve.
- **Live** tab: listens to the microphone for up to 60 s and refines the key
  as you play or sing; the recording is saved and can be analyzed for BPM.
- Draws the waveform natively via Kivy `Canvas` (no matplotlib dependency).
- Separates a track into stems:
  - **Desktop**: real 4-stem separation via [Demucs](https://github.com/facebookresearch/demucs) (vocals/drums/bass/other) — best quality, requires `torch`.
  - **Android**: pure-NumPy DSP fallback (harmonic/percussive split +
    center-channel vocal isolation) — a different, lighter quality tier,
    labeled as such in the UI. Real Demucs cannot run on Android: there is
    no PyTorch build for Android and no python-for-android recipe for it.

## Project layout

```
main.py                  # Kivy/KivyMD app entrypoint + UI logic
okf.kv                   # Material Design layout
okf/
  audio_analysis.py       # BPM + key detection (pure NumPy, no librosa)
  separation.py            # Demucs (desktop) + DSP fallback (Android-safe)
  decode.py                 # any format -> PCM (WAV parser / soundfile / ffmpeg / MediaCodec)
  live_input.py             # live microphone key detection (sounddevice / AudioRecord)
  mp3_convert.py            # any format -> WAV export (Convert tab)
  ALGORITHM_NOTES.md        # Why it's built this way, and what changed vs. the original
buildozer.spec            # Android build config (python-for-android)
requirements-desktop.txt  # Windows/Linux/macOS deps (adds torch + demucs)
.github/workflows/
  build-apk.yml            # Builds the Android APK on every push to main
  build-windows.yml         # Builds a Windows executable on every push to main
```

## Running locally (desktop)

```bash
pip install -r requirements-desktop.txt
python main.py
```

## Building the APK (no Linux machine required)

Buildozer/python-for-android only build on Linux. Since development here is
on Windows, the APK is built by **GitHub Actions** instead:

1. Push to `main` (or run the workflow manually from the Actions tab).
2. The `Build Android APK` workflow runs `buildozer android debug` on an
   Ubuntu runner and uploads the resulting `.apk` as a workflow artifact.
3. Download it from the workflow run's **Artifacts** section.

The first build is slow (~20-40 min) because it bootstraps the whole
Android NDK/SDK toolchain; later builds are faster thanks to caching inside
the `buildozer-action`.

## Building for Windows

The `Build Windows executable` workflow packages the app with PyInstaller
on a `windows-latest` runner and uploads `dist/OKF/` as an artifact. That CI
build intentionally skips `torch`/`demucs` to keep CI fast and reliable — it
will use the DSP separation fallback. For a release build with real Demucs
separation on Windows, run PyInstaller locally after
`pip install -r requirements-desktop.txt`.

## Known limitations

- Relative major/minor keys share all their notes; when a piece never
  clearly settles on its tonic the app may pick the relative key — it's
  shown on screen for exactly that reason.
- The Android microphone and MediaCodec paths are written against the
  Android APIs but can only be exercised in a built APK.
- Android stem separation is DSP-based, not neural — see
  `okf/ALGORITHM_NOTES.md` for why, and what it actually does.
- Tempo/key detection is a best-effort estimate on any audio-only algorithm;
  confidence scores are surfaced so the UI never asserts false certainty.
