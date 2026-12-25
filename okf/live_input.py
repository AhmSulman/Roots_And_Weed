"""
Live microphone key detection (desktop + Android).

Audio comes from:
  * Android: android.media.AudioRecord via pyjnius (bundled with Kivy's
    python-for-android recipe), 16-bit mono at 44.1 kHz -- the only rate
    Android guarantees on every device. Needs the RECORD_AUDIO permission.
  * Desktop: the optional `sounddevice` package (PortAudio), recorded at the
    input device's default rate.

Either way the audio is resampled to the analyzer's rate and fed to
LiveKeyDetector, which keeps a running chroma sum so the key estimate
sharpens as more music arrives. Quiet frames (below a noise gate) are
skipped so silence between phrases doesn't dilute the estimate.
"""

import threading
import time
import wave

import numpy as np

from okf.audio_analysis import (
    KEY_HOP,
    KEY_N_FFT,
    _key_chroma,
    _resample,
    _stft_magnitude,
    detect_key,
    key_confidence_label,
    relative_key,
    to_flat_notation,
)

ANALYSIS_SR = 22050
MAX_SECONDS = 60.0


class MicrophoneUnavailable(Exception):
    """No usable microphone (missing backend, permission denied, no device)."""


# -- key accumulation --------------------------------------------------------

class LiveKeyDetector:
    """Incremental key estimate from a stream of mono float32 chunks."""

    # Frames quieter than this (RMS, full scale = 1.0) are ignored: ~ -50 dBFS.
    GATE_RMS = 10 ** (-50 / 20)
    # Need this much non-silent audio before showing a key at all.
    MIN_VOICED_SECONDS = 2.0

    def __init__(self, sr=ANALYSIS_SR, n_fft=KEY_N_FFT, hop=KEY_HOP):
        self.sr = sr
        self.n_fft = n_fft
        self.hop = hop
        self._pending = np.zeros(0, dtype=np.float32)
        self.chroma_sum = np.zeros(12)
        self.voiced_frames = 0
        self.total_samples = 0
        self.level = 0.0  # RMS of the most recent chunk, for a level meter

    @property
    def elapsed(self):
        return self.total_samples / self.sr

    @property
    def voiced_seconds(self):
        return self.voiced_frames * self.hop / self.sr

    def feed(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return
        self.total_samples += chunk.size
        self.level = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        self._pending = np.concatenate([self._pending, chunk])
        if len(self._pending) < self.n_fft:
            return

        n_frames = 1 + (len(self._pending) - self.n_fft) // self.hop
        used = (n_frames - 1) * self.hop + self.n_fft
        block = self._pending[:used]

        frames = np.lib.stride_tricks.as_strided(
            block,
            shape=(n_frames, self.n_fft),
            strides=(block.strides[0] * self.hop, block.strides[0]),
        )
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        voiced = rms >= self.GATE_RMS

        if voiced.any():
            S = _stft_magnitude(block, n_fft=self.n_fft, hop_length=self.hop)
            chroma = _key_chroma(S[:, voiced], self.sr, self.n_fft)
            self.chroma_sum += chroma.sum(axis=1)
            self.voiced_frames += int(voiced.sum())

        # Keep the overlap so the next block's first frame continues seamlessly.
        self._pending = self._pending[n_frames * self.hop:].copy()

    def estimate(self):
        """Current estimate, or None until enough non-silent audio has arrived."""
        if self.voiced_seconds < self.MIN_VOICED_SECONDS or not np.any(self.chroma_sum):
            return None
        chroma = self.chroma_sum / (np.linalg.norm(self.chroma_sum) + 1e-12)
        key_name, is_minor, score, confidence, alternate = detect_key(chroma)
        return {
            "key": to_flat_notation(key_name),
            "is_minor": is_minor,
            "key_confidence": round(confidence, 3),
            "confidence_label": key_confidence_label(confidence),
            "alternate_key": to_flat_notation(alternate),
            "relative_key": to_flat_notation(relative_key(key_name)),
            "voiced_seconds": round(self.voiced_seconds, 1),
        }


# -- microphone backends -----------------------------------------------------

class _AndroidMic:
    SR = 44100

    def __init__(self):
        try:
            from jnius import autoclass
        except ImportError as e:
            raise MicrophoneUnavailable("pyjnius is not available") from e
        AudioRecord = autoclass("android.media.AudioRecord")
        AudioFormat = autoclass("android.media.AudioFormat")
        AudioSource = autoclass("android.media.MediaRecorder$AudioSource")

        channel = AudioFormat.CHANNEL_IN_MONO
        encoding = AudioFormat.ENCODING_PCM_16BIT
        min_buf = AudioRecord.getMinBufferSize(self.SR, channel, encoding)
        if min_buf <= 0:
            raise MicrophoneUnavailable("This device does not support 44.1 kHz mono recording")
        self._chunk_bytes = max(min_buf, self.SR // 5 * 2)  # ~200 ms of 16-bit audio
        self._rec = AudioRecord(
            AudioSource.MIC, self.SR, channel, encoding, self._chunk_bytes * 4
        )
        if self._rec.getState() != AudioRecord.STATE_INITIALIZED:
            self._rec.release()
            raise MicrophoneUnavailable(
                "Could not open the microphone (is the microphone permission granted?)"
            )
        self._rec.startRecording()
        self.sample_rate = self.SR

    def read(self):
        buf = bytearray(self._chunk_bytes)
        n = self._rec.read(buf, 0, len(buf))  # pyjnius copies the Java byte[] back
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(bytes(buf[: n - (n % 2)]), dtype="<i2").astype(np.float32) / 32768.0

    def close(self):
        try:
            self._rec.stop()
        finally:
            self._rec.release()


class _DesktopMic:
    def __init__(self):
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            raise MicrophoneUnavailable(
                "Microphone support needs the 'sounddevice' package: pip install sounddevice"
            ) from e
        try:
            info = sd.query_devices(kind="input")
        except Exception as e:
            raise MicrophoneUnavailable(f"No input device found: {e}") from e
        self.sample_rate = int(info["default_samplerate"]) or 44100
        self._block = self.sample_rate // 5  # ~200 ms
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32", blocksize=self._block
            )
            self._stream.start()
        except Exception as e:
            raise MicrophoneUnavailable(f"Could not open the microphone: {e}") from e

    def read(self):
        data, _overflowed = self._stream.read(self._block)
        return np.asarray(data, dtype=np.float32).reshape(-1)

    def close(self):
        self._stream.stop()
        self._stream.close()


def open_microphone():
    from kivy.utils import platform

    if platform == "android":
        return _AndroidMic()
    return _DesktopMic()


def request_mic_permission(callback):
    """Calls callback(granted: bool). Asks at runtime on Android, no-op elsewhere."""
    from kivy.utils import platform

    if platform != "android":
        callback(True)
        return
    from android.permissions import Permission, check_permission, request_permissions

    if check_permission(Permission.RECORD_AUDIO):
        callback(True)
        return

    def _on_result(permissions, grants):
        callback(bool(grants) and all(grants))

    request_permissions([Permission.RECORD_AUDIO], _on_result)


# -- session -----------------------------------------------------------------

def _write_wav(path, y, sr):
    pcm = (np.clip(y, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class LiveKeySession:
    """
    Records up to `max_seconds` from the microphone on a background thread.

    on_update(state) is called about twice a second, and on_done(state, error)
    once at the end. Both are called from the worker thread: wrap them with
    kivy's @mainthread before touching widgets. `state` holds elapsed,
    progress (0-1), level and, once available, the estimate() fields. If
    save_path is given, the recording is written there as a 16-bit WAV and
    state["wav_path"] is set.
    """

    UPDATE_INTERVAL = 0.5

    def __init__(self, on_update, on_done, max_seconds=MAX_SECONDS, save_path=None,
                 mic_factory=open_microphone):
        self.on_update = on_update
        self.on_done = on_done
        self.max_seconds = max_seconds
        self.save_path = save_path
        self._mic_factory = mic_factory
        self._stop = threading.Event()
        self._thread = None
        self.detector = LiveKeyDetector()

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def _state(self):
        d = self.detector
        state = {
            "elapsed": round(d.elapsed, 1),
            "progress": min(1.0, d.elapsed / self.max_seconds),
            "level": d.level,
        }
        est = d.estimate()
        if est:
            state.update(est)
        return state

    def _run(self):
        try:
            mic = self._mic_factory()
        except MicrophoneUnavailable as e:
            self.on_done(None, str(e))
            return
        except Exception as e:
            self.on_done(None, f"Could not open the microphone: {e}")
            return

        recorded = []
        last_update = 0.0
        error = None
        try:
            while not self._stop.is_set() and self.detector.elapsed < self.max_seconds:
                chunk = mic.read()
                if chunk.size == 0:
                    time.sleep(0.01)
                    continue
                # Never record past max_seconds.
                remaining = int(np.ceil((self.max_seconds - self.detector.elapsed) * mic.sample_rate))
                chunk = chunk[: max(0, remaining)]
                if chunk.size == 0:
                    break
                y = _resample(chunk, mic.sample_rate, ANALYSIS_SR)
                self.detector.feed(y)
                if self.save_path:
                    recorded.append(y)
                now = time.monotonic()
                if now - last_update >= self.UPDATE_INTERVAL:
                    last_update = now
                    self.on_update(self._state())
        except Exception as e:
            error = f"Recording failed: {e}"
        finally:
            try:
                mic.close()
            except Exception:
                pass

        state = self._state()
        if self.save_path and recorded:
            try:
                _write_wav(self.save_path, np.concatenate(recorded), ANALYSIS_SR)
                state["wav_path"] = self.save_path
            except Exception as e:
                error = error or f"Could not save the recording: {e}"
        self.on_done(state, error)
