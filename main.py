"""
OKF - Octave Key Finder
Cross-platform (Android + Windows) BPM / key finder and stem separator.
Material Design UI via KivyMD.
"""

import math
import os
import threading
import time

from kivy.clock import mainthread
from kivy.graphics import Color, Line
from kivy.properties import BooleanProperty, ListProperty, NumericProperty, StringProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.utils import platform
from kivymd.app import MDApp
from kivymd.uix.bottomnavigation import MDBottomNavigation, MDBottomNavigationItem  # noqa: F401 (used by okf.kv)
from kivymd.uix.boxlayout import MDBoxLayout  # noqa: F401 (used by okf.kv)
from kivymd.uix.button import MDRaisedButton  # noqa: F401 (used by okf.kv)
from kivymd.uix.card import MDCard  # noqa: F401 (used by okf.kv)
from kivymd.uix.filemanager import MDFileManager
from kivymd.uix.label import MDLabel  # noqa: F401 (used by okf.kv)
from kivymd.uix.progressbar import MDProgressBar  # noqa: F401 (used by okf.kv)
from kivymd.uix.toolbar import MDTopAppBar  # noqa: F401 (used by okf.kv)

from okf.audio_analysis import AudioAnalyzer
from okf.live_input import MAX_SECONDS, LiveKeySession, request_mic_permission
from okf.decode import SUPPORTED_EXTENSIONS
from okf.mp3_convert import ConversionError, convert_to_wav
from okf.separation import is_torch_available, separate_desktop, separate_dsp
from okf.storage import browse_root, request_storage_permission, sub_dir



def uses_desktop_separation():
    return platform not in ("android", "ios") and is_torch_available()


class WaveformView(BoxLayout):
    waveform_data = ListProperty([])

    def on_waveform_data(self, *args):
        self.canvas.after.clear()
        if not self.waveform_data:
            return
        with self.canvas.after:
            Color(0.40, 0.78, 1.0, 1)
            w, h = self.width, self.height
            n = len(self.waveform_data)
            points = []
            for i, sample in enumerate(self.waveform_data):
                x = self.x + (i / max(1, n - 1)) * w
                y = self.y + (h / 2) + (sample * h / 2 * 0.9)
                points.extend([x, y])
            if len(points) >= 4:
                Line(points=points, width=1.2)

    def on_size(self, *args):
        self.on_waveform_data()

    def on_pos(self, *args):
        self.on_waveform_data()


class TempoCurveView(BoxLayout):
    """Sparkline of BPM over time, with the median drawn as a faint line."""

    curve = ListProperty([])
    median = NumericProperty(0)

    def on_curve(self, *args):
        self.canvas.after.clear()
        if len(self.curve) < 2:
            return
        lo, hi = min(self.curve), max(self.curve)
        span = max(hi - lo, 0.05 * max(hi, 1.0))  # don't amplify tiny jitter
        mid = (hi + lo) / 2.0
        lo, hi = mid - span / 2.0, mid + span / 2.0
        w, h = self.width, self.height

        def to_y(v):
            return self.y + 2 + (v - lo) / (hi - lo) * (h - 4)

        n = len(self.curve)
        pts = []
        for i, v in enumerate(self.curve):
            pts.extend([self.x + i / (n - 1) * w, to_y(v)])
        with self.canvas.after:
            if self.median:
                Color(1, 1, 1, 0.18)
                Line(points=[self.x, to_y(self.median), self.x + w, to_y(self.median)], width=1)
            Color(1.0, 0.76, 0.03, 1)
            Line(points=pts, width=1.3)

    def on_size(self, *args):
        self.on_curve()

    def on_pos(self, *args):
        self.on_curve()


class RootWidget(BoxLayout):
    status_text = StringProperty("Pick an audio file (WAV, MP3, FLAC, M4A, OGG, ...) to begin.")
    bpm_text = StringProperty("--")
    bpm_detail_text = StringProperty("")
    tempo_curve = ListProperty([])
    tempo_median = NumericProperty(0)
    key_text = StringProperty("--")
    key_detail_text = StringProperty("")
    confidence_text = StringProperty("")
    separation_mode_text = StringProperty("")
    waveform_data = ListProperty([])
    is_busy = BooleanProperty(False)
    current_filepath = StringProperty("")

    convert_status_text = StringProperty(
        "Pick any audio file to export it as a WAV (same sample rate and channels)."
    )
    convert_source_name = StringProperty("")
    converted_wav_path = StringProperty("")
    convert_busy = BooleanProperty(False)

    live_key_text = StringProperty("--")
    live_detail_text = StringProperty("")
    live_status_text = StringProperty(
        f"Play or sing into the microphone. OKF listens for up to {int(MAX_SECONDS)} seconds "
        "and refines the key as it hears more."
    )
    live_time_text = StringProperty(f"0 / {int(MAX_SECONDS)} s")
    live_progress = NumericProperty(0)
    live_level = NumericProperty(0)
    live_running = BooleanProperty(False)
    live_wav_path = StringProperty("")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._fm_mode = "audio"
        self._live_session = None
        self.file_manager = MDFileManager(
            exit_manager=self.exit_file_manager,
            select_path=self.select_path,
            ext=SUPPORTED_EXTENSIONS,
        )

    # -- shared file manager, filtered per tab -----------------------------

    def open_audio_chooser(self):
        self._fm_mode = "audio"
        self.file_manager.ext = SUPPORTED_EXTENSIONS
        request_storage_permission(self._show_file_manager)

    def open_convert_chooser(self):
        self._fm_mode = "convert"
        self.file_manager.ext = [e for e in SUPPORTED_EXTENSIONS if e != ".wav"]
        request_storage_permission(self._show_file_manager)

    @mainthread
    def _show_file_manager(self, granted):
        if not granted:
            message = "Storage permission is needed to open audio files."
            if self._fm_mode == "convert":
                self.convert_status_text = message
            else:
                self.status_text = message
            return
        self.file_manager.show(browse_root())

    def exit_file_manager(self, *args):
        self.file_manager.close()

    def select_path(self, path):
        self.exit_file_manager()
        if self._fm_mode == "convert":
            self.convert_source_name = os.path.basename(path)
            self.convert_status_text = f"Selected {self.convert_source_name}. Ready to convert."
            self._convert_source_path = path
            self.converted_wav_path = ""
        else:
            self.current_filepath = path
            self.run_analysis(path)

    # -- Any format -> WAV conversion tab -----------------------------------

    def run_conversion(self):
        source = getattr(self, "_convert_source_path", "")
        if self.convert_busy or not source:
            return
        self.convert_busy = True
        self.convert_status_text = f"Converting {os.path.basename(source)}..."
        threading.Thread(target=self._convert_thread, args=(source,), daemon=True).start()

    def _convert_thread(self, source):
        try:
            base = os.path.splitext(os.path.basename(source))[0]
            out_path = os.path.join(sub_dir("converted"), f"{base}.wav")
            convert_to_wav(source, out_path)
            self._on_conversion_done(out_path, None)
        except ConversionError as e:
            self._on_conversion_done(None, str(e))
        except Exception as e:
            self._on_conversion_done(None, f"Unexpected error: {e}")

    @mainthread
    def _on_conversion_done(self, out_path, error):
        self.convert_busy = False
        if error:
            self.convert_status_text = f"Conversion failed: {error}"
            return
        self.converted_wav_path = out_path
        self.convert_status_text = f"Converted -> {os.path.basename(out_path)}. Ready to analyze."

    def use_converted_in_analyzer(self):
        if not self.converted_wav_path:
            return
        self.current_filepath = self.converted_wav_path
        if "bottom_nav" in self.ids:
            self.ids.bottom_nav.switch_tab("analyze")
        self.run_analysis(self.converted_wav_path)

    def run_analysis(self, filepath):
        if self.is_busy:
            return
        self.is_busy = True
        self.status_text = f"Analyzing {os.path.basename(filepath)}..."
        threading.Thread(target=self._analyze_thread, args=(filepath,), daemon=True).start()

    def _analyze_thread(self, filepath):
        try:
            result = AudioAnalyzer.analyze_file(filepath)
            self._on_analysis_done(result, None)
        except Exception as e:
            self._on_analysis_done(None, str(e))

    @mainthread
    def _on_analysis_done(self, result, error):
        self.is_busy = False
        if error:
            self.status_text = f"Error: {error}"
            return

        self.bpm_text = f"{result['bpm']:.0f}"
        if result.get("tempo_stable", True):
            tempo_shape = "steady"
        else:
            tempo_shape = f"varies {result['bpm_low']:.0f}–{result['bpm_high']:.0f}"
        self.bpm_detail_text = f"{result['bpm_confidence_label']} confidence\n{tempo_shape}"
        self.tempo_median = result["bpm"]
        self.tempo_curve = result.get("tempo_curve", [])

        self.key_text = result["key"]
        self.key_detail_text = (
            f"{result['key_confidence_label']} confidence\nrelative {result['relative_key']}"
        )
        self.confidence_text = (
            f"Next closest key: {result['alternate_key']}  ·  "
            f"key score gap {result['key_confidence']:.2f}  ·  "
            f"beat strength {result['bpm_confidence']:.2f}"
        )
        self.waveform_data = result["waveform_data"]
        self.status_text = (
            f"Done · {result['duration']:.1f}s · {result['sample_rate']} Hz"
        )

    def run_separation(self):
        if self.is_busy or not self.current_filepath:
            return
        self.is_busy = True
        desktop_mode = uses_desktop_separation()
        self.separation_mode_text = (
            "Demucs (desktop, 4 stems)" if desktop_mode else "DSP fallback (Android-safe)"
        )
        self.status_text = "Separating stems... this can take a while."
        threading.Thread(
            target=self._separate_thread, args=(self.current_filepath, desktop_mode), daemon=True
        ).start()

    def _separate_thread(self, filepath, desktop_mode):
        try:
            out_dir = sub_dir("stems")
            if desktop_mode:
                stems = separate_desktop(filepath, out_dir)
            else:
                stems = separate_dsp(filepath, out_dir)
            self._on_separation_done(stems, out_dir, None)
        except Exception as e:
            self._on_separation_done(None, None, str(e))

    @mainthread
    def _on_separation_done(self, stems, out_dir, error):
        self.is_busy = False
        if error:
            self.status_text = f"Separation error: {error}"
            return
        names = ", ".join(stems.keys())
        self.status_text = f"Stems ready in {out_dir}: {names}"


    # -- Live microphone key detection ---------------------------------------

    def toggle_live(self):
        if self.live_running:
            self.stop_live()
        else:
            request_mic_permission(self._on_mic_permission)

    @mainthread
    def _on_mic_permission(self, granted):
        if not granted:
            self.live_status_text = "Microphone permission was denied."
            return
        self.start_live()

    def start_live(self):
        if self.live_running:
            return
        save_path = os.path.join(sub_dir("recordings"), f"live_{time.strftime('%Y%m%d_%H%M%S')}.wav")
        self.live_key_text = "…"
        self.live_detail_text = ""
        self.live_progress = 0
        self.live_level = 0
        self.live_wav_path = ""
        self.live_running = True
        self.live_status_text = "Listening… play something."
        self._live_session = LiveKeySession(
            on_update=self._on_live_update,
            on_done=self._on_live_done,
            max_seconds=MAX_SECONDS,
            save_path=save_path,
        )
        self._live_session.start()

    def stop_live(self):
        if self._live_session:
            self._live_session.stop()

    def _show_live_state(self, state):
        self.live_progress = state["progress"] * 100
        # ~-60 dBFS .. 0 dBFS mapped onto the meter
        level_db = 20 * math.log10(max(state["level"], 1e-6))
        self.live_level = max(0.0, min(100.0, (level_db + 60.0) / 60.0 * 100.0))
        self.live_time_text = f"{state['elapsed']:.0f} / {int(MAX_SECONDS)} s"
        if "key" in state:
            self.live_key_text = state["key"]
            self.live_detail_text = (
                f"relative {state['relative_key']} · {state['confidence_label']} confidence\n"
                f"next closest: {state['alternate_key']} · heard {state['voiced_seconds']:.0f} s of sound"
            )

    @mainthread
    def _on_live_update(self, state):
        self._show_live_state(state)
        if "key" not in state:
            self.live_status_text = "Listening… (need a couple of seconds of sound)"
        else:
            self.live_status_text = "Listening… the estimate firms up as you keep playing."

    @mainthread
    def _on_live_done(self, state, error):
        self.live_running = False
        self.live_level = 0
        self._live_session = None
        if state:
            self._show_live_state(state)
            self.live_level = 0
            self.live_wav_path = state.get("wav_path", "")
        if error:
            self.live_status_text = error
        elif state and "key" in state:
            self.live_status_text = "Done. Analyze the recording to get its BPM too."
        else:
            self.live_key_text = "--"
            self.live_status_text = "Didn't hear enough sound to detect a key. Try again closer to the mic."

    def analyze_live_recording(self):
        if not self.live_wav_path:
            return
        self.current_filepath = self.live_wav_path
        if "bottom_nav" in self.ids:
            self.ids.bottom_nav.switch_tab("analyze")
        self.run_analysis(self.live_wav_path)


class OKFApp(MDApp):
    def on_stop(self):
        if self.root:
            self.root.stop_live()

    def build(self):
        self.title = "OKF - Octave Key Finder"
        self.theme_cls.theme_style = "Dark"
        self.theme_cls.primary_palette = "Teal"
        self.theme_cls.accent_palette = "Amber"
        return RootWidget()


if __name__ == "__main__":
    OKFApp().run()
