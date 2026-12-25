"""
Any supported audio format -> WAV file (the "Convert" tab).

The analyzer reads every format directly through okf.decode, so conversion
is no longer required before analysis; this exists for exporting a WAV
(e.g. to use in a DAW, or to share a phone recording). Output keeps the
source's sample rate and channel count, as 16-bit PCM.
"""

import os
import wave

import numpy as np

from okf.decode import DecodeError, decode


class ConversionError(Exception):
    pass


def convert_to_wav(input_path, output_path, target_sr=None, mono=False):
    """Decode input_path (any format okf.decode supports) and write a 16-bit WAV."""
    try:
        y, sr = decode(input_path, target_sr=target_sr, mono=mono)
    except DecodeError as e:
        raise ConversionError(str(e)) from e

    channels = 1 if y.ndim == 1 else y.shape[1]
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return output_path


# Backwards-compatible name from when only MP3 was supported.
convert_mp3_to_wav = convert_to_wav
