"""Validate and decode short recordings for both Armenian speech backends."""

from io import BytesIO

MAX_SECONDS = 30
MAX_BYTES = 1024 * 1024
SAMPLE_RATE = 16000
FORMATS = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4", "audio/wav": "wav"}


def decode_recording(audio, media_type):
    """Return 16 kHz mono samples or an error code safe to show to a client."""
    import av
    import numpy as np

    if not audio or len(audio) > MAX_BYTES or media_type not in FORMATS:
        return None, "invalid_audio"
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    sample_count = 0
    try:
        with av.open(BytesIO(audio), format=FORMATS[media_type]) as container:
            if not container.streams.audio:
                return None, "invalid_audio"
            for frame in container.decode(audio=0):
                for converted in resampler.resample(frame):
                    sample_count += converted.samples
                    # Allow the browser recorder's final frame to finish at the time limit.
                    if sample_count > (MAX_SECONDS + 1) * SAMPLE_RATE:
                        return None, "too_long"
                    chunks.append(converted.to_ndarray().ravel())
    except (av.error.FFmpegError, ValueError):
        return None, "invalid_audio"
    if not chunks:
        return None, "invalid_audio"
    return np.concatenate(chunks), None
