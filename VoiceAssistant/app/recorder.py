import sounddevice as sd
import numpy as np
import wave
import uuid
import time
from pathlib import Path
import threading

# -------- Paths --------
BASE_DIR = Path("audio")
AUDIO_IN = BASE_DIR / "audio_INPUT"
TEMP_DIR = BASE_DIR / "temp"

AUDIO_IN.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
CHANNELS = 1

# -------- Cleanup old temp files (3 days) --------
def cleanup_temp():
    while True:
        now = time.time()
        for file in TEMP_DIR.glob("*.wav"):
            if now - file.stat().st_mtime > 60 * 60 * 24 * 3:
                try:
                    file.unlink()
                except Exception: # noqa
                    pass
        time.sleep(3600)  # run every hour

# start cleanup thread
threading.Thread(target=cleanup_temp, daemon=True).start()

# -------- Recording --------
def record_audio_until_released(is_recording_flag) -> str:
    """
    Records audio while is_recording_flag() returns True.
    Returns path to saved wav file.
    """

    frames = []

    def callback(indata, frames_count, time_info, status):  # noqa
        if is_recording_flag():
            frames.append(indata.copy())

    with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            callback=callback,
    ):

        while is_recording_flag():
            sd.sleep(50)

    if not frames:
        return ""

    audio_data = np.concatenate(frames, axis=0)

    filename = f"rec_{uuid.uuid4().hex[:8]}.wav"
    filepath = TEMP_DIR / filename

    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_data.tobytes())

    return str(filepath)


# -------- Delete temp after STT --------
def delete_after_stt(path: str):
    try:
        p = Path(path)
        if p.exists():
            p.unlink()
    except Exception: # noqa
        pass

# -------- quick test --------
if __name__ == "__main__":
    print("Hold recording for 3 seconds...")

    start = time.time()

    def flag():
        return time.time() - start < 3

    path = record_audio_until_released(flag)
    print("saved:", path)
