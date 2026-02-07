import sounddevice as sd
import soundfile as sf
import numpy as np
import threading
from pathlib import Path

_playback_thread: threading.Thread | None = None
_stop_event = threading.Event()
_lock = threading.Lock()

def play_audio(path: str) -> None:
    """
    Play audio asynchronously.
    Stops any current playback before starting a new one.
    """

    global _playback_thread

    audio_path = Path(path)

    if not audio_path.exists():
        print(f"[PLAYER] File not found: {path}")
        return

    # stop any ongoing playback safely
    stop_audio()

    _stop_event.clear()

    def _playback_worker():
        try:
            data, samplerate = sf.read(str(audio_path))

            if data is None or len(data) == 0:
                print("[PLAYER] Empty audio file")
                return

            if data.dtype != np.float32:
                data = data.astype(np.float32)

            if len(data.shape) > 1:
                data = np.mean(data, axis=1)

            if _stop_event.is_set():
                return

            # auto-pick default output device safely
            device = sd.default.device[1]  # output device

            sd.play(data, samplerate, device=device)
            sd.wait()

        except Exception as e:
            print(f"[PLAYER ERROR] {e}")
        finally:
            sd.stop()

    with _lock:
        _playback_thread = threading.Thread(
            target=_playback_worker,
            daemon=True
        )
        _playback_thread.start()


def stop_audio() -> None:
    """
    Immediately stop any playing audio.
    Safe to call anytime.
    """
    _stop_event.set()
    sd.stop()

# -------- quick test --------
if __name__ == "__main__":
    print("Testing audio playback...")
    test_file = "audio/audio_OUTPUT/tts_107a9c2c.wav"
    play_audio(test_file)

    input("Press Enter to stop playback...")
    stop_audio()
