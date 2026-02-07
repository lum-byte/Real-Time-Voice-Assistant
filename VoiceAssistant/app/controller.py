import keyboard
import threading
import time

from app.recorder import record_audio_until_released
from app.player import stop_audio
from app.voice_graph import voice_graph


processing_lock = threading.Lock()
interrupt_event = threading.Event()


def run_graph(audio_path: str):
    """Run LangGraph pipeline safely"""
    if interrupt_event.is_set():
        return

    with processing_lock:
        try:
            voice_graph.invoke({
                "audio_path": audio_path
            })
        except Exception as e:
            print(f"[GRAPH ERROR] {e}")


def listen_loop():
    print("\n=== Local Voice Assistant (LangGraph) ===")
    print("Hold H to talk")
    print("Press ESC to exit\n")

    while True:

        # exit
        if keyboard.is_pressed("esc"):
            print("\nShutting down assistant...")
            stop_audio()
            break

        # hold-to-talk
        if keyboard.is_pressed("h"):

            # interrupt AI speech instantly
            interrupt_event.set()
            stop_audio()
            time.sleep(0.05)
            interrupt_event.clear()

            print("\n[Listening...]")

            # record while H held
            audio_path = record_audio_until_released(
                lambda: keyboard.is_pressed("h")
            )

            if audio_path:
                threading.Thread(
                    target=run_graph,
                    args=(audio_path,),
                    daemon=True
                ).start()

            # debounce so it doesn't instantly retrigger
            time.sleep(0.35)

        time.sleep(0.03)


if __name__ == "__main__":
    listen_loop()
