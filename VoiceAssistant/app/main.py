from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path
import shutil
import uuid
import threading

from app.voice_graph import voice_graph
from app.player import stop_audio
from config import AUDIO_INPUT_DIR

app = FastAPI(title="Local Voice Assistant API")

processing_lock = threading.Lock()
interrupt_event = threading.Event()

# HEALTH
@app.get("/")
def root():
    return {"status": "voice-assistant-running"}

@app.get("/health")
def health():
    return {"ok": True}

# INTERRUPT (stop speaking)
@app.post("/interrupt")
def interrupt():
    interrupt_event.set()
    stop_audio()
    interrupt_event.clear()
    return {"status": "interrupted"}

# RUN GRAPH SAFELY
def run_graph(audio_path: str):
    if interrupt_event.is_set():
        return None

    with processing_lock:
        try:
            result = voice_graph.invoke({
                "audio_path": audio_path
            })
            return result
        except Exception as e:
            print(f"[GRAPH ERROR] {e}")
            return None

# MAIN VOICE ENDPOINT
@app.post("/voice")
async def voice_chat(file: UploadFile = File(...)):
    """
    Upload audio → returns spoken AI response
    """

    # interrupt any playing audio first
    interrupt_event.set()
    stop_audio()
    interrupt_event.clear()

    # save uploaded file
    file_id = uuid.uuid4().hex[:8]
    input_path = AUDIO_INPUT_DIR / f"api_{file_id}.wav"

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer) # noqa

    # run pipeline
    result = run_graph(str(input_path))

    if not result:
        return JSONResponse(
            status_code=500,
            content={"error": "Pipeline failed"}
        )

    output_audio = result.get("response_audio")

    if not output_audio or not Path(output_audio).exists():
        return {
            "transcript": result.get("transcript"),
            "response": result.get("llm_response"),
            "audio": None
        }

    return FileResponse(
        output_audio,
        media_type="audio/wav",
        filename="response.wav"
    )
