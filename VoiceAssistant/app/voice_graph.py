import time
from typing import TypedDict
from langgraph.graph import StateGraph, END

from app.nodes.stt import speech_to_text
from app.nodes.llm import generate_response
from app.nodes.tts import text_to_speech
from app.player import play_audio
from app.sanitize import sanitize_for_tts

class VoiceState(TypedDict, total=False):
    audio_path: str
    transcript: str
    response: str
    clean_response: str
    response_audio: str

# STT node | converts speech-to-text
def stt_node(state: VoiceState) -> VoiceState:
    transcript = speech_to_text(state["audio_path"])
    print(f"\nYou: {transcript}")
    return {**state, "transcript": transcript}

# LLM node
def llm_node(state: VoiceState) -> VoiceState:
    response = generate_response(state["transcript"])
    print(f"AI: {response}")
    return {**state, "response": response}

# SANITIZE node | cleans LLM output before TTS
def sanitize_node(state: VoiceState) -> VoiceState:
    raw = state.get("response")

    if not raw or not isinstance(raw, str):
        raw = "Sorry, something went wrong."

    clean = sanitize_for_tts(raw)

    if not clean.strip():
        clean = "Sorry, I could not generate a response."

    return {**state, "clean_response": clean}

# TTS node | converts text-to-speech
def tts_node(state: VoiceState) -> VoiceState:
    text = state.get("clean_response")

    # guard against None / empty / bad type
    if not text or not isinstance(text, str) or not text.strip():
        print("[TTS] Invalid or empty text received, skipping TTS.")
        return {**state, "response_audio": ""}

    audio_path = text_to_speech(text)

    if not audio_path:
        print("[TTS] TTS failed to generate audio.")
        return {**state, "response_audio": ""}

    return {**state, "response_audio": audio_path}

# Playback node | runs the audio file
def play_node(state: VoiceState):
    audio_path = state.get("response_audio")

    if not audio_path:
        return state

    play_audio(audio_path)

    # small buffer
    time.sleep(0.25)

    try:
        from soundfile import info
        duration = info(audio_path).duration
        time.sleep(duration)
    except Exception: # noqa
        pass

    return state

# Build Graph
def build_graph():
    builder = StateGraph(VoiceState)  # noqa

    builder.add_node("stt", stt_node)   # noqa
    builder.add_node("llm", llm_node)   # noqa
    builder.add_node("sanitize", sanitize_node)   # noqa
    builder.add_node("tts", tts_node)   # noqa
    builder.add_node("play", play_node) # noqa

    builder.set_entry_point("stt")

    builder.add_edge("stt", "llm")
    builder.add_edge("llm", "sanitize")
    builder.add_edge("sanitize", "tts")
    builder.add_edge("tts", "play")
    builder.add_edge("play", END)

    return builder.compile()

voice_graph = build_graph()

# Sample test
if __name__ == "__main__":
    input_audio = "audio/audio_INPUT/stt_test.wav"

    result = voice_graph.invoke({ # noqa
        "audio_path": input_audio
    })

    print("\n--- FINAL OUTPUT ---")
    print("Transcript:", result.get("transcript"))
    print("LLM Response:", result.get("response"))
    print("Output Audio:", result.get("response_audio"))

