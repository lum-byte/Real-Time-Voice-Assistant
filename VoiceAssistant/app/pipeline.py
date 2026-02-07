from app.voice_graph import voice_graph

# Main Voice pipeline | Makes the graph callable
def run_voice_pipeline(audio_path: str) -> dict:
    """
    Runs full voice → voice pipeline.

    Flow:
    audio → STT → LLM → TTS → output audio

    Returns:
        dict containing transcript, llm response and output audio path
    """

    result = voice_graph.invoke({
        "audio_path": audio_path
    })

    return {
        "transcript": result.get("transcript"),
        "llm_response": result.get("llm_response"),
        "output_audio": result.get("output_audio"),
    }

# Sample test
if __name__ == "__main__":
    test_audio = "audio/audio_IN/stt_test.wav"

    output = run_voice_pipeline(test_audio)

    print("\n--- PIPELINE RESULT ---")
    print("Transcript:", output["transcript"])
    print("LLM:", output["llm_response"])
    print("Output Audio:", output["output_audio"])
