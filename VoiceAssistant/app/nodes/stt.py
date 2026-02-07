from faster_whisper import WhisperModel
from pathlib import Path

# Model config
# Kept at base for faster response time
MODEL_SIZE = "base"
# options: tiny, base, small, medium
# base = best balance speed + accuracy

DEVICE = "cpu"
COMPUTE_TYPE = "int8"
# # Change the DEVICE type to "cuda" if GPU acceleration is configured

# Model Loading | (done only once)
model = WhisperModel(
    MODEL_SIZE,
    device=DEVICE,
    compute_type=COMPUTE_TYPE
)

# Main STT block -> converts speech to text from an audio file only as of now
def speech_to_text(audio_path: str) -> str:
    """
    Convert speech → text from audio file.

    Args:
        audio_path: path to audio file

    Returns:
        transcribed text
    """

    if not Path(audio_path).exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    try:
        segments, _ = model.transcribe(
            audio_path,
            beam_size=5  # balanced accuracy vs speed
        )

        text = ""
        for segment in segments:
            text += segment.text + " "

        return text.strip()

    except Exception as e:
        print(f"[STT ERROR]: {e}")
        return ""


# Sample test
if __name__ == "__main__":
    sample_audio = "audio/audio_IN/stt_test.wav"
    result = speech_to_text(sample_audio)
    print("transcribed:", result)
