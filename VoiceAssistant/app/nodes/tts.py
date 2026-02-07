import sys # noqa
import uuid
import soundfile as sf
from pathlib import Path

# allows importing kokoro repo | Main model for TTS
sys.path.append("kokoro")

from kokoro.pipeline import KPipeline  # type: ignore

# Model Config
AUDIO_DIR = Path("audio/audio_OUTPUT")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

VOICE = "af_sarah"        # voice sample # noqa
SAMPLE_RATE = 24000

# Model initialization | (done only once)
pipeline = KPipeline(
    lang_code="a",         # american english
    repo_id="hexgrad/Kokoro-82M"
)

# Main TTS block -> converts prompts to an audio file (Format: .wav, fastest)
def text_to_speech(text: str, filename: str | None = None) -> str:  # noqa
    """
    Robust local TTS using Kokoro with full edge-case protection.
    Handles generator failures, malformed text, long structured outputs,
    and internal Kokoro crashes with automatic recovery.
    """

    import numpy as np

    # ---------- sanity ----------
    if not text or not isinstance(text, str) or not text.strip():
        print("[TTS] No valid text received. Skipping speech.")
        return ""

    # ---------- filename ----------
    if not filename:
        filename = f"tts_{uuid.uuid4().hex[:8]}.wav"

    output_path = AUDIO_DIR / filename

    # ---------- text cleaner ----------
    def clean_text(t: str) -> str:
        """
        Ultra-simple stable cleaner for Kokoro.
        Uses only deterministic replaces.
        """

        if not t:
            return ""

        # remove markdown bold
        t = t.replace("**", "")

        # semantic replacements first
        t = t.replace("C++", "C plus plus")
        t = t.replace("Disney+", "Disney Plus")

        # generic symbols
        t = t.replace("+", " plus ")

        return t.strip()

    def split_text(text, max_len=350):
        sentences = text.split(". ")
        chunks = []
        current = ""

        for s in sentences:
            if len(current) + len(s) < max_len:
                current += s + ". "
            else:
                chunks.append(current.strip())
                current = s + ". "

        if current:
            chunks.append(current.strip())

        return chunks

    def run_pipeline_safely(input_text: str):
        """Runs kokoro generator safely and collects audio."""
        generator = pipeline(input_text, voice=VOICE)

        chunks = []
        total = 0

        for chunk in generator:
            if not chunk or len(chunk) < 3:
                continue

            _, _, audio = chunk

            if audio is None:
                continue

            if hasattr(audio, "cpu"):
                audio = audio.cpu().numpy()

            try:
                audio = np.asarray(audio, dtype=np.float32)
            except Exception:
                continue

            if audio.size == 0:
                continue

            if len(audio.shape) > 1:
                audio = audio.reshape(-1)

            peak = float(np.max(np.abs(audio)))
            if peak > 1:
                audio = audio / peak

            chunks.append(audio)
            total += audio.size

        if not chunks or total == 0:
            return None

        return np.concatenate(chunks)

    try:
        # ---------- clean text FIRST ----------
        safe_text = clean_text(text)

        # ---------- split into safe chunks ----------
        def split_text(t, max_len=350):
            sentences = t.split(". ")
            chunks = []
            current = ""

            for s in sentences:
                if len(current) + len(s) < max_len:
                    current += s + ". "
                else:
                    chunks.append(current.strip())
                    current = s + ". "

            if current:
                chunks.append(current.strip())

            return chunks

        parts = split_text(safe_text)

        all_audio = []

        # ---------- synthesize chunk by chunk ----------
        for part in parts:
            audio_chunk = run_pipeline_safely(part)

            if audio_chunk is None or audio_chunk.size == 0:
                print("[TTS] Skipped empty chunk")
                continue

            all_audio.append(audio_chunk)

        if not all_audio:
            print("[TTS] No audio generated.")
            return ""

        # ---------- merge audio ----------
        final_audio = np.concatenate(all_audio)

        # ---------- write wav ----------
        sf.write(
            output_path,
            final_audio,
            SAMPLE_RATE,
            subtype="PCM_16"
        )

        return str(output_path)

    except Exception as e:
        print(f"[TTS] Fatal synthesis failure: {e}")
        return ""

# Sample test
if __name__ == "__main__":
    sample = "Hello. Voice module is working+ correctly."
    path = text_to_speech(sample)
    print("saved:", path)
