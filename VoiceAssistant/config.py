from pathlib import Path

# BASE PATHS

BASE_DIR = Path(__file__).resolve().parent.parent

AUDIO_DIR = BASE_DIR / "audio"
AUDIO_INPUT_DIR = AUDIO_DIR / "audio_INPUT"
AUDIO_OUTPUT_DIR = AUDIO_DIR / "audio_OUTPUT"
TEMP_AUDIO_DIR = AUDIO_DIR / "temp"

# ensure dirs exist
for d in [AUDIO_INPUT_DIR, AUDIO_OUTPUT_DIR, TEMP_AUDIO_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# LLM CONFIG (Ollama)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

DEFAULT_MODEL = "llama3.1:8b"

# Optional model switching
FAST_MODEL = "phi3"
ULTRA_FAST_MODEL = "tinyllama"

# LLM generation tuning for voice assistant
LLM_MAX_TOKENS = 180
LLM_TEMPERATURE = 0.7

VOICE_ASSISTANT_SYSTEM_PROMPT = """
You are a real-time voice assistant.

Respond conversationally in plain speech. No lists, no markdown, no bullet points.

""".strip()

# TTS CONFIG (Kokoro)

TTS_MODEL_REPO = "hexgrad/Kokoro-82M"
TTS_LANG_CODE = "a"  # american english

TTS_VOICE = "af_sarah"
TTS_SAMPLE_RATE = 24000

# stability controls
TTS_MAX_CHARS = 700          # trim very long responses
TTS_CHUNK_SIZE = 350         # chunking for long text
TTS_ENABLE_CHUNKING = True

# STT CONFIG (Whisper / faster-whisper)

STT_MODEL_SIZE = "base"      # tiny, base, small, medium
STT_DEVICE = "cpu"           # change to "cuda" if using GPU
STT_COMPUTE_TYPE = "int8"    # int8, float16, float32

STT_SAMPLE_RATE = 16000
STT_CHANNELS = 1

# AUDIO PLAYBACK CONFIG

PLAYBACK_AUTOSTOP = True
PLAYBACK_DEVICE = None  # None = default system device

# DEBUG / DEV FLAGS

DEBUG_LOGGING = True
SHOW_LATENCY = True
PRINT_PIPELINE_STEPS = False
