"""All tunable settings in one place, overridable via environment variables."""
import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline dry-run for plumbing tests

TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.66"))  # calibrated: in-scope >= 0.71, out-of-scope <= 0.62
# a question this close to a diagram's description is on-topic even if no text chunk passes MIN_SIM;
# the diagram description is then added to the context. Calibrated: out-of-scope <= 0.58, sitar/drum 0.80
DIAGRAM_GATE = float(os.getenv("DIAGRAM_GATE", "0.75"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.72"))  # calibrated: right image >= 0.82, no-image <= 0.67
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))

DATA_DIR = os.getenv("DATA_DIR", "data")
IMAGES_JSON = os.getenv("IMAGES_JSON", "data/images.json")
IMAGES_DIR = os.getenv("IMAGES_DIR", "static/images")
