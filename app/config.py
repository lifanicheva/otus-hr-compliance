import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
EMBEDDING = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
RERANK = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
CAPTURE = os.getenv("LANGFUSE_CAPTURE_CONTENT", "false").lower() == "true"
