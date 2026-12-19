"""Cross-platform podcast transcription and speaker voiceprint worker for WildString."""

from __future__ import annotations

__version__ = "0.1.3"
PROTOCOL_VERSION = 1
DEFAULT_TRANSCRIPTION_MODEL = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
DEFAULT_VOICEPRINT_BACKEND = "campplus-onnx"

DEFAULT_CAMPPLUS_MODEL_FILE = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
DEFAULT_CAMPPLUS_URL = (
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/"
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
CAMPPLUS_EMBEDDING_MODEL_ID = "campplus-zh-cn-192"

DEFAULT_WESPEAKER_LM_MODEL_FILE = "wespeaker_zh_cnceleb_resnet34_LM.onnx"
DEFAULT_WESPEAKER_LM_URL = (
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/"
    "wespeaker_zh_cnceleb_resnet34_LM.onnx"
)
WESPEAKER_LM_EMBEDDING_MODEL_ID = "wespeaker-zh-resnet34-lm-256"

DEFAULT_ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_EMBEDDING_MODEL_ID = "ecapa-voxceleb-192"
EMBEDDING_MODEL_ID = CAMPPLUS_EMBEDDING_MODEL_ID

__all__ = [
    "CAMPPLUS_EMBEDDING_MODEL_ID",
    "DEFAULT_CAMPPLUS_MODEL_FILE",
    "DEFAULT_CAMPPLUS_URL",
    "DEFAULT_ECAPA_SOURCE",
    "DEFAULT_TRANSCRIPTION_MODEL",
    "DEFAULT_VOICEPRINT_BACKEND",
    "DEFAULT_WESPEAKER_LM_MODEL_FILE",
    "DEFAULT_WESPEAKER_LM_URL",
    "ECAPA_EMBEDDING_MODEL_ID",
    "EMBEDDING_MODEL_ID",
    "PROTOCOL_VERSION",
    "WESPEAKER_LM_EMBEDDING_MODEL_ID",
    "__version__",
]
