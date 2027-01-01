"""Offline ebook narration with Zyphra's ZONOS3-Mini GGUF command line runtime."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Protocol, runtime_checkable

import httpx
import numpy as np
import soundfile as sf

from wildstring_transcribe.runtime import default_cache_dir
from wildstring_transcribe.schemas import JobCancelledError

DEFAULT_TTS_MODEL = "Zyphra/ZONOS3-Mini"
_HF_REVISION = "8843977b1f3340c2bd8d7082692809ad5189e33c"
_BACKBONE = "backbone-ptq.gguf"
_DECODER = "zac-keep2.gguf"
_SAMPLE_RATE = 44100
_AUDIO_LIMIT = 16 << 20

# Official 192-dimensional speaker embeddings, relative to gguf/voices/.
VOICE_PRESETS = {
    "warm_narrator": "Mandarin Chinese/Haoran_zh-energetic_M_1.embedding.npy",
    "calm_narrator": "English/Rupert_en-British_M_1.embedding.npy",
    "bright_narrator": "Mandarin Chinese/Meilin_zh-energetic_F_1.embedding.npy",
    "deep_narrator": "English/Wyatt_en-American_M_1.embedding.npy",
    "gentle_storyteller": "English/Savannah_en-American_F_1.embedding.npy",
    "lively_storyteller": "English/Jett_en-energetic_M_1.embedding.npy",
    "clear_reader": "English/Imogen_en-British_F_1.embedding.npy",
    "soft_reader": "English/Willow_en-asrm_F_1.embedding.npy",
}


class EbookAudioTooLarge(ValueError):
    """The server rejects audio larger than 16 MiB after Base64 decoding."""


@dataclass(frozen=True, slots=True)
class TtsAudioOutput:
    format: str
    duration_ms: int
    audio: bytes

    def __post_init__(self) -> None:
        data = self.audio
        if len(data) > _AUDIO_LIMIT:
            raise EbookAudioTooLarge("Ebook audio exceeds 16 MiB")
        if type(self.duration_ms) is not int or self.duration_ms <= 0:
            raise ValueError("Ebook audio duration must be a positive integer in milliseconds")
        if self.format == "wav":
            if len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
                return
        elif self.format in ("opus", "ogg"):
            if len(data) >= 28 and data.startswith(b"OggS\x00") and data[26]:
                # The segment count determines the length of the first page's lacing table.
                if data.startswith(b"OpusHead", 27 + data[26]):
                    return
        raise ValueError("Expected an Ogg Opus or RIFF WAVE ebook recording")


@runtime_checkable
class EbookTtsBackend(Protocol):
    tts_model_id: str

    def synthesize(self, text: str, voice_id: str) -> TtsAudioOutput:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError


_SENTENCE = re.compile(r"""(?:[。！？!?；;\n]+|\.(?=\s|["'”’]))["'”’」』）)]*""")
_PAUSE = re.compile(r"[，,、：:\s]+|—+|…+")


def _split_text(text: str, limit: int = 180) -> Iterator[str]:
    """Pack whole sentences, then prefer natural pauses within oversized sentences."""
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            if limit > 1 and text[end - 1 : end + 1] in ("——", "……"):
                end -= 1
            for pattern in (_SENTENCE, _PAUSE):
                cuts = [m.end() for m in pattern.finditer(text, start, end) if m.start() > start]
                if cuts:
                    end = cuts[-1]
                    break
        if chunk := text[start:end].strip():
            yield chunk
        start = end


class Zonos3Backend:
    """Load the CLI's two GGUF files and a saved speaker prompt on demand."""

    def __init__(
        self,
        model: str = DEFAULT_TTS_MODEL,
        *,
        cli: str = "zonos3-cli",
        model_path: str | None = None,
        device: str = "auto",
    ):
        self.tts_model_id = model
        self.cli = cli
        self.cancel_event: Event | None = None
        if device not in ("auto", "cpu", "gpu", "cuda", "cuda:0", "mps"):
            raise ValueError("ZONOS3 device must be auto, cpu or gpu")
        self.device_args = [] if device == "auto" else ["--cpu" if device == "cpu" else "--gpu"]
        source = model_path or f"hf://{model}"
        self.base_url: str | None = None
        if "://" not in source:
            directory = Path(source).expanduser()
            self.directory = directory / "gguf" if (directory / "gguf").is_dir() else directory
        else:
            hub, repo = source.split("://", 1)
            if hub not in ("hf", "modelscope") or not re.fullmatch(
                r"[\w-][\w.-]*(?:/[\w-][\w.-]*)?", repo
            ):
                raise ValueError(
                    "Expected a local directory, hf://org/repo or modelscope://org/repo"
                )
            self.directory = default_cache_dir() / "zonos3" / hub / repo / "gguf"
            if hub == "modelscope":
                self.base_url = f"https://modelscope.cn/models/{repo}/resolve/master/gguf"
            else:
                revision = _HF_REVISION if repo == DEFAULT_TTS_MODEL else "main"
                self.base_url = f"https://huggingface.co/{repo}/resolve/{revision}/gguf"

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise JobCancelledError("Ebook narration cancelled")

    def _asset(self, name: str) -> Path:
        path = self.directory / name
        if path.is_file():
            return path
        if self.base_url is None:
            raise FileNotFoundError(f"Missing local ZONOS3 file: {name}")
        self._check_cancelled()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        try:
            with httpx.stream(
                "GET", f"{self.base_url}/{name}", follow_redirects=True, timeout=120
            ) as response:
                response.raise_for_status()
                with part.open("wb") as out:
                    for chunk in response.iter_bytes(1024 * 1024):
                        self._check_cancelled()
                        out.write(chunk)
            with part.open("rb") as downloaded:
                if downloaded.read(4) != (b"GGUF" if name.endswith(".gguf") else b"\x93NUM"):
                    raise ValueError(f"Invalid ZONOS3 download: {name}")
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
        return path

    def _speaker(self, voice_id: str) -> str:
        preset = VOICE_PRESETS[voice_id]
        path = self.directory / "voices" / f"{voice_id}.npy"
        if not path.is_file():
            path = self._asset(f"voices/{preset}")
        data = path.read_bytes()
        if len(data) != 896:
            raise ValueError("Expected an 896-byte ZONOS3 speaker embedding")
        vector = np.load(io.BytesIO(data), allow_pickle=False)
        if vector.shape != (192,) or vector.dtype != "<f4" or not np.isfinite(vector).all():
            raise ValueError("Expected a finite float32[192] ZONOS3 speaker embedding")
        # GenerateRequest takes the complete .npy file, including its 128-byte header.
        return base64.b64encode(data).decode("ascii")

    def _run(self, command: list[str]) -> int:
        self._check_cancelled()
        with subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ) as proc:
            if self.cancel_event is None:
                return proc.wait()
            while proc.poll() is None:
                if self.cancel_event.wait(0.1):
                    proc.kill()
                    raise JobCancelledError("Ebook narration cancelled")
            return proc.returncode

    def synthesize(self, text: str, voice_id: str) -> TtsAudioOutput:
        self._check_cancelled()
        speaker = self._speaker(voice_id)
        command = [self.cli, str(self._asset(_BACKBONE)), *self.device_args]
        options = ["--zac", str(self._asset(_DECODER)), "--max", "1500", "--seed", "1"]
        with tempfile.TemporaryDirectory(prefix="zonos3-") as workdir:
            root = Path(workdir)
            request, prompt, part = root / "request.json", root / "ids.npy", root / "part.wav"
            prepare = [*command, "--request", str(request), "--build-prompt", str(prompt)]
            render = [*command, "--generate", str(prompt), str(part), *options]
            wav = root / "joined.wav"
            with sf.SoundFile(wav, "w", _SAMPLE_RATE, 1, subtype="PCM_16") as output:
                for chunk in _split_text(text):
                    self._check_cancelled()
                    # The CLI's --tts mode echoes text and exposes it in the process list.
                    # --generate reads both the prompt IDs and the generated .cond.json.
                    body = {
                        "text": chunk,
                        "language": "cmn" if re.search(r"[\u3400-\u9fff]", chunk) else "en_us",
                        "speaker_mode": "embedding",
                        "speaker_embedding_base64": speaker,
                        # Unknown condition buckets can make short lines repeat for seconds.
                        "condition_values": {"speaking_rate": 14, "loudness": -18, "fmax": 18000},
                    }
                    request.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
                    if self._run(prepare):
                        raise RuntimeError("ZONOS3 prompt generation failed")
                    if self._run(render):
                        raise RuntimeError("ZONOS3 speech generation failed")
                    samples, rate = sf.read(part, dtype="float32")
                    part.unlink()
                    if rate != _SAMPLE_RATE or samples.ndim != 1 or not samples.size:
                        raise ValueError("Expected nonempty 44.1 kHz mono audio from ZONOS3")
                    # Fade 5 ms at each edge and leave a brief breath between prompts.
                    fade = np.linspace(0, 1, min(rate // 200, samples.size // 2), dtype=np.float32)
                    if fade.size:
                        samples[: fade.size] *= fade
                        samples[-fade.size :] *= fade[::-1]
                    if output.frames:
                        output.write(np.zeros(rate // 10, dtype=np.float32))
                    output.write(samples)
                duration_ms = round(output.frames * 1000 / _SAMPLE_RATE)
            ffmpeg = shutil.which("ffmpeg")
            audio = wav
            if ffmpeg:
                opus = root / "audio.opus"
                encode = ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg", str(opus)]
                if not self._run([ffmpeg, "-nostdin", "-v", "error", "-i", str(wav), *encode]):
                    audio = opus
            with audio.open("rb") as stream:
                return TtsAudioOutput(audio.suffix[1:], duration_ms, stream.read(_AUDIO_LIMIT + 1))

    def unload(self) -> None:
        """Each CLI process releases its model and device resources on exit."""
