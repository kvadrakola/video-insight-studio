"""Hardware detection and Faster-Whisper setting recommendations."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Hardware:
    cpu_cores: int
    ram_gb: float
    gpu_name: Optional[str] = None
    vram_gb: float = 0.0
    cuda_usable: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class WhisperRecommendation:
    model: str
    device: str
    compute_type: str
    reason: str


def _nvidia_smi() -> tuple[Optional[str], float]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, 0.0
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, 0.0
    if not out:
        return None, 0.0
    name, _, mem = out.splitlines()[0].partition(",")
    try:
        return name.strip(), round(float(mem) / 1024, 1)
    except ValueError:
        return name.strip(), 0.0


def detect_hardware() -> Hardware:
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except ImportError:
        ram_gb = 0.0
    hw = Hardware(cpu_cores=os.cpu_count() or 1, ram_gb=ram_gb)
    hw.gpu_name, hw.vram_gb = _nvidia_smi()
    try:
        import ctranslate2
        hw.cuda_usable = ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        hw.cuda_usable = False
    if hw.gpu_name and not hw.cuda_usable:
        hw.notes.append("An NVIDIA GPU was found, but CTranslate2 cannot use CUDA. Install the CUDA 12 cuBLAS "
                        "and cuDNN 9 libraries (see README) to enable GPU transcription.")
    return hw


def recommend_whisper(hw: Hardware) -> WhisperRecommendation:
    """Pick the most accurate model that comfortably fits the detected hardware."""
    if hw.cuda_usable and hw.vram_gb >= 10:
        return WhisperRecommendation("large-v3", "cuda", "float16",
                                     f"{hw.vram_gb:g} GB VRAM: large-v3 in float16 gives the best accuracy.")
    if hw.cuda_usable and hw.vram_gb >= 6:
        return WhisperRecommendation("large-v3", "cuda", "int8_float16",
                                     f"{hw.vram_gb:g} GB VRAM: large-v3 with int8_float16 fits and stays accurate.")
    if hw.cuda_usable and hw.vram_gb >= 3:
        return WhisperRecommendation("medium", "cuda", "int8_float16",
                                     f"{hw.vram_gb:g} GB VRAM: medium with int8_float16.")
    if hw.cuda_usable:
        return WhisperRecommendation("small", "cuda", "int8",
                                     "Low-VRAM GPU: small in int8.")
    if hw.ram_gb >= 16 and hw.cpu_cores >= 8:
        return WhisperRecommendation("small", "cpu", "int8",
                                     f"CPU only ({hw.cpu_cores} cores, {hw.ram_gb:g} GB RAM): small in int8 balances "
                                     "speed and accuracy. Medium works but is several times slower.")
    if hw.ram_gb >= 8:
        return WhisperRecommendation("base", "cpu", "int8",
                                     f"CPU only ({hw.cpu_cores} cores, {hw.ram_gb:g} GB RAM): base in int8.")
    return WhisperRecommendation("tiny", "cpu", "int8", "Limited CPU/RAM: tiny in int8.")
