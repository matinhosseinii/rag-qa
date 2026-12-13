"""Local Bina 0.4 Microscopy ONNX adapter, initialized only inside the OCR child.

The configured directory is trusted executable code as well as model data.
No optional native libraries are imported until extract() is called.
"""
from __future__ import annotations

import builtins
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

from rag.parsing.exceptions import OversizedDocumentError, ParserMemoryLimitError
from rag.parsing.ocr import OCRFailedError, OCRImage, OCRUnavailable

_ASSETS = ("microscopy.py", "bina_rtl.py", "vocab.json", "reader.onnx",
           "det_main.onnx", "det_print.onnx")


def _validate_assets(directory: Path | None) -> Path:
    try:
        if directory is None or not directory.is_absolute() or not directory.is_dir():
            raise OCRUnavailable()
        for name in _ASSETS:
            asset = directory / name
            if not asset.is_file():
                raise OCRUnavailable()
            with asset.open("rb") as stream:
                prefix = stream.read(256)
            if not prefix.strip() or b"git-lfs.github.com/spec/" in prefix:
                raise OCRUnavailable()
        vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        chars = vocab["chars"]
        if not isinstance(chars, (str, list)) or not chars or not all(
                isinstance(c, str) and bool(c) for c in chars):
            raise OCRUnavailable()
        return directory
    except (OSError, ValueError, KeyError, TypeError):
        raise OCRUnavailable() from None


def _load_source(name: str, path: Path, *, local_import=None) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise OCRUnavailable()
    module = importlib.util.module_from_spec(spec)
    if local_import is not None:
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=local_import)
    spec.loader.exec_module(module)
    return module


def _load_microscopy(directory: Path):
    """Load the official module without global sys.path/sys.modules changes.

    Upstream inserts ROOT into sys.path for its absolute bina_rtl import. A
    module-local import scope gives it a private sys.path copy and the exact
    sibling helper. Other dependency imports keep normal Python semantics.
    Torch is intentionally absent in this CPU-only scope, even if installed.
    """
    rtl = _load_source("_rag_bina_rtl", directory / "bina_rtl.py")
    local_sys = SimpleNamespace(**{**vars(sys), "path": list(sys.path)})

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0:
            if name == "sys":
                return local_sys
            if name == "bina_rtl":
                return rtl
            if name == "torch" or name.startswith("torch."):
                raise ImportError("Torch is not used by the CPU ONNX adapter")
        return builtins.__import__(name, globals, locals, fromlist, level)

    module = _load_source("_rag_bina_microscopy", directory / "microscopy.py",
                          local_import=local_import)
    # The real module derives ROOT from __file__; make that contract explicit.
    module.ROOT = directory
    return module.Microscopy


@dataclass(frozen=True, slots=True)
class BinaOCRProvider:
    model_dir: Path | None = None
    cpu_threads: int = 1

    def extract(self, image: OCRImage, *, languages: tuple[str, ...],
                timeout_seconds: float, max_pixels: int) -> str:
        # The supervisor owns the deadline and kills this process on expiration.
        # Bina has a fixed vocabulary, rather than selectable language packs.
        if image.width <= 0 or image.height <= 0:
            raise OCRFailedError()
        if image.width * image.height > max_pixels:
            raise OversizedDocumentError("OCR pixel")
        if len(image.samples) != image.width * image.height * 3:
            raise OCRFailedError()
        if not 1 <= self.cpu_threads <= 8:
            raise OCRUnavailable()
        directory = _validate_assets(self.model_dir)
        try:
            # Set these before importing NumPy/OpenCV/ORT in this fresh child.
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS"):
                os.environ[name] = str(self.cpu_threads)
            from PIL import Image
            import cv2

            cv2.setNumThreads(self.cpu_threads)
            microscopy = _load_microscopy(directory)
            model = microscopy(device="cpu", backend="onnx", reader="reader.onnx",
                               single=False, threads=self.cpu_threads, parallel=False)
        except MemoryError:
            raise ParserMemoryLimitError() from None
        except Exception:
            # Includes absent optional dependencies, invalid ONNX, and init errors.
            raise OCRUnavailable() from None
        try:
            with Image.frombytes("RGB", (image.width, image.height), image.samples) as pil_image:
                result = model(pil_image)
            if not isinstance(result, dict) or not isinstance(result.get("text"), str):
                raise OCRFailedError()
            # No stripping, identifier repair, bidi reversal or extra normalization.
            return result["text"]
        except MemoryError:
            raise ParserMemoryLimitError() from None
        except Exception:
            raise OCRFailedError() from None
