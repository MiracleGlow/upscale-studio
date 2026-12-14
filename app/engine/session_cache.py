"""Thread-safe LRU cache for ONNX Runtime InferenceSession instances."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort

from app.config import settings


@dataclass(frozen=True)
class SessionInfo:
    session: ort.InferenceSession
    input_name: str
    input_dtype: np.dtype
    providers: Tuple[str, ...]


def select_providers(device_pref: str) -> List[str]:
    available = ort.get_available_providers()
    pref = (device_pref or "auto").lower()

    if pref == "cpu":
        return ["CPUExecutionProvider"]
    if pref == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
    if pref == "dml":
        return ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in available else ["CPUExecutionProvider"]

    # auto: prefer CUDA, then DirectML, else CPU
    providers: List[str] = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    elif "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _build_session_options(threads: int) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    return opts


def _resolve_input_dtype(type_str: str) -> np.dtype:
    if "float16" in (type_str or "").lower():
        return np.dtype(np.float16)
    return np.dtype(np.float32)


class SessionLRUCache:
    """Bounded LRU cache of ONNX InferenceSessions to cap VPS RAM usage."""

    def __init__(self, max_items: int) -> None:
        self._max_items = max(1, max_items)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, SessionInfo] = OrderedDict()

    def get(self, model_path: Path) -> SessionInfo:
        key = str(model_path.resolve())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        # Build session outside lock? Keep lock to prevent duplicate load of same large model
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

            providers = select_providers(settings.device)
            opts = _build_session_options(settings.threads)
            session = ort.InferenceSession(key, sess_options=opts, providers=providers)
            inp = session.get_inputs()[0]
            info = SessionInfo(
                session=session,
                input_name=inp.name,
                input_dtype=_resolve_input_dtype(inp.type),
                providers=tuple(session.get_providers()),
            )

            self._cache[key] = info
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_items:
                self._cache.popitem(last=False)
            return info

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def active_device_label(self) -> str:
        providers = select_providers(settings.device)
        if "CUDAExecutionProvider" in providers:
            return "GPU (CUDA)"
        if "DmlExecutionProvider" in providers:
            return "GPU (DirectML)"
        return "CPU"


session_cache = SessionLRUCache(max_items=settings.max_loaded_models)
