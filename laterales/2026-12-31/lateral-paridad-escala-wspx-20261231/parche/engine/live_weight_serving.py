"""Serving en vivo y edición por trozos de tensores grandes.

Miniatura CPU de la escala tipo wspx/vLLM: editar una rebanada de
un tensor grande en disco por trozos (memoria acotada, mmap) y
servir peticiones con swap atómico de versión: cada petición ve
una sola versión, nunca una mezcla; rollback byte-exacto.
Reimplementación propia, sin código de terceros.
"""
import hashlib
import os
import threading

import numpy as np


def stream_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def edit_slice_chunked(path, shape, row0, row1, delta_fn, chunk_rows=64):
    """Suma delta_fn(bloque, fila_inicial) a las filas [row0, row1)
    de un tensor float32 en disco, por trozos vía mmap. No carga
    el tensor entero. Devuelve filas editadas."""
    mm = np.memmap(path, dtype=np.float32, mode="r+", shape=shape)
    try:
        for r in range(row0, row1, chunk_rows):
            end = min(r + chunk_rows, row1)
            block = np.array(mm[r:end], dtype=np.float64)
            mm[r:end] = (block + delta_fn(block, r)).astype(np.float32)
        mm.flush()
    finally:
        del mm
    return row1 - row0


class LiveWeights:
    """Versiones de pesos con swap atómico y rollback."""

    def __init__(self, weights):
        self._lock = threading.Lock()
        self._versions = {0: np.array(weights, dtype=np.float64)}
        self._current = 0
        self._next = 1

    def current_version(self):
        with self._lock:
            return self._current

    def swap(self, weights):
        with self._lock:
            v = self._next
            self._next += 1
            self._versions[v] = np.array(weights, dtype=np.float64)
            self._current = v
            return v

    def rollback(self, version):
        with self._lock:
            if version not in self._versions:
                raise KeyError(version)
            self._current = version
            return version

    def request(self, x):
        """Una petición captura la versión una sola vez: el
        resultado y la versión declarada siempre coinciden."""
        with self._lock:
            v = self._current
            w = self._versions[v]
        y = float(np.dot(w, np.asarray(x, dtype=np.float64)))
        return v, y

    def version_sha(self, version):
        with self._lock:
            w = self._versions[version]
        return hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest()


def atomic_replace(src, dst):
    os.replace(src, dst)
