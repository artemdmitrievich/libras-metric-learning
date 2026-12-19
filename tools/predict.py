import ctypes
import os
import sys
from pathlib import Path

import numpy as np


ROOT = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent.parent)
FRAME_SIZE = 132

if sys.platform == "win32":
    extension = ".dll"
elif sys.platform == "darwin":
    extension = ".dylib"
else:
    extension = ".so"

lib = ctypes.CDLL(str(ROOT / "build" / f"model{extension}"))

lib.open_model.argtypes = [ctypes.c_char_p]
lib.open_model.restype = ctypes.c_void_p

lib.predict.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
]
lib.predict.restype = ctypes.c_char_p

lib.close_model.argtypes = [ctypes.c_void_p]
lib.close_model.restype = None


class LibrasModel:
    def __init__(self, path=ROOT / "build" / "model.txt"):
        self.model = lib.open_model(os.fsencode(path))

        if not self.model:
            raise RuntimeError("Не удалось загрузить модель")

    def predict(self, frames):
        if not self.model:
            raise RuntimeError("Модель уже закрыта")

        frames = np.ascontiguousarray(frames, dtype=np.float64)

        if (frames.ndim != 2 or frames.shape[0] == 0
                or frames.shape[1] != FRAME_SIZE):
            raise ValueError("Ожидается непустой массив размера (T, 132)")

        result = lib.predict(
            self.model,
            frames.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            frames.shape[0],
        )

        if result is None:
            raise RuntimeError("Ошибка предсказания")

        return result.decode("utf-8")

    def close(self):
        if self.model:
            lib.close_model(self.model)
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


if __name__ == "__main__":
    with LibrasModel():
        print("Модель успешно загружена")
