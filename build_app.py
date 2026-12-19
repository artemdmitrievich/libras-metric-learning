"""Сборка переносимой Windows-программы. Запускать в Python 3.12 x64."""
import shutil
import struct
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
APP = DIST / "Libras"
WORK = ROOT / "build" / "pyinstaller"


def main():
    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise SystemExit("Для сборки Libras.exe нужен 64-битный Python на Windows")

    for path in (ROOT / "build" / "model.dll", ROOT / "build" / "model.txt",
                 ROOT / "tools" / "app.py", ROOT / "tools" / "camera.py",
                 ROOT / "tools" / "predict.py"):
        if not path.is_file():
            raise SystemExit(f"Отсутствует файл: {path}")

    WORK.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", "Libras",
        "--contents-directory", "_internal",
        "--distpath", str(DIST), "--workpath", str(WORK),
        "--specpath", str(WORK),
        "--collect-all", "mediapipe",
        str(ROOT / "tools" / "app.py"),
    ], cwd=ROOT, check=True)

    assets = APP / "build"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("model.dll", "model.txt"):
        shutil.copy2(ROOT / "build" / name, assets / name)

    gcc = shutil.which("gcc")
    candidates = [Path(gcc).parent] if gcc else []
    candidates.append(Path(r"C:\msys64\ucrt64\bin"))
    for name in ("libgcc_s_seh-1.dll", "libwinpthread-1.dll", "libstdc++-6.dll"):
        for directory in candidates:
            source = directory / name
            if source.is_file():
                shutil.copy2(source, assets / name)
                break

    print(f"Готово: {APP / 'Libras.exe'}")
    print("Для переноса на другой ПК копируй папку Libras целиком.")
    print("Веса: dist/Libras/build/model.txt")


if __name__ == "__main__":
    main()
