"""Камера/видео -> MediaPipe Holistic -> C-библиотека Libras -> русский перевод."""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from predict import FRAME_SIZE, ROOT, LibrasModel

DEFAULT_MODEL = ROOT / "build" / "model.txt"
HAND = [f"hand_{h}_{p}_{a}" for h in range(2) for p in range(21) for a in "xyz"]
POSE = [f"pose_{p}_{a}" for p in (0, 11, 12) for a in "xy"]

# Ориентировочные переводы из ufop_labels_notes.md (таблица статьи + загрузчик UFOP).
# Метки 20 нет: после 19 идут 21..57. По исходным RGB-видео не проверено.
_WORDS = [
    "Год 1", "Год 2", "Год 3", "День 1", "День 2", "День 3", "Неделя 1", "Неделя",
    "Вчера", "Позавчера", "Безопасный / в безопасности", "Физиотерапия", "Идея",
    "Штамп / ставить печать", "Записывать / запись", "Усилие", "Защищать",
    "Физкультура", "Бодибилдинг", "Битва / сражение", "Закрывать",
    "Напортачить / испортить", "Велосипед", "Скользить / поскользнуться", "Всегда",
    "Строить", "Клевета", "Работать / работа", "Телевизор / телевидение",
    "Любовь / любить", "Учиться / узнавать", "Анализировать", "Говорить", "Петух",
    "Курица", "Взаимодействовать", "Обмениваться", "Сильный ветер", "Слабый ветер",
    "Сильный дождь", "Слабый дождь", "Бежать быстро", "Бежать медленно",
    "Быть очень осторожным / очень заботиться", "Быть немного осторожным / немного заботиться",
    "Худой / тонкий", "Толстый", "Сильный", "Слабый", "Прибывать", "Побеждать",
    "Проигрыш / потеря", "Открывать", "Ничего", "Никто", "Нет / отрицание",
]
LABELS_RU = dict(zip([f"ufop::{i}" for i in [*range(1, 20), *range(21, 58)]], _WORDS))


WINDOW_NAME = "UFOP: SPACE record / Q quit (translation in terminal)"


def open_camera(cv2, index, backend="auto"):
    """Проверяет не только открытие устройства, но и получение первого кадра."""
    backends = {"default": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    choices = ([cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY])
    if backend != "auto":
        choices = [backends[backend]]
    print(f"Открываю камеру {index}...", flush=True)
    for api in choices:
        capture = cv2.VideoCapture(index, api)
        if capture.isOpened():
            for _ in range(3):
                ok, image = capture.read()
                if ok and image is not None and image.size:
                    print("Камера открыта. Запускаю MediaPipe...", flush=True)
                    return capture, image
        capture.release()
    raise SystemExit(
        "Камера не выдаёт кадры. Останови прошлый запуск через Ctrl+C в его терминале, "
        "закрой другие приложения с камерой и запусти camera.py снова. "
        "Если камер несколько, попробуй --camera 1."
    )


def window_closed(cv2):
    """После крестика OpenCV может вернуть -1 или сообщить, что окна уже нет."""
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def coordinates(result, swap_hands=False):
    """Тот же порядок 132 координат, что в ufop.csv; пропуски остаются NaN."""
    row = np.full(FRAME_SIZE, np.nan, dtype=np.float64)
    hands = [result.left_hand_landmarks, result.right_hand_landmarks]
    if swap_hands:
        hands.reverse()
    for h, hand in enumerate(hands):
        if hand is not None:
            row[h*63:(h+1)*63] = [getattr(p, axis) for p in hand.landmark for axis in "xyz"]
    if result.pose_landmarks is not None:
        for i, index in enumerate((0, 11, 12)):
            point = result.pose_landmarks.landmark[index]
            if point.visibility >= .5:
                row[126+2*i:128+2*i] = [point.x, point.y]
    return row


def save_csv(path, frames, rows):
    """Сохраняет исходные точки и время записи для дальнейшей проверки."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["sample_id", "frame_id", *HAND, *POSE])
        # Номера здесь могут быть дробными из-за приведения к reference_fps.
        # Перенумерация не нужна: сохраняем относительное время в единицах кадров.
        for frame, row in zip(frames, rows):
            writer.writerow(["video", f"{frame:.9f}", *[float(x) if np.isfinite(x) else "" for x in row]])


def prepare_points(frames, rows):
    """Переносит измерения на целочисленную временную сетку C API."""
    frames = np.asarray(frames, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.float64)

    if (frames.ndim != 1 or len(frames) < 2
            or rows.shape != (len(frames), FRAME_SIZE)
            or not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0)):
        raise ValueError("Нужны минимум два кадра с возрастающим временем")

    # C задаёт frame_id = 0, 1, 2, ... . Сохраняем пропуски как NaN,
    # а при нескольких измерениях в одном кадре берём ближайшее по времени.
    relative = frames - frames[0]
    indices = np.rint(relative).astype(np.int64)
    points = np.full((indices[-1] + 1, FRAME_SIZE), np.nan, dtype=np.float64)
    errors = np.full(len(points), np.inf)

    for i, index in enumerate(indices):
        error = abs(relative[i] - index)
        if error < errors[index]:
            points[index] = rows[i]
            errors[index] = error

    # Не отправляем в классификатор жест, в котором не видно рук.
    hands = points[:, :126].reshape(-1, 2, 21, 3)
    nose = points[:, 126:128]
    palm = np.linalg.norm(hands[:, :, 9, :2] - hands[:, :, 0, :2], axis=2)
    valid = np.isfinite(hands).all(axis=(2, 3)) & (palm > 1e-6)
    valid &= np.isfinite(nose).all(axis=1)[:, None]

    if np.count_nonzero(valid.any(axis=1)) < 2:
        raise ValueError("Не видно кистей или носа: покажи руки и лицо целиком")

    return points


def recognize(model, frames, rows):
    """Предсказывает один жест; функцию можно использовать и из GUI."""
    points = prepare_points(frames, rows)
    class_id = model.predict(points)
    return class_id, LABELS_RU.get(class_id, class_id)


def finish(model, frames, rows, output):
    if output is not None:
        save_csv(output, frames, rows)
        print(f"Точки сохранены: {output}", flush=True)

    try:
        class_id, label = recognize(model, frames, rows)
    except (ValueError, RuntimeError) as error:
        print(f"Жест не распознан: {error}", flush=True)
        return "No usable gesture"

    print(f"{label} [{class_id}]", flush=True)
    return class_id


def run(args):
    # Предсказание из predict.py работает без установки CV-зависимостей.
    try:
        import cv2
        import mediapipe as mp
    except ImportError as error:
        raise SystemExit("Установи зависимости: python -m pip install -r requirements_cv.txt") from error
    if not hasattr(mp, "solutions"):
        raise SystemExit("Нужен MediaPipe Holistic: используй Python 3.12 и requirements_cv.txt")
    with LibrasModel(args.model) as model:
        run_capture(args, model, cv2, mp)


def run_capture(args, model, cv2, mp):
    first_frame = None
    if args.video:
        capture = cv2.VideoCapture(str(args.video))
    else:
        capture, first_frame = open_camera(cv2, args.camera, args.backend)
    if not capture.isOpened():
        capture.release()
        raise SystemExit("Не удалось открыть видео или камеру")
    drawing, holistic = mp.solutions.drawing_utils, mp.solutions.holistic
    fps = capture.get(cv2.CAP_PROP_FPS)
    if args.video and (not np.isfinite(fps) or fps <= 0):
        capture.release()
        raise SystemExit("В видео не указан FPS; перекодируй его с постоянной частотой кадров")
    frames, rows = [], []
    recording = bool(args.video)
    begin = 0.
    clock = perf_counter()
    frame_index = 0
    last_text = "SPACE: record gesture | Q: quit"
    last_video_ms = -1.
    cancelled = False
    window_created = False
    print("Один фрагмент = один жест. Выводится ближайший из 56 известных классов.", flush=True)
    if not args.video:
        print("Покажи лицо, плечи и кисти. SPACE — начать/закончить, Q — выход.", flush=True)
    try:
        with holistic.Holistic(model_complexity=1, smooth_landmarks=True,
                               min_detection_confidence=.5, min_tracking_confidence=.5) as detector:
            while True:
                if window_created and window_closed(cv2):
                    cancelled = True
                    break
                if first_frame is not None:
                    ok, image = True, first_frame
                    first_frame = None
                else:
                    ok, image = capture.read()
                if not ok:
                    if not args.video:
                        raise RuntimeError("Камера перестала выдавать кадры. Запусти программу заново.")
                    break
                if args.video:
                    milliseconds = capture.get(cv2.CAP_PROP_POS_MSEC)
                    # Некоторые декодеры не возвращают временные метки: тогда используем FPS.
                    if not np.isfinite(milliseconds) or milliseconds <= last_video_ms:
                        milliseconds = frame_index*1000./fps
                    last_video_ms = milliseconds
                    timestamp = milliseconds/1000.
                    frame_index += 1
                    if timestamp < args.start:
                        continue
                    if args.duration is not None and timestamp >= args.start+args.duration:
                        break
                    begin = args.start
                else:
                    timestamp = perf_counter()-clock
                if args.mirror_input:
                    image = cv2.flip(image, 1)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = detector.process(rgb)
                row = coordinates(result, args.swap_hands)
                if recording:
                    frames.append((timestamp-begin)*args.reference_fps)
                    rows.append(row)
                    if not args.video and timestamp-begin >= args.seconds:
                        last_text = finish(model, frames, rows, args.save_csv)
                        recording = False
                        frames, rows = [], []
                if not args.no_preview:
                    # Не создаём окно заново, если крестик нажат во время обработки кадра.
                    if window_created and window_closed(cv2):
                        cancelled = True
                        break
                    for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
                        drawing.draw_landmarks(image, hand, holistic.HAND_CONNECTIONS)
                    drawing.draw_landmarks(image, result.pose_landmarks, holistic.POSE_CONNECTIONS)
                    status = f"REC {timestamp-begin:.1f}s" if recording else last_text
                    cv2.putText(image, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .65,
                                (0, 0, 255) if recording else (0, 255, 0), 2)
                    cv2.imshow(WINDOW_NAME, image)
                    window_created = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27) or window_closed(cv2):
                        cancelled = True
                        break
                    if key == ord(" ") and not args.video:
                        if recording:
                            last_text = finish(model, frames, rows, args.save_csv)
                            recording = False
                            frames, rows = [], []
                        else:
                            frames, rows = [], []
                            begin = timestamp
                            recording = True
                            print("Запись жеста...", flush=True)
        if args.video and not cancelled:
            if not rows:
                raise ValueError("В выбранном фрагменте видео нет кадров")
            finish(model, frames, rows, args.save_csv)
        elif recording and not cancelled and rows:
            finish(model, frames, rows, args.save_csv)
    finally:
        capture.release()
        if not args.no_preview:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        if not args.video:
            print("Камера освобождена. Программу можно запустить снова.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--video", type=Path, help="Видеофайл с одним жестом; иначе камера")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("auto", "default", "dshow", "msmf"), default="auto",
                        help="Способ захвата камеры; auto в Windows пробует DirectShow, затем MSMF")
    parser.add_argument("--seconds", type=float, default=3., help="Автостоп записи камеры через N секунд")
    parser.add_argument("--start", type=float, default=0., help="Начало жеста в видео, секунды")
    parser.add_argument("--duration", type=float, help="Длина жеста в видео, секунды")
    parser.add_argument("--reference-fps", type=float, default=30.,
                        help="Частота целочисленной временной сетки C (по умолчанию 30 FPS)")
    parser.add_argument("--swap-hands", action="store_true", help="Поменять местами слоты hand_0 и hand_1")
    parser.add_argument("--mirror-input", action="store_true", help="Отразить исходное зеркальное видео")
    parser.add_argument("--no-preview", action="store_true", help="Обработка файла без окна")
    parser.add_argument("--save-csv", type=Path, help="Сохранить точки последнего жеста")
    args = parser.parse_args()
    if (not all(np.isfinite(v) for v in (args.seconds, args.start, args.reference_fps))
            or args.seconds <= 0 or args.start < 0 or args.reference_fps <= 0
            or (args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0))):
        parser.error("Длительности и FPS должны быть положительными, начало — неотрицательным")
    if args.no_preview and not args.video:
        parser.error("--no-preview используется только с --video")
    run(args)


if __name__ == "__main__":
    main()
