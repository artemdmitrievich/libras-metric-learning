"""Просмотр исходных ключевых точек CSV. Запуск: python view_dataset.py."""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WINDOW = "Dataset skeleton player"
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6),
              (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17),
              (0, 17), (17, 18), (18, 19), (19, 20)]
COLORS = [(90, 210, 255), (255, 170, 90), (175, 190, 175)]
COLUMNS = [f"hand_{h}_{p}_{a}" for h in range(2) for p in range(21)
           for a in "xy"] + [f"pose_{p}_{a}" for p in (0, 11, 12) for a in "xy"]


def matches(value, requested):
    return requested is None or value == requested or value.split("::")[-1] == requested


def build_index(path, args):
    """Храним смещения строк: весь датасет с координатами не нужен в памяти."""
    samples = {}
    with path.open("rb") as stream:
        header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        fields = {name: i for i, name in enumerate(header)}
        required = {"dataset", "sample_id", "class_id", "signer_id", "frame_id"}
        if not required.issubset(fields):
            raise ValueError("В CSV нет обязательных колонок: " + str(required - fields.keys()))
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = next(csv.reader([line.decode("utf-8")]))
            dataset, sample, label, signer = (row[fields[k]] for k in
                                             ("dataset", "sample_id", "class_id", "signer_id"))
            if not (matches(dataset, args.dataset) and matches(label, args.class_id)
                    and matches(signer, args.signer) and matches(sample, args.sample)):
                continue
            key = dataset, sample
            if key not in samples:
                samples[key] = {"id": sample, "class": label, "signer": signer, "offsets": []}
            samples[key]["offsets"].append(offset)
    if not any(name.startswith("hand_") or name.startswith("pose_") for name in header):
        raise ValueError("В CSV нет координат кистей или тела")
    return list(samples.values()), fields


def load_sample(path, sample, fields):
    rows = []
    with path.open("rb") as stream:
        for offset in sample["offsets"]:
            stream.seek(offset)
            row = next(csv.reader([stream.readline().decode("utf-8")]))
            coords = [float(row[fields[c]]) if c in fields and row[fields[c]].strip()
                      else float("nan") for c in COLUMNS]
            rows.append((float(row[fields["frame_id"]]), coords))
    rows.sort(key=lambda item: item[0])
    return np.asarray([r[1] for r in rows], dtype=np.float32).reshape(-1, 45, 2), [r[0] for r in rows]


def viewport(points):
    valid = points[np.isfinite(points).all(axis=2)]
    if len(valid) == 0:
        return np.array([0.5, 0.5]), 1.0
    low, high = valid.min(axis=0), valid.max(axis=0)
    return (low + high) / 2, max(float((high - low).max()) * 1.18, 0.12)


def render(points, frame, sample, index, total, frame_ids, view, mirror, trails):
    canvas = np.full((800, 1000, 3), (25, 28, 33), dtype=np.uint8)
    center, span = view

    def pixel(point):
        xy = (point - center) * (610 / span)
        if mirror:
            xy = xy * [-1, 1]
        return tuple(np.rint(xy + [500, 420]).astype(int))

    if trails:
        for wrist, color in zip((0, 21), COLORS):
            history = points[max(0, frame - 20):frame + 1, wrist]
            for a, b in zip(history[:-1], history[1:]):
                if np.isfinite([a, b]).all():
                    cv2.line(canvas, pixel(a), pixel(b), tuple(c // 2 for c in color), 2, cv2.LINE_AA)
    current = points[frame]
    for hand in range(2):
        for a, b in HAND_EDGES:
            a, b = a + hand * 21, b + hand * 21
            if np.isfinite(current[[a, b]]).all():
                cv2.line(canvas, pixel(current[a]), pixel(current[b]), COLORS[hand], 2, cv2.LINE_AA)
    if np.isfinite(current[[43, 44]]).all():
        cv2.line(canvas, pixel(current[43]), pixel(current[44]), COLORS[2], 3, cv2.LINE_AA)
    for i, point in enumerate(current):
        if np.isfinite(point).all():
            cv2.circle(canvas, pixel(point), 4 if i < 42 else 7,
                       COLORS[min(i // 21, 2)], -1, cv2.LINE_AA)
    lines = [f"Sample {index + 1}/{total} | {sample['id']}",
             f"Class: {sample['class']} | Signer: {sample['signer']}",
             f"Frame {frame + 1}/{len(points)} | source frame: {frame_ids[frame]:g}"]
    if not np.isfinite(current[:42]).any():
        lines.append("Hands missing in this frame")
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (20, 28 + i * 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (225, 225, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SPACE pause | A/D samples | J/L frames | R restart | Q quit", (20, 748),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, "-/+ speed | M mirror | T wrist trails | S save MP4", (20, 777),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    return canvas


def export_video(path, fps, draw, count):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1000, 800))
    if not writer.isOpened():
        raise RuntimeError(f"Не удалось создать видео {path}")
    try:
        for frame in range(count):
            writer.write(draw(frame))
    finally:
        writer.release()
    print(f"Видео сохранено: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "ufop.csv")
    parser.add_argument("--dataset", help="Например: ufop")
    parser.add_argument("--class-id", help="Например: 1 или ufop::1")
    parser.add_argument("--signer", help="Например: p01")
    parser.add_argument("--sample", help="Полный sample_id")
    parser.add_argument("--fps", type=float, default=25, help="Скорость воспроизведения, не исходный FPS")
    parser.add_argument("--index", type=int, default=1, help="Номер записи, начиная с 1")
    parser.add_argument("--export", type=Path, help="Сохранить выбранную запись в MP4 без окна")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps должен быть положительным числом")
    print("Индексирую CSV (только при запуске)...", flush=True)
    samples, fields = build_index(args.csv, args)
    if not samples:
        parser.error("Нет записей с такими фильтрами")
    if not 1 <= args.index <= len(samples):
        parser.error(f"--index должен быть от 1 до {len(samples)}")
    print(f"Найдено записей: {len(samples)}. SPACE: пауза; A/D: другая запись; Q: выход.", flush=True)
    index, frame, paused, mirror, trails = args.index - 1, 0, False, False, True
    speed = 1.0
    loaded = None
    try:
        while True:
            if loaded != index:
                points, frame_ids = load_sample(args.csv, samples[index], fields)
                view = viewport(points)
                loaded, frame = index, 0
                print(f"{samples[index]['id']} | {samples[index]['class']} | {len(points)} кадров", flush=True)
            def draw(f):
                return render(points, f, samples[index], index, len(samples), frame_ids, view, mirror, trails)
            if args.export:
                export_video(args.export, args.fps, draw, len(points))
                return
            start = time.perf_counter()
            cv2.imshow(WINDOW, draw(frame))
            delay = max(1, round(1000 / (args.fps * speed) - (time.perf_counter() - start) * 1000))
            key = cv2.waitKeyEx(delay if not paused else 30)
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("d"), ord("a")):
                index = (index + (1 if key == ord("d") else -1)) % len(samples)
            elif key in (ord("j"), ord("l")):
                paused = True
                frame = (frame + (1 if key == ord("l") else -1)) % len(points)
            elif key == ord("r"):
                frame = 0
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord("t"):
                trails = not trails
            elif key in (ord("+"), ord("="), ord("-")):
                speed = min(8.0, max(0.125, speed * (0.5 if key == ord("-") else 2)))
                print(f"Скорость: {speed:g}x", flush=True)
            elif key == ord("s"):
                name = "".join(c if c.isalnum() or c in "-_" else "_" for c in samples[index]["id"])
                export_video(ROOT / "dataset_videos" / f"{name}.mp4", args.fps * speed, draw, len(points))
            elif not paused:
                frame = (frame + 1) % len(points)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
