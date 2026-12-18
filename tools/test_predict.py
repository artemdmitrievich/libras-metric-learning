import csv
import sys

import numpy as np

from predict import FRAME_SIZE, ROOT, LibrasModel


def read_gesture(gesture_id=None):
    records = []

    with (ROOT / "data" / "ufop.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            if not row:
                continue

            if gesture_id is None:
                gesture_id = row[2]

            if row[2] == gesture_id:
                records.append(row)

    if not records:
        raise ValueError(f"Жест не найден: {gesture_id}")

    records.sort(key=lambda row: int(row[5]))

    first_frame = int(records[0][5])
    last_frame = int(records[-1][5])
    frames = np.full((last_frame - first_frame + 1, FRAME_SIZE), np.nan)

    for row in records:
        frame_id = int(row[5]) - first_frame

        frames[frame_id] = [
            float(value) if value.strip() else np.nan
            for value in row[6:]
        ]

    return gesture_id, records[0][1], frames


def main():
    gesture_id = sys.argv[1] if len(sys.argv) > 1 else None
    gesture_id, actual, frames = read_gesture(gesture_id)

    print("Идентификатор жеста:", gesture_id)
    print("Количество кадров:", len(frames))
    print("Настоящий класс:", actual)

    with LibrasModel() as model:
        predicted = model.predict(frames)

    print("Предсказанный класс:", predicted)
    print("Результат:", "Верно" if predicted == actual else "Неверно")


if __name__ == "__main__":
    main()