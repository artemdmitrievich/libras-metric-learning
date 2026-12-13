import csv


HAND_SIZE = 21 * 3
LEFT_HAND = 12 + 468 * 3
POSE = LEFT_HAND + HAND_SIZE
RIGHT_HAND = POSE + 33 * 3

columns = (
    list(range(6))
    + list(range(LEFT_HAND, LEFT_HAND + HAND_SIZE))
    + list(range(RIGHT_HAND, RIGHT_HAND + HAND_SIZE))
    + [POSE, POSE + 1]
    + [POSE + 11 * 3, POSE + 11 * 3 + 1]
    + [POSE + 12 * 3, POSE + 12 * 3 + 1]
)

with (
    open("data/frames.csv", encoding="utf-8", newline="") as input_file,
    open("data/ufop.csv", "w", encoding="utf-8", newline="") as output_file,
):
    reader = csv.reader(input_file)
    writer = csv.writer(output_file)

    header = next(reader)
    writer.writerow([header[i] for i in columns])

    for row in reader:
        if row[0] in ("minds", "ufop"):
            writer.writerow([row[i] for i in columns])