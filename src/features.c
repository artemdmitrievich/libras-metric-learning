#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

#include "features.h"


Dataset *create_dataset(size_t capacity) {
    if (capacity > SIZE_MAX / sizeof(Gesture)) {
        return NULL;
    }

    Dataset *dataset = malloc(sizeof(Dataset));
    if (dataset == NULL) {
        return NULL;
    }

    Gesture *gestures = NULL;

    if (capacity > 0) {
        gestures = malloc(sizeof(Gesture) * capacity);

        if (gestures == NULL) {
            free(dataset);
            return NULL;
        }
    }

    dataset->gestures = gestures;
    dataset->size = 0;
    dataset->capacity = capacity;
    dataset->class_names = NULL;
    dataset->class_count = 0;

    return dataset;
}

int append_dataset(
    Dataset *dataset,
    const Gesture *gesture
) {
    if (dataset == NULL || gesture == NULL) {
        return -1;
    }

    size_t max_capacity = SIZE_MAX / sizeof(Gesture);

    if (dataset->size == max_capacity) {
        return -1;
    }

    Gesture copy = *gesture;

    if (dataset->size == dataset->capacity) {
        size_t new_capacity;

        if (dataset->capacity == 0) {
            new_capacity = 4;
        } else if (dataset->capacity > max_capacity / 2) {
            new_capacity = max_capacity;
        } else {
            new_capacity = dataset->capacity * 2;
        }

        Gesture *new_gestures = realloc(
            dataset->gestures,
            sizeof(Gesture) * new_capacity
        );

        if (new_gestures == NULL) {
            return -1;
        }

        dataset->gestures = new_gestures;
        dataset->capacity = new_capacity;
    }

    dataset->gestures[dataset->size] = copy;
    dataset->size++;

    return 0;
}

void free_dataset(Dataset *dataset) {
    if (dataset == NULL) {
        return;
    }

    for (size_t i = 0; i < dataset->size; i++) {
        free(dataset->gestures[i].signer_id);
        free(dataset->gestures[i].gesture_id);
        free(dataset->gestures[i].frames);
    }

    for (size_t i = 0; i < dataset->class_count; i++) {
        free(dataset->class_names[i]);
    }
    free(dataset->class_names);

    free(dataset->gestures);
    free(dataset);
}

static char *copy_string(const char *text) {
    size_t length = strlen(text) + 1;
    char *copy = malloc(length);

    if (copy != NULL) {
        memcpy(copy, text, length);
    }

    return copy;
}

static int append_frame(Gesture *gesture, const Frame *frame) {
    size_t max_capacity = SIZE_MAX / sizeof(Frame);

    if (gesture->size == max_capacity) {
        return -1;
    }

    if (gesture->size == gesture->capacity) {
        size_t new_capacity;

        if (gesture->capacity == 0) {
            new_capacity = 16;
        } else if (gesture->capacity > max_capacity / 2) {
            new_capacity = max_capacity;
        } else {
            new_capacity = gesture->capacity * 2;
        }

        Frame *new_frames = realloc(
            gesture->frames,
            new_capacity * sizeof(Frame)
        );

        if (new_frames == NULL) {
            return -1;
        }

        gesture->frames = new_frames;
        gesture->capacity = new_capacity;
    }

    gesture->frames[gesture->size++] = *frame;
    return 0;
}

static int compare_frames(const void *a, const void *b) {
    const Frame *first = a;
    const Frame *second = b;

    return (first->frame_id > second->frame_id) - (first->frame_id < second->frame_id);
}

static int compare_gestures(const void *a, const void *b) {
    const Gesture *first = a;
    const Gesture *second = b;
    return strcmp(first->gesture_id, second->gesture_id);
}

static int compare_classes(const void *a, const void *b) {
    char *const *first = a;
    char *const *second = b;
    return strcmp(*first, *second);
}

static int find_class(const Dataset *dataset, const char *name) {
    for (size_t i = 0; i < dataset->class_count; i++) {
        if (strcmp(dataset->class_names[i], name) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int read_classes(Dataset *dataset, FILE *input) {
    char line[16 * 1024];
    if (fgets(line, sizeof(line), input) == NULL) {
        return -1;
    }

    while (fgets(line, sizeof(line), input)) {
        if (line[strspn(line, " \t\r\n")] == '\0') {
            continue;
        }

        char *name = strchr(line, ',');
        if (name == NULL) {
            return -1;
        }
        name++;
        char *end = strchr(name, ',');
        if (end == NULL || end == name) {
            return -1;
        }
        *end = '\0';

        if (find_class(dataset, name) != -1) {
            continue;
        }

        size_t count = dataset->class_count;
        char **names = realloc(dataset->class_names, (count + 1) * sizeof(char *));
        if (names == NULL) {
            return -1;
        }
        dataset->class_names = names;
        names[count] = copy_string(name);
        if (names[count] == NULL) {
            return -1;
        }
        dataset->class_count++;
    }

    if (ferror(input)) {
        return -1;
    }
    if (dataset->class_count > 1) {
        qsort(dataset->class_names, dataset->class_count, sizeof(char *), compare_classes);
    }
    return 0;
}

int read_dataset(Dataset *dataset, const char *path) {
    FILE *input = fopen(path, "r");
    if (input == NULL) {
        return -1;
    }

    char line[16 * 1024];
    int result = -1;

    if (read_classes(dataset, input) != 0) {
        goto finish;
    }

    rewind(input);
    if (fgets(line, sizeof(line), input) == NULL) {
        goto finish;
    }

    while (fgets(line, sizeof(line), input)) {
        if (line[strspn(line, " \t\r\n")] == '\0') {
            continue;
        }

        line[strcspn(line, "\r\n")] = '\0';

        char *fields[6 + FRAME_SIZE];
        size_t count = 0;
        char *field = line;

        for (;;) {
            fields[count] = field;
            count++;
            char *comma = strchr(field, ',');
            if (comma == NULL) {
                break;
            }
            *comma = '\0';
            field = comma + 1;
        }

        Gesture *gesture = NULL;
        for (size_t i = 0; i < dataset->size; i++) {
            if (strcmp(dataset->gestures[i].gesture_id, fields[2]) == 0) {
                gesture = &dataset->gestures[i];
                break;
            }
        }

        if (gesture == NULL) {
            Gesture new_gesture = {0};
            new_gesture.class_id = find_class(dataset, fields[1]);
            if (new_gesture.class_id == -1) {
                goto finish;
            }
            new_gesture.gesture_id = copy_string(fields[2]);
            new_gesture.signer_id = copy_string(fields[4]);

            if (new_gesture.gesture_id == NULL ||
                new_gesture.signer_id == NULL ||
                append_dataset(dataset, &new_gesture) != 0) {
                free(new_gesture.gesture_id);
                free(new_gesture.signer_id);
                goto finish;
            }

            gesture = &dataset->gestures[dataset->size - 1];
        }

        double values[FRAME_SIZE];
        for (size_t i = 0; i < FRAME_SIZE; i++) {
            if (fields[6 + i][0] != '\0') {
                values[i] = strtod(fields[6 + i], NULL);
            } else {
                values[i] = NAN;
}
        }

        Frame frame = {0};
        frame.frame_id = atoi(fields[5]);

        Hand *hands[] = {&frame.left_hand, &frame.right_hand};
        size_t index = 0;
        for (int h = 0; h < 2; h++) {
            for (int p = 0; p < HAND_POINT_COUNT; p++) {
                hands[h]->points[p].x = values[index];
                index++;
                hands[h]->points[p].y = values[index];
                index++;
                hands[h]->points[p].z = values[index];
                index++;
            }
        }

        frame.nose = (Point2){values[126], values[127]};
        frame.left_shoulder = (Point2){values[128], values[129]};
        frame.right_shoulder = (Point2){values[130], values[131]};

        if (append_frame(gesture, &frame) != 0) {
            goto finish;
        }
    }

    if (dataset->size > 1) {
        qsort(dataset->gestures, dataset->size, sizeof(Gesture), compare_gestures);
    }

    for (size_t i = 0; i < dataset->size; i++) {
        Gesture *gesture = &dataset->gestures[i];
        qsort(gesture->frames, gesture->size, sizeof(Frame), compare_frames);
    }

    if (ferror(input)) {
        result = -1;
    } else {
        result = 0;
    }

finish:
    fclose(input);
    return result;
}

static double distance_xy(const Point2 *a, const Point2 *b) {
    double dx = a->x - b->x;
    double dy = a->y - b->y;

    return sqrt(dx * dx + dy * dy);
}

static int compare_double(const void *a, const void *b) {
    double first = *(const double *)a;
    double second = *(const double *)b;

    return (first > second) - (first < second);
}

static double get_should_dist(const Gesture *gesture)
{
    double shoulder_distances[gesture->size];
    size_t count = 0;

    for (size_t i = 0; i < gesture->size; i++) {
        const Frame *frame = &gesture->frames[i];

        double distance = distance_xy(
            &frame->left_shoulder,
            &frame->right_shoulder
        );

        if (isfinite(distance) && distance > 1e-5) {
            shoulder_distances[count++] = distance;
        }
    }

    double should_dist = 1.0;

    if (count > 0) {
        qsort(
            shoulder_distances,
            count,
            sizeof(double),
            compare_double
        );

        if (count % 2 == 0) {
            should_dist = (
                shoulder_distances[count / 2 - 1]
                + shoulder_distances[count / 2]
            ) / 2.0;
        } else {
            should_dist = shoulder_distances[count / 2];
        }
    }

    return should_dist;
}

static size_t prepare_hand(
    const Gesture *gesture,
    int i,
    double should_dist,
    int *observed_frames,
    double values[][62]
)
{
    size_t observed_count = 0;

    for (size_t j = 0; j < gesture->size; j++) {
        Frame frame = gesture->frames[j];

        Hand hand;
        if (i == 0) {
            hand = frame.left_hand;
        } else {
            hand = frame.right_hand;
        }

        Point2 nose = frame.nose;
        int valid = isfinite(nose.x) && isfinite(nose.y);

        for (int k = 0; k < HAND_POINT_COUNT; k++) {
            Point3 point = hand.points[k];

            if (!isfinite(point.x) ||
                !isfinite(point.y) ||
                !isfinite(point.z)) {
                valid = 0;
                break;
            }
        }

        if (!valid) {
            continue;
        }

        Point3 wrist = hand.points[0];

        Point2 wrist_xy = {wrist.x, wrist.y};
        Point2 middle_xy = {
            hand.points[9].x,
            hand.points[9].y
        };

        double palm_size = distance_xy(&wrist_xy, &middle_xy);

        if (!isfinite(palm_size) || palm_size <= 1e-6) {
            continue;
        }

        double wrist_x = (wrist.x - nose.x) / should_dist;
        double wrist_y = (wrist.y - nose.y) / should_dist;

        Point3 dots[HAND_POINT_COUNT - 1];

        for (int k = 1; k < HAND_POINT_COUNT; k++) {
            Point3 dot = hand.points[k];

            dots[k - 1] = (Point3){
                (dot.x - wrist.x) / palm_size,
                (dot.y - wrist.y) / palm_size,
                (dot.z - wrist.z) / palm_size
            };
        }

        observed_frames[observed_count] = frame.frame_id;
        values[observed_count][0] = wrist_x;
        values[observed_count][1] = wrist_y;

        for (int k = 0; k < HAND_POINT_COUNT - 1; k++) {
            values[observed_count][2 + k * 3] = dots[k].x;
            values[observed_count][3 + k * 3] = dots[k].y;
            values[observed_count][4 + k * 3] = dots[k].z;
        }
        observed_count++;
    }

    return observed_count;
}

static void interpolate_hand(
    const int *observed_frames,
    const double values[][62],
    size_t observed_count,
    double first_frame,
    double last_frame,
    size_t grid_size,
    int i,
    double signal[][CHANNEL_COUNT]
)
{
    size_t right = 0;

    for (size_t t = 0; t < grid_size; t++) {
        double time = first_frame
            + (last_frame - first_frame) * t / (grid_size - 1);

        while (right < observed_count &&
            observed_frames[right] < time) {
            right++;
        }

        size_t left_index = right > 0 ? right - 1 : 0;
        size_t right_index = right < observed_count ? right : observed_count - 1;

        double left_time = observed_frames[left_index];
        double right_time = observed_frames[right_index];
        double gap = right_time - left_time;

        int between = right > 0 &&
                    right < observed_count &&
                    gap <= MAX_INTERPOLATION_GAP;

        int near = fmin(
            fabs(time - left_time),
            fabs(time - right_time)
        ) <= 0.5;

        if (!between && !near) {
            continue;
        }

        double weight = gap > 0 ? (time - left_time) / gap : 0.0;

        if (weight < 0.0) {
            weight = 0.0;
        }
        if (weight > 1.0) {
            weight = 1.0;
        }

        size_t offset = i * 63;

        for (size_t channel = 0; channel < 62; channel++) {
            signal[t][offset + channel] =
                values[left_index][channel] * (1.0 - weight)
                + values[right_index][channel] * weight;
        }

        signal[t][offset + 62] = 1.0;
    }
}

int fourier_transform(
    const double signal[][CHANNEL_COUNT],
    size_t grid_size,
    size_t harmonic_count,
    double *features
) {
    if (signal == NULL || features == NULL || grid_size == 0) {
        return -1;
    }

    for (size_t i = 0; i < CHANNEL_COUNT; i++) {
        double mean = 0;
        for (size_t j = 0; j < grid_size; j++) {
            mean += signal[j][i];
        }
        features[i] = mean / grid_size;

        for (size_t harm = 1; harm <= harmonic_count; harm++) {
            double real = 0;
            double imag = 0;

            const double pi = acos(-1.0);

            for (size_t j = 0; j < grid_size; j++) {
                real += signal[j][i] * cos(2 * pi * harm * j / grid_size);
                imag += signal[j][i] * -1 * sin(2 * pi * harm * j / grid_size);
            }
            real = sqrt(2) * real / grid_size;
            imag = sqrt(2) * imag / grid_size;
            features[i + CHANNEL_COUNT * harm] = real;
            features[i + CHANNEL_COUNT * (harm + harmonic_count)] = imag;
        }
    }

    return 0;
}

int gesture_extract_features(
    const Gesture *gesture,
    size_t grid_size,
    size_t harmonic_count,
    double *features
)
{
    if (grid_size < 2 || gesture->size == 0) {
        return -1;
    }

    double should_dist = get_should_dist(gesture);

    double signal[grid_size][CHANNEL_COUNT];
    memset(signal, 0, sizeof(signal));

    double first_frame = gesture->frames[0].frame_id;
    double last_frame = gesture->frames[gesture->size - 1].frame_id;

    for (int i = 0; i < 2; i++) {
        int observed_frames[gesture->size];
        double values[gesture->size][62];
        size_t observed_count = prepare_hand(
            gesture,
            i,
            should_dist,
            observed_frames,
            values
        );

        if (observed_count == 0) {
            continue;
        }

        interpolate_hand(
            observed_frames,
            values,
            observed_count,
            first_frame,
            last_frame,
            grid_size,
            i,
            signal
        );
    }

    return fourier_transform(
        signal,
        grid_size,
        harmonic_count,
        features
    );
}