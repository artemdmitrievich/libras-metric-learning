#ifndef FEATURES_H
#define FEATURES_H

#include <stddef.h>
#include "config.h"

enum {
    HAND_POINT_COUNT = 21,
    HAND_COORD_COUNT = HAND_POINT_COUNT * 3,
    POSE_COORD_COUNT = 6,
    FRAME_SIZE = 2 * HAND_COORD_COUNT + POSE_COORD_COUNT,

    HAND_CHANNEL_COUNT = HAND_COORD_COUNT,
    CHANNEL_COUNT = 2 * HAND_CHANNEL_COUNT,

    BASIS_SIZE = 1 + 2 * HARMONIC_COUNT,
    FEATURE_COUNT = CHANNEL_COUNT * BASIS_SIZE
};

typedef struct Point2 {
    double x;
    double y;
} Point2;

typedef struct Point3 {
    double x;
    double y;
    double z;
} Point3;

typedef struct Hand {
    Point3 points[HAND_POINT_COUNT];
} Hand;

typedef struct Frame {
    int frame_id;

    Point2 nose;
    Point2 left_shoulder;
    Point2 right_shoulder;

    Hand left_hand;
    Hand right_hand;
} Frame;

typedef struct Gesture {
    int class_id;
    char *signer_id;
    char *gesture_id;
    Frame *frames;
    size_t size;
    size_t capacity;
} Gesture;

typedef struct Dataset {
    Gesture *gestures;
    size_t size;
    size_t capacity;
    char **class_names;
    size_t class_count;
} Dataset;


struct Dataset *create_dataset(size_t capacity);
int append_dataset(struct Dataset *dataset, const struct Gesture *gesture);
void free_dataset(Dataset *dataset);
int read_dataset(Dataset *dataset, const char *path);

int gesture_extract_features(
    const Gesture *gesture,
    size_t grid_size,
    size_t harmonic_count,
    double *features
);

#endif