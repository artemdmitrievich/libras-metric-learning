#ifndef FEATURES_H
#define FEATURES_H

#include <stddef.h>

enum {
    HAND_POINT_COUNT = 21,
    HAND_COORD_COUNT = HAND_POINT_COUNT * 3,
    POSE_COORD_COUNT = 6,
    FRAME_SIZE = 2 * HAND_COORD_COUNT + POSE_COORD_COUNT
};

typedef struct Frame {
    int frame_id;
    double coordinates[FRAME_SIZE];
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
} Dataset;


struct Dataset *create_dataset(size_t capacity);
int append_dataset(struct Dataset *dataset, const struct Gesture *gesture);
void free_datset(Dataset *dataset);
int read_dataset(Dataset *dataset, const char *path);

#endif