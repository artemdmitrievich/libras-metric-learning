#ifndef CONFIG_H
#define CONFIG_H

#include <stddef.h>


typedef struct {
    size_t epochs;
    double learning_rate;
} Training_stage;

static const Training_stage TRAINING_LRS[] = {
    {1500, 0.0002},
    {3000, 0.0001}
};

enum {
    GRID_SIZE = 48,
    HARMONIC_COUNT = 3,
    MAX_INTERPOLATION_GAP = 6,

    METRIC_RANK = 128,
    K_NEIGHBORS = 3,
    EPOCH_COUNT = 1536,
    BATCH_SIZE = 48,
    RANDOM_SEED = 42,

    STAGE_COUNT = 2
};

#define LEARNING_RATE 0.0002

#endif