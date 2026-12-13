#include "features.h"

#include <stdint.h>
#include <stdlib.h>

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

    free(dataset->gestures);
    free(dataset);
}