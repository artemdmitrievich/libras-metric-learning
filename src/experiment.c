#include "experiment.h"
#include <math.h>
#include <string.h>

double compute_accuracy(const int *actual, const int *predicted, size_t count) {
    if (actual == NULL || predicted == NULL || count == 0) {
        return NAN;
    }

    size_t correct = 0;
    for (size_t i = 0; i < count; i++) {
        if (actual[i] == predicted[i]) {
            correct++;
        }
    }

    return (double)correct / count;
}

int compute_confusion_matrix(const int *actual, const int *predicted,
                             size_t count, size_t class_count, size_t *matrix) {
    if (actual == NULL || predicted == NULL || matrix == NULL ||
        count == 0 || class_count == 0) {
        return -1;
    }

    for (size_t i = 0; i < class_count * class_count; i++) {
        matrix[i] = 0;
    }

    for (size_t i = 0; i < count; i++) {
        int row = actual[i];
        int col = predicted[i];
        if (row < 0 || col < 0 ||
            (size_t)row >= class_count || (size_t)col >= class_count) {
            return -1;
        }

        matrix[row * class_count + col]++;
    }

    return 0;
}

int extract_features(const Dataset *dataset, double *features) {
    if (dataset == NULL || features == NULL || dataset->size == 0){
        return -1;
    }
    for (size_t i=0; i < dataset->size; i++){
        const Gesture *gesture = &dataset->gestures[i];
        double *row = features + i * FEATURE_COUNT;
        int result = gesture_extract_features(gesture, GRID_SIZE,HARMONIC_COUNT, row);
        if (result != 0){
            return -1;
        }
    }
    return 0;
}

int prepare_labels(const Dataset *dataset, int *labels, int *signer_ids) {
    if (dataset == NULL || labels == NULL || signer_ids == NULL ||
        dataset->size == 0) {
        return -1;
    }

    int signer_count = 0;

    for (size_t i = 0; i < dataset->size; i++) {
        const Gesture *gesture = &dataset->gestures[i];
        labels[i] = gesture->class_id;

        int id = -1;
        for (size_t j = 0; j < i; j++) {
            if (strcmp(gesture->signer_id, dataset->gestures[j].signer_id) == 0) {
                id = signer_ids[j];
                break;
            }
        }

        if (id == -1) {
            id = signer_count;
            signer_count++;
        }

        signer_ids[i] = id;
    }

    return signer_count;
}