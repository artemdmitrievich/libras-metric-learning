#include "experiment.h"
#include <math.h>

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