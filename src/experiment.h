#ifndef EXPERIMENT_H
#define EXPERIMENT_H

#include <stddef.h>

double compute_accuracy(const int *actual, const int *predicted, size_t count);

int compute_confusion_matrix(const int *actual, const int *predicted,
    size_t count, size_t class_count, size_t *matrix);

#endif