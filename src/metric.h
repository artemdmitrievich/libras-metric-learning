#ifndef METRIC_H
#define METRIC_H

#include <stddef.h>

typedef struct SampleCandidates {
    size_t *positives;
    size_t positive_count;
    size_t *negatives;
    size_t negative_count;
} SampleCandidates;

double *init_matrix(size_t rows, size_t columns, unsigned int seed);

int apply_matrix(
    const double *x,
    const double *matrix,
    size_t rows,
    size_t columns,
    double *transformed_x
);

int train_metric(
    const double *train,
    const int *class_ids,
    const int *signer_ids,
    double *matrix,
    size_t train_size,
    size_t len,
    size_t rows,
    size_t epochs,
    size_t batch_size,
    double learning_rate,
    unsigned int seed
);

#endif