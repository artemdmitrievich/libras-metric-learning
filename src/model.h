#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>

int fit_standardization(const double *train, size_t train_size,
    size_t dimension, double *center, double *scale);

int apply_standardization(const double *data, size_t count,
    size_t dimension, const double *center, const double *scale,
    double *result);

#endif