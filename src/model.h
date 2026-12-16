#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>
#include "features.h"

typedef struct Model {
    double center[FEATURE_COUNT];
    double scale[FEATURE_COUNT];
    double *matrix;
    double *train;
    const int *labels;
    size_t train_size;
} Model;

int fit_standardization(const double *train, size_t train_size,
    size_t dimension, double *center, double *scale);

int apply_standardization(const double *data, size_t count,
    size_t dimension, const double *center, const double *scale,
    double *result);

int train_model(Model *model, const double *train, const int *labels, const int *signer_ids, size_t train_size);
int predict_model(const Model *model, const double *test, size_t test_size, int *predictions);
void free_model(Model *model);

#endif