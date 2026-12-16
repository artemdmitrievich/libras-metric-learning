#include "model.h"
#include "metric.h"
#include "knn.h"

#include <math.h>
#include <stdlib.h>

int fit_standardization(const double *train, size_t train_size, size_t dimension,
                        double *center, double *scale) {
    if (train == NULL || center == NULL || scale == NULL ||
        train_size == 0 || dimension == 0) {
        return -1;
    }

    for (size_t j = 0; j < dimension; j++) {
        double sum = 0;
        for (size_t i = 0; i < train_size; i++) {
            sum += train[i * dimension + j];
        }
        center[j] = sum / train_size;

        double sum_squared = 0;
        for (size_t i = 0; i < train_size; i++) {
            double diff = train[i * dimension + j] - center[j];
            sum_squared += diff * diff;
        }

        scale[j] = sqrt(sum_squared / train_size);
        if (scale[j] < 0.05) {
            scale[j] = 0.05;
        }
    }
    return 0;
}

int apply_standardization(const double *data, size_t count, size_t dimension,
                          const double *center, const double *scale, double *result) {
    if (data == NULL || center == NULL || scale == NULL || result == NULL ||
        count == 0 || dimension == 0) {
        return -1;
    }

    for (size_t j = 0; j < dimension; j++) {
        if (!isfinite(scale[j]) || scale[j] <= 0) {
            return -1;
        }
    }

    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; j < dimension; j++) {
            size_t index = i * dimension + j;
            result[index] = (data[index] - center[j]) / scale[j];
        }
    }
    return 0;
}
void free_model(Model *model) {
    if (model == NULL) {
        return;
    }

    free(model->matrix);
    free(model->train);
}

int train_model(Model *model, const double *train, const int *labels,
    const int *signer_ids, size_t train_size) {

    if (model == NULL || train == NULL || labels == NULL ||
        signer_ids == NULL || train_size == 0) {
        return -1;
    }

    int result = -1;

    double *train_std = malloc(train_size * FEATURE_COUNT * sizeof(double));
    if (train_std == NULL) {
        return -1;
    }

    result = fit_standardization(train, train_size, FEATURE_COUNT,
        model->center, model->scale);

    if (result != 0) {
        goto finish; //дописать финиш 
    }

    result = apply_standardization(train, train_size, FEATURE_COUNT,
        model->center, model->scale, train_std);

    if (result != 0) {
        goto finish;
    }
    model->matrix = init_matrix(METRIC_RANK, FEATURE_COUNT, RANDOM_SEED);

    if (model->matrix == NULL) {
        result = -1;
        goto finish;
    }
