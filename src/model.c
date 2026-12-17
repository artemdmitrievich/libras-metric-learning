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
    free(model->labels);
    *model = (Model){0};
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
        goto finish; 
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

    result = train_metric(train_std, labels, signer_ids, model->matrix,
        train_size, FEATURE_COUNT, METRIC_RANK, EPOCH_COUNT,
        BATCH_SIZE, LEARNING_RATE, RANDOM_SEED);

    if (result != 0) {
        goto finish;
    }

    model->train = malloc(train_size * METRIC_RANK * sizeof(double));
    model->labels = malloc(train_size * sizeof(int));

    if (model->train == NULL || model->labels == NULL) {
        result = -1;
        goto finish;
    }

    for (size_t i = 0; i < train_size; i++) {
        result = apply_matrix(train_std + i * FEATURE_COUNT,
            model->matrix, METRIC_RANK, FEATURE_COUNT,
            model->train + i * METRIC_RANK);

    if (result != 0) {
        goto finish;
    }

    model->labels[i] = labels[i];
}
    model->train_size = train_size;
    result = 0;

finish:
    free(train_std);

    if (result != 0) {
        free_model(model);
    }

    return result;
}

int predict_model(const Model *model, const double *test,
    size_t test_size, int *predictions) {

    if (model == NULL || test == NULL || predictions == NULL ||
        test_size == 0) {
        return -1;
    }

    int result = -1;

    double *test_std = malloc(test_size * FEATURE_COUNT * sizeof(double));
    double *transformed = malloc(test_size * METRIC_RANK * sizeof(double));

    if (test_std == NULL || transformed == NULL) {
        goto finish;
    }

    result = apply_standardization(test, test_size, FEATURE_COUNT,
        model->center, model->scale, test_std);

    if (result != 0) {
        goto finish;
    }

        for (size_t i = 0; i < test_size; i++) {
        result = apply_matrix(test_std + i * FEATURE_COUNT,
            model->matrix, METRIC_RANK, FEATURE_COUNT,
            transformed + i * METRIC_RANK);

        if (result != 0) {
            goto finish;
        }
    }
        result = knn_predict_dataset(model->train, model->labels,
        model->train_size, METRIC_RANK, transformed, test_size,
        K_NEIGHBORS, predictions);

finish:
    free(test_std);
    free(transformed);

    return result;
}