#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "model.h"
#include "metric.h"
#include "knn.h"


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

    if (model->class_names != NULL) {
        for (size_t i = 0; i < model->class_count; i++) {
            free(model->class_names[i]);
        }
    }

    free(model->class_names);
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

static void write_matrix(FILE *file, const double *matrix, size_t rows, size_t columns) {
    for (size_t row = 0; row < rows; row++) {
        for (size_t col = 0; col < columns; col++) {
            fprintf(file, "%.17g ", matrix[row * columns + col]);
        }
        fprintf(file, "\n");
    }
}

int save_model(const Model *model, const Dataset *dataset, const char *path) {
    FILE *file = fopen(path, "w");
    if (file == NULL) {
        perror("Ошибка открытия файла модели");
        return -1;
    }

    fprintf(file, "%d %d %d %d %d %d %u %u\n",
        FEATURE_COUNT,
        METRIC_RANK,
        HARMONIC_COUNT,
        GRID_SIZE,
        MAX_INTERPOLATION_GAP,
        K_NEIGHBORS,
        (unsigned int)model->train_size,
        (unsigned int)dataset->class_count);
    
    for (size_t i = 0; i < dataset->class_count; i++) {
        fprintf(file, "%s\n", dataset->class_names[i]);
    }

    write_matrix(file, model->center, 1, FEATURE_COUNT);
    write_matrix(file, model->scale, 1, FEATURE_COUNT);
    write_matrix(file, model->matrix, METRIC_RANK, FEATURE_COUNT);
    write_matrix(file, model->train, model->train_size, METRIC_RANK);

    for (size_t i = 0; i < model->train_size; i++) {
        fprintf(file, "%d ", model->labels[i]);
    }
    fprintf(file, "\n");

    if (ferror(file)) {
        fclose(file);
        return -1;
    }

    if (fclose(file) != 0) {
        perror("Ошибка закрытия файла модели");
        return -1;
    }

    return 0;

}

static int read_matrix(FILE *file, double *matrix, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (fscanf(file, "%lf", &matrix[i]) != 1) {
            return -1;
        }
    }

    return 0;
}

int load_model(Model *model, const char *path) {
    FILE *file = fopen(path, "r");

    if (file == NULL) {
        perror("Ошибка открытия файла модели");
        return -1;
    }

    int result = -1;

    int feature_count, rank, harmonic_count;
    int grid_size, max_gap, k;

    unsigned int train_size;
    unsigned int class_count;

    if (fscanf(file, "%d %d %d %d %d %d %u %u\n",
               &feature_count, &rank, &harmonic_count,
               &grid_size, &max_gap, &k,
               &train_size, &class_count) != 8) {
        goto finish;
    }

    model->train_size = train_size;
    model->class_count = class_count;

    if (feature_count != FEATURE_COUNT ||
        rank != METRIC_RANK ||
        harmonic_count != HARMONIC_COUNT ||
        grid_size != GRID_SIZE ||
        max_gap != MAX_INTERPOLATION_GAP ||
        model->train_size == 0 ||
        model->class_count == 0) {
        printf("Несовместимая конфигурация модели\n");
        goto finish;
    }

    model->class_names = calloc(model->class_count, sizeof(char *));
    model->matrix = malloc(METRIC_RANK * FEATURE_COUNT * sizeof(double));
    model->train = malloc(model->train_size * METRIC_RANK * sizeof(double));
    model->labels = malloc(model->train_size * sizeof(int));

    if (model->class_names == NULL || model->matrix == NULL ||
        model->train == NULL || model->labels == NULL) {
        goto finish;
    }

    for (size_t i = 0; i < model->class_count; i++) {
        char name[256];

        if (fgets(name, sizeof(name), file) == NULL) {
            goto finish;
        }

        name[strcspn(name, "\r\n")] = '\0';

        model->class_names[i] = malloc(strlen(name) + 1);

        if (model->class_names[i] == NULL) {
            goto finish;
        }

        strcpy(model->class_names[i], name);
    }

    if (read_matrix(file, model->center, FEATURE_COUNT) != 0 ||
        read_matrix(file, model->scale, FEATURE_COUNT) != 0 ||
        read_matrix(file, model->matrix,
                    METRIC_RANK * FEATURE_COUNT) != 0 ||
        read_matrix(file, model->train,
                    model->train_size * METRIC_RANK) != 0) {
        goto finish;
    }

    for (size_t i = 0; i < model->train_size; i++) {
        if (fscanf(file, "%d", &model->labels[i]) != 1) {
            goto finish;
        }
    }

    result = 0;

finish:
    fclose(file);

    if (result != 0) {
        free_model(model);
    }

    return result;
}

int predict_gesture(const Model *model, const Gesture *gesture, int *prediction) {
    if (model == NULL || gesture == NULL || prediction == NULL) {
        return -1;
    }

    double features[FEATURE_COUNT];

    if (gesture_extract_features(
            gesture, GRID_SIZE, HARMONIC_COUNT, features
        ) != 0) {
        return -1;
    }

    return predict_model(model, features, 1, prediction);
}