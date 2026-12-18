#include "experiment.h"
#include "model.h"
#include "metric.h"
#include "knn.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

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

double compute_macro_f1(const int *actual, const int *predicted,
                        size_t count, size_t class_count) {
    double macro_f1 = 0;
    size_t classes = 0;

    for (size_t c = 0; c < class_count; c++) {
        size_t tp = 0;
        size_t fp = 0;
        size_t fn = 0;

        for (size_t i = 0; i < count; i++) {
            if (actual[i] == (int)c && predicted[i] == (int)c) {
                tp++;
            } else if (predicted[i] == (int)c) {
                fp++;
            } else if (actual[i] == (int)c) {
                fn++;
            }
        }

        if (tp + fp + fn == 0) {
            continue;
        }

        macro_f1 += 2.0 * tp / (2.0 * tp + fp + fn);
        classes++;
    }

    return macro_f1 / classes;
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
    if (dataset == NULL || features == NULL || dataset->size == 0) {
        return -1;
    }
    for (size_t i = 0; i < dataset->size; i++) {
        const Gesture *gesture = &dataset->gestures[i];
        double *row = features + i * FEATURE_COUNT;
        int result = gesture_extract_features(gesture, GRID_SIZE, HARMONIC_COUNT, row);
        if (result != 0) {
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

static int split_dataset(const int *signer_ids, size_t dataset_size,
    int test_signer, size_t *train_indices, size_t *test_indices,
    size_t *train_size, size_t *test_size) {
    if (signer_ids == NULL || train_indices == NULL ||
        test_indices == NULL || train_size == NULL ||
        test_size == NULL || dataset_size == 0) {
        return -1;
    }

    *train_size = 0;
    *test_size = 0;

    for (size_t i = 0; i < dataset_size; i++) {
        if (signer_ids[i] == test_signer) {
            test_indices[*test_size] = i;
            (*test_size)++;
        } else {
            train_indices[*train_size] = i;
            (*train_size)++;
        }
    }

    if (*train_size == 0 || *test_size == 0) {
        return -1;
    }
    return 0;
}

static int select_samples(const double *features, const int *labels,
    const int *signer_ids, const size_t *indices, size_t size,
    double *selected_features, int *selected_labels, int *selected_signers) {
    if (features == NULL || labels == NULL || signer_ids == NULL ||
        indices == NULL || selected_features == NULL ||
        selected_labels == NULL || selected_signers == NULL) {
        return -1;
    }

    for (size_t i = 0; i < size; i++) {
        size_t index = indices[i];

        memcpy(selected_features + i * FEATURE_COUNT,
               features + index * FEATURE_COUNT,
               FEATURE_COUNT * sizeof(double));

        selected_labels[i] = labels[index];
        selected_signers[i] = signer_ids[index];
    }
    return 0;
}

static int run_fold(
    const double *features,
    const int *class_ids,
    const int *signer_ids,
    size_t size,
    size_t class_count,
    int test_signer,
    int *predictions
) {
    size_t train_size = 0;
    size_t test_size = 0;

    size_t *train_indices = malloc(size * sizeof(size_t));
    size_t *test_indices = malloc(size * sizeof(size_t));

    if (train_indices == NULL || test_indices == NULL) {
        free(train_indices);
        free(test_indices);
        return -1;
    }

    int result = split_dataset(
        signer_ids, size, test_signer,
        train_indices, test_indices, &train_size, &test_size
    );

    if (result != 0) {
        free(train_indices);
        free(test_indices);
        return -1;
    }

    double *train = malloc(train_size * FEATURE_COUNT * sizeof(double));
    double *test = malloc(test_size * FEATURE_COUNT * sizeof(double));

    int *train_labels = malloc(train_size * sizeof(int));
    int *test_labels = malloc(test_size * sizeof(int));

    int *train_signers = malloc(train_size * sizeof(int));
    int *test_signers = malloc(test_size * sizeof(int));

    int *test_predictions = malloc(test_size * sizeof(int));

    Model model = {0};

    if (train == NULL || test == NULL ||
        train_labels == NULL || test_labels == NULL ||
        train_signers == NULL || test_signers == NULL ||
        test_predictions == NULL) {
        result = -1;
        goto finish;
    }

    result = select_samples(
        features, class_ids, signer_ids,
        train_indices, train_size,
        train, train_labels, train_signers
    );

    if (result != 0) {
        goto finish;
    }

    result = select_samples(
        features, class_ids, signer_ids,
        test_indices, test_size,
        test, test_labels, test_signers
    );

    if (result != 0) {
        goto finish;
    }

    printf("\nНачало исполнитель: %d", test_signer + 1);

    result = train_model(
        &model, train, train_labels, train_signers, train_size
    );

    if (result != 0) {
        goto finish;
    }

    result = predict_model(
        &model, test, test_size, test_predictions
    );

    if (result != 0) {
        goto finish;
    }

    for (size_t i = 0; i < test_size; i++) {
        predictions[test_indices[i]] = test_predictions[i];
    }

    double accuracy = compute_accuracy(
        test_labels, test_predictions, test_size
    );

    double macro_f1 = compute_macro_f1(
        test_labels, test_predictions, test_size, class_count
    );

    printf("\nИсполнитель %d | Accuracy: %.4f | Macro-F1: %.4f\n",
        test_signer + 1, accuracy, macro_f1);

finish:
    free_model(&model);

    free(train_indices);
    free(test_indices);

    free(train);
    free(test);

    free(train_labels);
    free(test_labels);

    free(train_signers);
    free(test_signers);

    free(test_predictions);

    return result;
}

int run_experiment(const Dataset *dataset) {
    if (dataset == NULL) {
        return -1;
    }

    size_t dataset_size = dataset->size;
    size_t class_count = dataset->class_count;
    int result = -1;

    double *features = malloc(dataset_size * FEATURE_COUNT * sizeof(double));
    int *labels = malloc(dataset_size * sizeof(int));
    int *signer_ids = malloc(dataset_size * sizeof(int));
    int *predictions = malloc(dataset_size * sizeof(int));
    size_t *matrix = malloc(class_count * class_count * sizeof(size_t));

    if (features == NULL || labels == NULL || signer_ids == NULL ||
        predictions == NULL || matrix == NULL) {
        goto finish;
    }

    if (extract_features(dataset, features) != 0) {
        goto finish;
    }

    int signer_count = prepare_labels(dataset, labels, signer_ids);
    if (signer_count < 2) {
        goto finish;
    }

    for (int i = 0; i < signer_count; i++) {
        if (run_fold(features, labels, signer_ids, dataset_size, class_count, i, predictions) != 0) {
            goto finish;
        }
    }

    double accuracy = compute_accuracy(labels, predictions, dataset_size);
    // if (compute_confusion_matrix(labels, predictions, dataset_size,
    //     class_count, matrix) != 0) {
    //     goto finish;
    // }
    // Потом реализуем

    double macro_f1 = compute_macro_f1(
        labels, predictions, dataset_size, class_count
    );

    printf("\nИтоговый Accuracy: %.4f\n", accuracy);
    printf("Итоговый Macro-F1: %.4f\n", macro_f1);
    result = 0;

finish:
    free(features);
    free(labels);
    free(signer_ids);
    free(predictions);
    free(matrix);
    return result;
}

int train_and_save_model(const Dataset *dataset, const char *path) {
    double *features = malloc(dataset->size * FEATURE_COUNT * sizeof(double));
    int *labels = malloc(dataset->size * sizeof(int));
    int *signer_ids = malloc(dataset->size * sizeof(int));

    int result = -1;

    Model model = {0};

    if (features == NULL || labels == NULL || signer_ids == NULL) {
        goto finish;
    }

    printf("Извлечение признаков...\n");

    if (extract_features(dataset, features) != 0) {
        printf("Ошибка извлечения признаков\n");
        goto finish;
    }

    printf("Признаки извлечены\n");

    int signer_count = prepare_labels(dataset, labels, signer_ids);

    printf("Количество исполнителей: %d\n", signer_count);

    if (signer_count < 2) {
        printf("Ошибка подготовки меток\n");
        goto finish;
    }

    printf("Обучение модели...\n");

    if (train_model(&model, features, labels, signer_ids, dataset->size) != 0) {
        printf("Ошибка в train_model\n");
        goto finish;
    }

    printf("Обучение завершено\n");

    if (save_model(&model, dataset, path) != 0) {
        printf("Ошибка в save_model\n");
        goto finish;
    }

    printf("Модель сохранена по пути: %s\n", path);

    result = 0;

finish:
    free_model(&model);
    free(features);
    free(labels);
    free(signer_ids);

    return result;
}