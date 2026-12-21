#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "metric.h"
#include "features.h"
#include "config.h"


static double next_random(unsigned long long *state) {
    double result;

    do {
        unsigned long long value = (*state += 0x9E3779B97F4A7C15ULL);
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
        value = value ^ (value >> 31);
        result = (double)value / 18446744073709551616.0;
    } while (result == 0.0 || result == 1.0);

    return result;
}

static double next_normal_random(unsigned long long *state) {
    double u1 = next_random(state);
    double u2 = next_random(state);
    double normal = sqrt(-2.0 * log(u1)) * cos(2.0 * acos(-1.0) * u2);
    return normal;
}

double *init_matrix(size_t rows, size_t columns, unsigned int seed) {
    double *matrix = malloc(rows * columns * sizeof(double));
    if (matrix == NULL) {
        return NULL;
    }

    unsigned long long state = seed;
    for (size_t i = 0; i < rows * columns; i++) {
        double normal_random = next_normal_random(&state);
        matrix[i] = normal_random / columns;
    }
    
    return matrix;
}

int apply_matrix(
    const double *x,
    const double *matrix,
    size_t rows,
    size_t columns,
    double *transformed_x
) {
    if (x == NULL || matrix == NULL || transformed_x == NULL) {
        return -1;
    }

    for (size_t row = 0; row < rows; row++) {
        const double *a = matrix + row * columns;
        double sums[8] = {0};
        size_t col = 0;

        for (; col + 7 < columns; col += 8) {
            for (size_t i = 0; i < 8; i++) {
                sums[i] += a[col + i] * x[col + i];
            }
        }

        double sum = 0;
        for (size_t i = 0; i < 8; i++) {
            sum += sums[i];
        }

        for (; col < columns; col++) {
            sum += a[col] * x[col];
        }

        transformed_x[row] = sum;
    }

    return 0;
}

static int get_sample_candidates(
    SampleCandidates *candidates,
    const int *class_ids,
    const int *signer_ids,
    size_t train_size
) {
    for (size_t i = 0; i < train_size; i++) {
        for (size_t j = 0; j < train_size; j++) {
            if (j == i) {
                continue;
            }

            if (class_ids[i] != class_ids[j]) {
                candidates[i].negatives[candidates[i].negative_count] = j;
                candidates[i].negative_count++;
            }

            if (
                class_ids[i] == class_ids[j] &&
                signer_ids[i] != signer_ids[j]
            ) {
                candidates[i].positives[candidates[i].positive_count] = j;
                candidates[i].positive_count++;
            }
        }

        if (candidates[i].negative_count == 0) {
            return -1;
        }

        if (candidates[i].positive_count == 0) {
            for (size_t j = 0; j < train_size; j++) {
                if (j == i) {
                    continue;
                }

                if (class_ids[i] == class_ids[j]) {
                    candidates[i].positives[candidates[i].positive_count] = j;
                    candidates[i].positive_count++;
                }
            }
        }

        if (candidates[i].positive_count == 0) {
            return -1;
        }
    }

    return 0;
}

static int choose_triplet(
    const double *train,
    const SampleCandidates *candidates,
    size_t sample,
    const double *matrix,
    size_t len,
    size_t rows,
    unsigned long long *state,
    size_t *positive,
    size_t *negative
) {
    size_t positive_index = (size_t)(next_random(state) * candidates->positive_count);

    if (positive_index >= candidates->positive_count) {
        positive_index = candidates->positive_count - 1;
    }

    *positive = candidates->positives[positive_index];

    double diff[len];
    double transformed_diff[rows];
    double best_distance = INFINITY;
    *negative = candidates->negatives[0];

    for (size_t i = 0; i < 8; i++) {
        size_t negative_index = (size_t)(next_random(state) * candidates->negative_count);

        if (negative_index >= candidates->negative_count) {
            negative_index = candidates->negative_count - 1;
        }

        size_t candidate = candidates->negatives[negative_index];

        for (size_t j = 0; j < len; j++) {
            diff[j] = train[sample * len + j] - train[candidate * len + j];
        }

        if (apply_matrix(
                diff,
                matrix,
                rows,
                len,
                transformed_diff
            ) != 0) {
            return -1;
        }

        double distance = 0;

        for (size_t j = 0; j < rows; j++) {
            distance += transformed_diff[j] * transformed_diff[j];
        }

        if (!isfinite(distance)) {
            return -1;
        }

        if (distance < best_distance) {
            best_distance = distance;
            *negative = candidate;
        }
    }

    return 0;
}

static int accumulate_gradient(
    const double *train,
    const double *matrix,
    size_t sample,
    size_t positive,
    size_t negative,
    double *gradient,
    size_t len,
    size_t rows
) {
    double u[len];
    double v[len];
    for (size_t i = 0; i < len; i++) {
        u[i] = train[sample * len + i] - train[positive * len + i];
        v[i] = train[sample * len + i] - train[negative * len + i];
    }

    double Au[rows];
    double Av[rows];
    if (apply_matrix(u, matrix, rows, len, Au)) {
        return -1;
    }

    if (apply_matrix(v, matrix, rows, len, Av)) {
        return -1;
    }

    double Au_sq_norm = 0;
    double Av_sq_norm = 0;
    for (size_t i = 0; i < rows; i++) {
        Au_sq_norm += Au[i] * Au[i];
        Av_sq_norm += Av[i] * Av[i];
    }

    if (1.0 + Au_sq_norm - Av_sq_norm <= 0.0) {
        return 0;
    }

    for (size_t row = 0; row < rows; row++) {
        for (size_t col = 0; col < len; col++) {
            double diff = Au[row] * u[col] - Av[row] * v[col];
            gradient[row * len + col] += 2 * (diff);
        }
    }

    return 0;
}

static void free_candidates(SampleCandidates *candidates, size_t train_size) {
    if (candidates == NULL) {
        return;
    }
    for (size_t i = 0; i < train_size; i++) {
        free(candidates[i].positives);
        free(candidates[i].negatives);
    }
    free(candidates);
}

static void shuffle_indices(size_t *indices, size_t size, unsigned long long *state) {
    for (size_t i = size - 1; i > 0; i--) {
        size_t j = (size_t)(next_random(state) * (i + 1));
        size_t index = indices[i];
        indices[i] = indices[j];
        indices[j] = index;
    }
}

int train_metric(
    const double *train,
    const int *class_ids,
    const int *signer_ids,
    double *matrix,
    size_t train_size,
    size_t len,
    size_t rows,
    size_t batch_size,
    unsigned int seed
) {
    unsigned long long state = seed;

    SampleCandidates *candidates = calloc(train_size, sizeof(SampleCandidates));
    if (candidates == NULL) {
        return -1;
    }
    
    for (size_t i = 0; i < train_size; i++) {
        candidates[i].positives = malloc((train_size - 1) * sizeof(size_t));
        if (candidates[i].positives == NULL) {
            free_candidates(candidates, train_size);
            return -1;
        }
        candidates[i].negatives = malloc((train_size - 1) * sizeof(size_t));
        if (candidates[i].negatives == NULL) {
            free_candidates(candidates, train_size);
            return -1;
        }
    }

    if (get_sample_candidates(candidates, class_ids, signer_ids, train_size) != 0) {
        free_candidates(candidates, train_size);
        return -1;
    }

    size_t *indices = malloc(train_size * sizeof(size_t));
    if (indices == NULL) {
        free_candidates(candidates, train_size);
        return -1;
    }

    for (size_t i = 0; i < train_size; i++) {
        indices[i] = i;
    }

    double *gradient = malloc(rows * len * sizeof(double));
    if (gradient == NULL) {
        free_candidates(candidates, train_size);
        free(indices);
        return -1;
    }

    size_t total_epoch = 0;

    for (size_t stage = 0; stage < STAGE_COUNT; stage++) {
        double learning_rate = TRAINING_LRS[stage].learning_rate;
        size_t epochs = TRAINING_LRS[stage].epochs;

        for (size_t epoch = 0; epoch < epochs; epoch++) {
            shuffle_indices(indices, train_size, &state);

            for (size_t start = 0; start < train_size; start += batch_size) {
                size_t size = batch_size;
                if (size > train_size - start) {
                    size = train_size - start;
                }

                memset(gradient, 0, rows * len * sizeof(double));

                for (size_t i = 0; i < size; i++) {
                    size_t sample = indices[start + i];
                    size_t positive;
                    size_t negative;

                    if (choose_triplet(
                            train, &candidates[sample], sample, matrix, len, rows,
                            &state, &positive, &negative
                        )) {
                        free_candidates(candidates, train_size);
                        free(indices);
                        free(gradient);
                        return -1;
                    }

                    if (accumulate_gradient(
                            train, matrix, sample, positive, negative, 
                            gradient, len, rows
                        )) {
                        free_candidates(candidates, train_size);
                        free(indices);
                        free(gradient);
                        return -1;
                    }
                }

                for (size_t i = 0; i < rows * len; i++) {
                    matrix[i] -= learning_rate * gradient[i] / size;
                }
            }
            if ((epoch + 1) % 5 == 0) {
                printf("\nКоличество эпох: %d\n", (int)(total_epoch + 1));
            }

            total_epoch++;
        }

        printf("\nПрошёл этап №%d\n", (int)(stage + 1));
    }

    free_candidates(candidates, train_size);
    free(indices);
    free(gradient);
    return 0;
}