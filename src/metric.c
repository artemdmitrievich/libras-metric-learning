#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "metric.h"
#include "features.h"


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
        double x_ch = 0;
        for (size_t col = 0; col < columns; col++) {
            x_ch += matrix[row * columns + col] * x[col];
        }
        transformed_x[row] = x_ch;
    }

    return 0;
}

static int get_sample_candidates(
    SampleCandidates *candidates,
    const int *class_id,
    const int *signer_ids,
    size_t train_size
) {
    for (size_t i = 0; i < train_size; i++) {
        for (size_t j = 0; j < train_size; j++) {
            if (j == i) {
                continue;
            }

            if (class_id[i] != class_id[j]) {
                candidates[i].negatives[candidates[i].negative_count] = j;
                candidates[i].negative_count++;
            }

            if (
                class_id[i] == class_id[j] &&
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

                if (class_id[i] == class_id[j]) {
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