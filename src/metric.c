#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <metric.h>
#include <features.h>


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
    Dataset *dataset
) {
    for (size_t i = 0; i < dataset->size; i++) {
        Gesture gesture = dataset->gestures[i];
        for (size_t j = 0; j < dataset->size; j++) {
            if (j == i) {
                continue;
            }

            Gesture other_gest = dataset->gestures[j];

            if (gesture.class_id != other_gest.class_id) {
                candidates[i].negatives[candidates[i].negative_count] = j;
                candidates[i].negative_count++;
            }

            if (
                gesture.class_id == other_gest.class_id &&
                strcmp(gesture.signer_id, other_gest.signer_id) != 0
            ) {
                candidates[i].positives[candidates[i].positive_count] = j;
                candidates[i].positive_count++;
            }
        }

        if (candidates[i].negative_count == 0) {
            return -1;
        }
        
        if (candidates[i].positive_count == 0) {
            for (size_t j = 0; j < dataset->size; j++) {
                if (j == i) {
                    continue;
                }

                Gesture other_gest = dataset->gestures[j];
                if (gesture.class_id == other_gest.class_id) {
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