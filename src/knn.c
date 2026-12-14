#include "knn.h"
#include <stdint.h>
#include <stdlib.h>

struct Neighbor {
    double distance;
    int label;
};

static double distanceSquared(const double *a, const double *b, size_t dimension) {
    double sum = 0;
    for (size_t i = 0; i < dimension; i++) {
        double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

static int chooseClass(const struct Neighbor *neighbors, size_t count) {
    int best_class = neighbors[0].label;
    size_t best_votes = 0;

    for (size_t i = 0; i < count; i++) {
        int label = neighbors[i].label;
        size_t votes = 0;
        for (size_t j = 0; j < count; j++) {
            if (neighbors[j].label == label) {
                votes++;
            }
        }

        if (votes > best_votes || (votes == best_votes && label < best_class)) {
            best_votes = votes;
            best_class = label;
        }
    }
    return best_class;
}

int knn_predict(const double *train, const int *labels, size_t train_size,
                size_t dimension, const double *query, size_t k,
                int *prediction) {
    if (train == NULL || labels == NULL || query == NULL || prediction == NULL ||
        train_size == 0 || dimension == 0 || k == 0) {
        return -1;
    }
    if (k > train_size) {
        k = train_size;
    }
    if (train_size > SIZE_MAX / sizeof(double) / dimension ||
        k > SIZE_MAX / sizeof(struct Neighbor)) {
        return -1;
    }

    struct Neighbor *neighbors = malloc(k * sizeof(struct Neighbor));
    if (neighbors == NULL) {
        return -1;
    }

    size_t count = 0;
    for (size_t i = 0; i < train_size; i++) {
        const double *row = train + i * dimension;
        double distance = distanceSquared(row, query, dimension);

        if (count < k) {
            count++;
        } else if (distance >= neighbors[k - 1].distance) {
            continue;
        }

        size_t pos = count - 1;
        while (pos > 0 && neighbors[pos - 1].distance > distance) {
            neighbors[pos] = neighbors[pos - 1];
            pos--;
        }
        neighbors[pos].distance = distance;
        neighbors[pos].label = labels[i];
    }

    *prediction = chooseClass(neighbors, count);
    free(neighbors);
    return 0;
}

int knn_predict_dataset(const double *train, const int *labels,
    size_t train_size, size_t dimension, const double *queries,
    size_t query_count, size_t k, int *predictions) {

    if (query_count == 0) {
        return 0;
    }
    if (queries == NULL || predictions == NULL) {
        return -1;
    }

    for (size_t i = 0; i < query_count; i++) {
        const double *query = queries + i * dimension;
        int result = knn_predict(train, labels, train_size, dimension,
                                 query, k, &predictions[i]);
        if (result != 0) {
            return -1;
        }
    }
    return 0;
}
