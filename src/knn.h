#ifndef KNN_H
#define KNN_H
#include <stddef.h>

int knn_predict(const double *train, const int *labels, size_t train_size,
    size_t dimension, const double *query, size_t k, int *prediction);

    int knn_predict_dataset(const double *train, const int *labels,
        size_t train_size, size_t dimension,
        const double *queries, size_t query_count,
        size_t k, int *predictions);

#endif
