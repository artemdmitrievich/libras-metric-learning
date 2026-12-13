#ifndef KNN_H
#define KNN_H
#include <stddef.h>

int knn_predict(const double *train, const int *labels, size_t train_size,
    size_t dimension, const double *query, size_t k, int *prediction);

#endif
