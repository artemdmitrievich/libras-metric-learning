#ifndef EXPERIMENT_H
#define EXPERIMENT_H
#include <stddef.h>
#include "features.h"

double compute_accuracy(const int *actual, const int *predicted, size_t count);

double compute_macro_f1(const int *actual, const int *predicted,
                        size_t count, size_t class_count);

int compute_confusion_matrix(const int *actual, const int *predicted,
    size_t count, size_t class_count, size_t *matrix);

int extract_features(const Dataset *dataset, double *features);

int prepare_labels(const Dataset *dataset, int *labels, int *signer_ids);

int run_experiment(const Dataset *dataset);

int train_and_save_model(const Dataset *dataset, const char *path);
#endif