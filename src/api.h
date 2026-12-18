#ifndef API_H
#define API_H

#include "model.h"

Model *open_model(const char *path);

void close_model(Model *model);

const char *predict(const Model *model, const double *data, size_t frame_count);

#endif