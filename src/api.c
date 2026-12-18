#include <stdlib.h>

#include "api.h"

Model *open_model(const char *path) {
    Model *model = malloc(sizeof(Model));
    if (model == NULL) {
        return NULL;
    }

    *model = (Model){0};

    if (load_model(model, path) != 0) {
        free(model);
        return NULL;
    }

    return model;
}

void close_model(Model *model) {
    free_model(model);
    free(model);
}

static int create_gesture(Gesture *gesture, const double *data, size_t frame_count) {
    if (gesture == NULL || data == NULL || frame_count == 0) {
        return -1;
    }

    gesture->frames = malloc(frame_count * sizeof(Frame));
    if (gesture->frames == NULL) {
        return -1;
    }

    gesture->capacity = frame_count;
    gesture->size = frame_count;

    for (size_t i = 0; i < frame_count; i++) {
        Frame *frame = &gesture->frames[i];
        frame->frame_id = (int)i;

        size_t index = 0;

        Hand *hands[] = {
            &frame->left_hand,
            &frame->right_hand
        };

        const double *row = data + i * FRAME_SIZE;
        for (size_t h = 0; h < 2; h++) {
            for (size_t j = 0; j < HAND_POINT_COUNT; j++) {
                hands[h]->points[j].x = row[index];
                index++;
                hands[h]->points[j].y = row[index];
                index++;
                hands[h]->points[j].z = row[index];
                index++;
            }
        }

        frame->nose.x = row[index];
        index++;
        frame->nose.y = row[index];
        index++;

        frame->left_shoulder.x = row[index];
        index++;
        frame->left_shoulder.y = row[index];
        index++;

        frame->right_shoulder.x = row[index];
        index++;
        frame->right_shoulder.y = row[index];
        index++;
    }

    return 0;
}

const char *predict(
    const Model *model,
    const double *data,
    size_t frame_count

) {
    Gesture gesture = {0};

    if (create_gesture(&gesture, data, frame_count) != 0) {
        return NULL;
    }

    int prediction;

    if (predict_gesture(model, &gesture, &prediction) != 0) {
        free(gesture.frames);
        return NULL;
    }

    free(gesture.frames);
    return model->class_names[prediction];
}