#ifndef KNN_H
#define KNN_H

struct Vector {
    double *data;
    int size;
};

struct Gesture {
    struct Vector features;
    char *classId;
};

struct Vector createVector(int size);
void freeVector(struct Vector *vector);
double distanceSquared(const struct Vector *a, const struct Vector *b);
#endif