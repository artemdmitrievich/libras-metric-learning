#ifndef VECTOR_H
#define VECTOR_H
struct Vector {
    double *data;
    int size;
};
struct Vector createVector(int size);
void freeVector(struct Vector *vector);
double distanceSquared(const struct Vector *a, const struct Vector *b);
#endif
