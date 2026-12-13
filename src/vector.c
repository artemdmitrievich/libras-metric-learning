#include "vector.h"
#include <stdlib.h>

struct Vector createVector(int size) {
struct Vector vector = {NULL, 0};

if (size <= 0) {
return vector;
}
vector.data = malloc(size * sizeof(double));
if (vector.data == NULL) {
return vector;
}
vector.size = size;
return vector;
}