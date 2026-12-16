#include "features.h"
#include "experiment.h"
#include <stdio.h>

int main(void) {
    Dataset *dataset = create_dataset(0);

    if (dataset == NULL) {
        printf("Ошибка выделения памяти для датасета\n");
        return 1;
    }

    if (read_dataset(dataset, "data/ufop.csv") != 0) {
        printf("Ошибка чтения датасета\n");
        free_dataset(dataset);
        return 1;
    }

    int result = run_experiment(dataset);

    free_dataset(dataset);

    if (result != 0) {
        printf("Ошибка проведения эксперимента\n");
        return 1;
    }

    return 0;
}