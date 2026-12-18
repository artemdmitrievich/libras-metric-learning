#include <stdio.h>
#include <string.h>

#include "features.h"
#include "experiment.h"

int main(int argc, char **argv) {
    Dataset *dataset = create_dataset(0);

    if (dataset == NULL) {
        printf("Ошибка выделения памяти для датасета\n");
        return 1;
    }

    printf("Загрузка датасета...\n");

    if (read_dataset(dataset, "data/ufop.csv") != 0) {
        printf("Ошибка чтения датасета\n");
        free_dataset(dataset);
        return 1;
    }

    printf("Датасет загружен: %zu жестов, %zu классов\n",
            dataset->size, dataset->class_count);

    int result;

    if (argc == 1 || strcmp(argv[1], "experiment") == 0) {
        result = run_experiment(dataset);
    } else if (strcmp(argv[1], "train") == 0) {
        result = train_and_save_model(dataset, "build/model.txt");
    } else {
        printf("Неизвестный режим: %s\n", argv[1]);
        result = -1;
    }

    free_dataset(dataset);

    if (result != 0) {
        printf("Ошибка проведения эксперимента\n");
        return 1;
    }

    return 0;
}