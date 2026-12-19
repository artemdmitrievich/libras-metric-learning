CFLAGS = -std=c11 -O2 -Wall -Wextra


ifeq ($(OS),Windows_NT)
EXT = .exe
else
EXT =
endif


build:
ifeq ($(OS),Windows_NT)
	mkdir build
else
	mkdir -p build
endif


# filter
run-filter:
	python tools/filter_ufop.py


# main
compile-main: | build
	gcc $(CFLAGS) src/*.c -o build/main$(EXT) -lm

MODE = experiment

run-main: compile-main
	./build/main$(EXT) $(MODE)
	$(MAKE) clean-main

clean-main:
ifeq ($(OS),Windows_NT)
	if exist "build\main$(EXT)" del /Q "build\main$(EXT)"
else
	rm -f build/main$(EXT)
endif

# lib
ifeq ($(OS),Windows_NT)
LIB_EXT = .dll
LIB_FLAGS = -shared -Wl,--export-all-symbols
else ifeq ($(shell uname -s),Darwin)
LIB_EXT = .dylib
LIB_FLAGS = -dynamiclib
else ifeq ($(shell uname -s),Linux)
LIB_EXT = .so
LIB_FLAGS = -shared -fPIC
endif

compile-lib: | build
	gcc $(CFLAGS) $(LIB_FLAGS) src/model.c src/features.c \
		src/metric.c src/knn.c src/api.c -o build/model$(LIB_EXT) -lm

run-app:
	python tools/app.py

build-app:
	python build_app.py

run-viewer:
	python tools/view_dataset.py --csv data/ufop.csv

# clean all
clean: clean-main

.PHONY: run-filter compile-main run-main clean-main \
		compile-lib clean run-app build-app run-viewer