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

clean-main:
ifeq ($(OS),Windows_NT)
	if exist "build\main$(EXT)" del /Q "build\main$(EXT)"
else
	rm -f build/main$(EXT)
endif


# clean all
clean: clean-main

.PHONY: run-filter clean-filter \
		compile-main run-main clean-main \
		clean