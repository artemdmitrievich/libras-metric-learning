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
compile-filter: | build
	gcc $(CFLAGS) tools/filter_ufop.c -o build/filter_ufop$(EXT)

run-filter: compile-filter
	./build/filter_ufop$(EXT)

clean-filter:
ifeq ($(OS),Windows_NT)
	if exist "build\filter_ufop$(EXT)" del /Q "build\filter_ufop$(EXT)"
else
	rm -f build/filter_ufop$(EXT)
endif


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
clean: clean-filter clean-main

.PHONY: compile-filter run-filter clean-filter \
		compile-main run-main clean-main \
		clean