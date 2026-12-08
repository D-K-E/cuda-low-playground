include ../../common/arch.mk
NVCCFLAGS := -O3 -arch=$(ARCH) -lineinfo -std=c++17

all: exercises

exercises: exercises.cu ../../common/check.cuh
	nvcc $(NVCCFLAGS) $< -o $@

run: exercises
	./exercises

clean:
	rm -f exercises

.PHONY: all run clean
