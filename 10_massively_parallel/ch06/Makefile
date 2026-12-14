include ../../common/arch.mk
NVCCFLAGS := -O3 -arch=$(ARCH) -lineinfo -std=c++17

all: ex06

ex06: ex06.cu ../../common/check.cuh
	nvcc $(NVCCFLAGS) $< -o $@

run: ex06
	./ex06

clean:
	rm -f ex06

.PHONY: all run clean
