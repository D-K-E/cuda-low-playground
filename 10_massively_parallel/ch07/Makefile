include ../../common/arch.mk
NVCCFLAGS := -O3 -arch=$(ARCH) -lineinfo -std=c++17

all: conv

conv: conv.cu ../../common/check.cuh ../../common/bench.cuh
	nvcc $(NVCCFLAGS) $< -o $@

run: conv
	./conv

ptx: conv.cu
	nvcc $(NVCCFLAGS) -ptx $< -o conv.ptx

sass: conv
	cuobjdump -sass conv > conv.sass

resusage: conv.cu
	nvcc $(NVCCFLAGS) --resource-usage -cubin $< -o /dev/null

# REPS=1 keeps the number of profiled launches small
ncu: conv
	REPS=1 ncu --set full --import-source yes ./conv

ncu-roofline: conv
	REPS=1 ncu --section SpeedOfLight_RooflineChart --section SpeedOfLight -o conv_prof -f ./conv

clean:
	rm -f conv conv.ptx conv.sass conv_prof.ncu-rep

.PHONY: all run ptx sass resusage ncu ncu-roofline clean
