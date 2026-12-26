include ../../common/arch.mk
NVCCFLAGS := -O3 -arch=$(ARCH) -lineinfo -std=c++17

all: stencil

stencil: stencil.cu ../../common/check.cuh ../../common/bench.cuh
	nvcc $(NVCCFLAGS) $< -o $@

run: stencil
	./stencil

ptx: stencil.cu
	nvcc $(NVCCFLAGS) -ptx $< -o stencil.ptx

sass: stencil
	cuobjdump -sass stencil > stencil.sass

resusage: stencil.cu
	nvcc $(NVCCFLAGS) --resource-usage -cubin $< -o /dev/null

# REPS=1 keeps the number of profiled launches small
ncu: stencil
	REPS=1 ncu --set full --import-source yes ./stencil

ncu-roofline: stencil
	REPS=1 ncu --section SpeedOfLight_RooflineChart --section SpeedOfLight -o stencil_prof -f ./stencil

clean:
	rm -f stencil stencil.ptx stencil.sass stencil_prof.ncu-rep

.PHONY: all run ptx sass resusage ncu ncu-roofline clean
