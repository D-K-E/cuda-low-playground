include ../../common/arch.mk
NVCCFLAGS := -O3 -arch=$(ARCH) -lineinfo -std=c++17

all: histogram

histogram: histogram.cu ../../common/check.cuh
	nvcc $(NVCCFLAGS) $< -o $@

run: histogram
	./histogram

# --- inspection targets (exposure to PTX / SASS / profiler) ---
# PTX: virtual ISA, one text file
ptx: histogram.cu
	nvcc $(NVCCFLAGS) -ptx $< -o histogram.ptx

# SASS: the real machine code for $(ARCH), disassembled from the binary
sass: histogram
	cuobjdump -sass histogram > histogram.sass

# registers / shared mem / spills per kernel
resusage: histogram.cu
	nvcc $(NVCCFLAGS) --resource-usage -cubin $< -o /dev/null

# Nsight Compute, terminal output. iters=1 keeps the number of profiled launches small.
ncu: histogram
	ncu --set full --import-source yes ./histogram 16777216 uniform 1

# same, with the roofline section only, written to a report you can open in the Nsight Compute GUI
ncu-roofline: histogram
	ncu --section SpeedOfLight_RooflineChart --section SpeedOfLight -o histogram_prof -f ./histogram 16777216 uniform 1

clean:
	rm -f histogram histogram.ptx histogram.sass histogram_prof.ncu-rep

.PHONY: all run ptx sass resusage ncu ncu-roofline clean
