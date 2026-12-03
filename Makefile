# Drills (see drills/README.md). Colab: !make 07
#
# make 07          build + run YOUR drill 07   (drills/07_*.cu or .py)
# make s07         build + run the reference solution (drills/solutions/07_*)
# make sass N=11   SASS of your drill 11 (cuobjdump);  make ptx N=11  for the PTX
# make verify      kit self-test: every solution passes, every fresh stub fails (doesn't touch your files)
# make stubs N="07 08"   reset only those drills from the solutions (OVERWRITES them!)
# make stubs       reset ALL drills (OVERWRITES your work!)
# ARCH=sm_75 make 07 to force an architecture (default: the GPU nvidia-smi reports)

NUMS := $(sort $(foreach f,$(notdir $(wildcard drills/solutions/[0-9][0-9]_*)),$(firstword $(subst _, ,$(f)))))
.PHONY: $(NUMS) $(addprefix s,$(NUMS)) sass ptx verify stubs clean

$(NUMS):
	@bash tools/run.sh drills $@
$(addprefix s,$(NUMS)):
	@bash tools/run.sh drills/solutions $(@:s%=%)
sass:
	@bash tools/run.sh drills $(N) sass
ptx:
	@bash tools/run.sh drills $(N) ptx
verify:
	@bash tools/verify.sh
stubs:
	python3 tools/gen_stubs.py $(N)
clean:
	rm -rf build
