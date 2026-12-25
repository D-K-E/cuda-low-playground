//
#include<cuda/atomic>

// basic kernel
// quite slow due to atomic contention
__global__ void basic_histogram_kernel(unsigned char *__restrict__ image,
                                       unsigned int *__restrict__ bins,
                                       size_t width, size_t height) {
  //
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  size_t imsize = width * height;
  if (i < imsize) {
    unsigned char px = image[i];

    // create an atomic reference
    // says the subject of atomic operation is an unsigned int
    // simultaneous access by threads are to be serialized
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bin_ref(bins[px]);
    // increment the reference using read-modify-write instruction
    // memory_order_* indicates what additional restrictions compiler should
    // apply when doing the read-modify-write, and by _relaxed we say nothing
    // other than what is already present at the instructional level
    bin_ref.fetch_add(1, cuda::memory_order_relaxed);
  }
}
