# References

The repository is written from first principles. These references describe
the techniques used; no source code from them was copied.

- Milakov and Gimelshein, "Online normalizer calculation for softmax",
  arXiv:1805.02867, 2018. The stable online `(maximum, sum_exp)` merge is the
  basis of the `block_online` path.
- NVIDIA, *CUDA C++ Programming Guide*: execution model, warp-level primitives
  and floating-point behavior.
- NVIDIA, *Tesla T4 Tensor Core GPU* product/datasheet information, for the
  target GPU properties recorded in `toolchain.txt`.
- Kaggle documentation and the Kaggle CLI for the free remote GPU environment
  used to run the measurements. The local development machine has no NVIDIA
  GPU.

The CPU oracle, tests, benchmark harness and CUDA kernels in this repository
are original to this project.
