//! cytoplex-gpu: the GPU backend.
//!
//! Does: name the devices cytoplex runs on ([`Device`]), find them on this machine
//! ([`probe`], [`Devices`]) and say which operations each one has a kernel for
//! ([`Device::has_kernel`]), through one [`Backend`] interface with a CPU, a CUDA and a
//! wgpu (Metal, Vulkan, DX12) implementation (task 9.1); and run the per-cell map kernels
//! of `normalize_total` and `log1p` and the row sums and nnz of the per-cell QC metrics
//! on a GPU ([`DeviceKernels`], CubeCL, tasks 9.2 and 9.10); and PCA's sparse x dense
//! products and exact neighbours' tiled distances and top-k ([`DeviceKernels::sparse_dense`],
//! [`DeviceKernels::sparse_transposed_dense`], [`DeviceKernels::nearest_keys`], CubeCL,
//! task 9.8, on wgpu and CUDA). cuSPARSE / cuBLAS through cudarc (9.3) arrive later.
//! Does not: choose devices for plans (the `device="auto"` rules live in cytoplex-plan's
//! `device_placement.rs`), decide which steps run where, or run CPU code.
//!
//! **Features.** The GPU libraries are opt-in, so the default build and wheel link none
//! of them and the probe finds only the CPU: `wgpu` finds a Metal, Vulkan or DX12
//! adapter, `cuda` an NVIDIA GPU through the driver library loaded at run time (no CUDA
//! toolkit needed to build).
//!
//! `unsafe` is allowed here, each block with a `// SAFETY:` note.

mod backend;
mod device;
#[cfg(any(feature = "wgpu", feature = "cuda"))]
mod kernels;
#[cfg(any(feature = "wgpu", feature = "cuda"))]
mod kernels_matrix;
mod launch;
mod launch_matrix;
mod probe;

pub use backend::{
    APPROXIMATE_NEIGHBORS, Agreement, BACKENDS, Backend, Cpu, Cuda, METAL_AUTO_KERNELS, Runtime,
    Wgpu,
};
pub use device::{Device, Devices, WgpuBackend};
pub use launch::{DeviceKernels, RowValues};
pub use launch_matrix::{NEAREST_TILE_BYTES, PairSums, PairwiseKey, SparseRows};
pub use probe::probe;
