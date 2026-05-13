// Extension target for CUDA-capable machines.
//
// Planned kernel split:
// 1. Pivot selection per column.
// 2. Pivot-row normalization.
// 3. Parallel row elimination.
//
// The CPU implementation in src/cuda_linear_algebra_lab/linear_algebra.py is
// the correctness oracle. GPU work should first match its reconstruction error
// before reporting any speedup.

