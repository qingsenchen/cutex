/***************************************************************************************************
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#include <tops/tops_runtime.h>
#include <tops.h>

#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/arch/copy.hpp>
#include <cute/atom/copy_traits_gcu300_dte.hpp>
#include <cute/util/debug.hpp>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void
check_tops(topsError_t error, char const* expr, char const* file, int line)
{
  if (error != topsSuccess) {
    std::fprintf(stderr, "<%s:%d> %s: TOPS error %d\n",
                 file, line, expr, static_cast<int>(error));
    std::exit(1);
  }
}

#define CUTE_TOPS_CHECK(expr) check_tops((expr), #expr, __FILE__, __LINE__)

template <class T>
struct device_allocation {
  T* ptr = nullptr;

  explicit device_allocation(std::size_t count) {
    CUTE_TOPS_CHECK(topsMalloc(&ptr, count * sizeof(T)));
  }

  ~device_allocation() {
    if (ptr != nullptr) {
      topsError_t status = topsFree(ptr);
      if (status != topsSuccess) {
        std::fprintf(stderr, "topsFree failed in device_allocation destructor: TOPS error %d\n",
                     static_cast<int>(status));
      }
    }
  }

  device_allocation(device_allocation const&) = delete;
  device_allocation& operator=(device_allocation const&) = delete;
};

} // namespace

__global__ static
void
gemm_device(int m, int n, int k,
            float alpha,
            float* A, int ldA,
            float* B, int ldB,
            float beta,
            float      * C, int ldC)
{
  using namespace cute;

  // GCU 2.0 kernels cannot directly dereference Global/Shared addresses.
  // Keep this correctness baseline on the required path:
  // Global(L3) -> DTE -> Shared(L2) -> DTE -> Private(L1)
  // -> compute -> DTE -> Shared(L2) -> DTE -> Global(L3).
  __shared_dte__ tops_dte_ctx_t shared_ctx;
  tops::dte_scope shared_scope(shared_ctx);

  tops_dte_ctx_t private_ctx;
  tops::dte_scope private_scope(private_ctx);
  dte_context dte(shared_ctx, private_ctx);

  __shared__ float a_shared[1];
  __shared__ float b_shared[1];
  __shared__ float c_shared[1];

  __valigned__ float a_buffer[1];
  __valigned__ float b_buffer[1];
  __valigned__ float c_buffer[1];

  Tensor a_l2 = make_tensor(make_smem_ptr(a_shared), make_shape(Int<1>{}));
  Tensor b_l2 = make_tensor(make_smem_ptr(b_shared), make_shape(Int<1>{}));
  Tensor c_l2 = make_tensor(make_smem_ptr(c_shared), make_shape(Int<1>{}));

  Tensor a_private = make_tensor(make_rmem_ptr(a_buffer), make_shape(Int<1>{}));
  Tensor b_private = make_tensor(make_rmem_ptr(b_buffer), make_shape(Int<1>{}));
  Tensor c_private = make_tensor(make_rmem_ptr(c_buffer), make_shape(Int<1>{}));

  auto dte_g2s_a = make_dte_copy(GCU300_DTE_G2S{}, make_tensor(make_gmem_ptr(A), make_shape(Int<1>{})), a_l2);
  auto dte_g2s_b = make_dte_copy(GCU300_DTE_G2S{}, make_tensor(make_gmem_ptr(B), make_shape(Int<1>{})), b_l2);
  auto dte_s2p_a = make_dte_copy(GCU300_DTE_S2P{}, a_l2, a_private);
  auto dte_s2p_b = make_dte_copy(GCU300_DTE_S2P{}, b_l2, b_private);
  auto dte_g2s_c = make_dte_copy(GCU300_DTE_G2S{}, make_tensor(make_gmem_ptr(C), make_shape(Int<1>{})), c_l2);
  auto dte_s2p_c = make_dte_copy(GCU300_DTE_S2P{}, c_l2, c_private);
  auto dte_p2s_c = make_dte_copy(GCU300_DTE_P2S{}, c_private, c_l2);
  auto dte_s2g_c = make_dte_copy(GCU300_DTE_S2G{}, c_l2, make_tensor(make_gmem_ptr(C), make_shape(Int<1>{})));

  int linear = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  int stride = int(blockDim.x) * int(gridDim.x);
  int total = m * n;

  for (int idx = linear; idx < total; idx += stride) {
    int row = idx % m;
    int col = idx / m;
    float accum = 0.0f;

    for (int kk = 0; kk < k; ++kk) {
      Tensor a_global = make_tensor(make_gmem_ptr(A + row + kk * ldA), make_shape(Int<1>{}));
      Tensor b_global = make_tensor(make_gmem_ptr(B + col + kk * ldB), make_shape(Int<1>{}));

      copy(dte_g2s_a.with(dte.shared()),
           dte_g2s_a.partition_S(a_global),
           dte_g2s_a.partition_D(a_l2));
      copy(dte_g2s_b.with(dte.shared()),
           dte_g2s_b.partition_S(b_global),
           dte_g2s_b.partition_D(b_l2));
      copy(dte_s2p_a.with(dte.private_()),
           dte_s2p_a.partition_S(a_l2),
           dte_s2p_a.partition_D(a_private));
      copy(dte_s2p_b.with(dte.private_()),
           dte_s2p_b.partition_S(b_l2),
           dte_s2p_b.partition_D(b_private));

      accum += a_buffer[0] * b_buffer[0];
    }

    Tensor c_global = make_tensor(make_gmem_ptr(C + row + col * ldC), make_shape(Int<1>{}));
    copy(dte_g2s_c.with(dte.shared()),
         dte_g2s_c.partition_S(c_global),
         dte_g2s_c.partition_D(c_l2));
    copy(dte_s2p_c.with(dte.private_()),
         dte_s2p_c.partition_S(c_l2),
         dte_s2p_c.partition_D(c_private));
    c_buffer[0] = alpha * accum + beta * c_buffer[0];
    copy(dte_p2s_c.with(dte.private_()),
         dte_p2s_c.partition_S(c_private),
         dte_p2s_c.partition_D(c_l2));
    copy(dte_s2g_c.with(dte.shared()),
         dte_s2g_c.partition_S(c_l2),
         dte_s2g_c.partition_D(c_global));
  }
}

void
gemm_nt(int m, int n, int k,
        float alpha,
        float* A, int ldA,
        float* B, int ldB,
        float beta,
        float      * C, int ldC)
{
  int threads_per_block = 1;
  int total = m * n;
  int blocks = std::min((total + threads_per_block - 1) / threads_per_block, 65536);

  dim3 dimBlock(threads_per_block);
  dim3 dimGrid(blocks);
  gemm_device<<<dimGrid, dimBlock>>>
      (m, n, k,
       alpha, A, ldA,
       B, ldB,
       beta, C, ldC);
}

void
gemm(char transA, char transB, int m, int n, int k,
     float alpha,
     float* A, int ldA,
     float* B, int ldB,
     float beta,
     float      * C, int ldC)
{
  if (transA == 'N' && transB == 'T') {
    return gemm_nt(m, n, k, alpha, A, ldA, B, ldB, beta, C, ldC);
  }

  assert(false && "Only NT GEMM is implemented for the TOPS sgemm_1 example");
}

namespace {

float
init_a(int m, int k)
{
  int value = ((m * 13 + k * 7) % 17) - 8;
  return float(value) * 0.125f;
}

float
init_b(int n, int k)
{
  int value = ((n * 5 - k * 11) % 19) - 9;
  return float(value) * 0.0625f;
}

float
init_c(int m, int n)
{
  int value = ((m * 3 + n * 2) % 11) - 5;
  return float(value) * 0.03125f;
}

void
reference_nt(int m, int n, int k,
             float alpha,
             std::vector<float> const& A, int ldA,
             std::vector<float> const& B, int ldB,
             float beta,
             std::vector<float> const& C_in,
             std::vector<float>& C_ref, int ldC)
{
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      float accum = 0.0f;
      for (int kk = 0; kk < k; ++kk) {
        accum += A[row + kk * ldA] * B[col + kk * ldB];
      }
      C_ref[row + col * ldC] = alpha * accum + beta * C_in[row + col * ldC];
    }
  }
}

} // namespace

int
main(int argc, char** argv)
{
  int m = 128;
  int n = 128;
  int k = 8;
  char transA = 'N';
  char transB = 'T';
  int timing_iterations = 1;
  bool check_result = true;

  if (argc >= 2) { m = std::atoi(argv[1]); }
  if (argc >= 3) { n = std::atoi(argv[2]); }
  if (argc >= 4) { k = std::atoi(argv[3]); }
  if (argc >= 5) { transA = argv[4][0]; }
  if (argc >= 6) { transB = argv[5][0]; }
  if (argc >= 7) { timing_iterations = std::max(1, std::atoi(argv[6])); }
  if (argc >= 8) { check_result = std::atoi(argv[7]) != 0; }

  if (transA != 'N' || transB != 'T') {
    std::fprintf(stderr, "This TOPS sgemm_1 example currently implements only transA=N transB=T.\n");
    return 2;
  }

  if (m <= 0 || n <= 0 || k <= 0) {
    std::fprintf(stderr, "This sgemm_1 NT check expects positive M, N, and K.\n");
    return 2;
  }

  CUTE_TOPS_CHECK(topsSetDevice(0));

  int ldA = m;
  int ldB = n;
  int ldC = m;
  float alpha = 1.25f;
  float beta = 0.5f;

  std::printf("M = %d\n", m);
  std::printf("N = %d\n", n);
  std::printf("K = %d\n", k);
  std::printf("C = A^%c B^%c\n", transA, transB);
  std::printf("alpha=%g beta=%g\n", double(alpha), double(beta));
  std::printf("result_check=%s\n", check_result ? "enabled" : "disabled");
  std::fflush(stdout);

  std::vector<float> h_A(std::size_t(ldA) * std::size_t(k));
  std::vector<float> h_B(std::size_t(ldB) * std::size_t(k));
  std::vector<float> h_C(std::size_t(ldC) * std::size_t(n));
  std::vector<float> h_C_initial(h_C.size());
  std::vector<float> h_C_reference(h_C.size());

  for (int kk = 0; kk < k; ++kk) {
    for (int row = 0; row < m; ++row) {
      h_A[row + kk * ldA] = init_a(row, kk);
    }
    for (int col = 0; col < n; ++col) {
      h_B[col + kk * ldB] = init_b(col, kk);
    }
  }

  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      h_C[row + col * ldC] = init_c(row, col);
    }
  }

  h_C_initial = h_C;
  if (check_result) {
    std::printf("Computing CPU reference...\n");
    std::fflush(stdout);
    reference_nt(m, n, k, alpha, h_A, ldA, h_B, ldB, beta, h_C_initial, h_C_reference, ldC);
  }

  device_allocation<float> d_A(h_A.size());
  device_allocation<float> d_B(h_B.size());
  device_allocation<float> d_C(h_C.size());

  CUTE_TOPS_CHECK(topsMemcpy(d_A.ptr, h_A.data(), h_A.size() * sizeof(float), topsMemcpyHostToDevice));
  CUTE_TOPS_CHECK(topsMemcpy(d_B.ptr, h_B.data(), h_B.size() * sizeof(float), topsMemcpyHostToDevice));
  CUTE_TOPS_CHECK(topsMemcpy(d_C.ptr, h_C.data(), h_C.size() * sizeof(float), topsMemcpyHostToDevice));

  gemm(transA, transB, m, n, k,
       alpha, d_A.ptr, ldA,
       d_B.ptr, ldB,
       beta, d_C.ptr, ldC);

  CUTE_TOPS_CHECK(topsGetLastError());
  CUTE_TOPS_CHECK(topsDeviceSynchronize());

  float max_abs_error = 0.0f;
  float max_rel_error = 0.0f;
  int max_index = 0;
  bool passed = true;

  if (check_result) {
    CUTE_TOPS_CHECK(topsMemcpy(h_C.data(), d_C.ptr, h_C.size() * sizeof(float), topsMemcpyDeviceToHost));

    for (std::size_t i = 0; i < h_C.size(); ++i) {
      float abs_error = std::abs(h_C[i] - h_C_reference[i]);
      float rel_error = abs_error / std::max(1.0f, std::abs(h_C_reference[i]));
      if (abs_error > max_abs_error) {
        max_abs_error = abs_error;
        max_index = int(i);
      }
      max_rel_error = std::max(max_rel_error, rel_error);
    }

    float tolerance = 1.0e-4f * std::max(1, k);
    passed = max_abs_error <= tolerance || max_rel_error <= 1.0e-4f;
  }

  if (check_result) {
    int row = max_index % ldC;
    int col = max_index / ldC;
    std::printf("max_abs_error=%g max_rel_error=%g at C(%d,%d): got=%g ref=%g\n",
                double(max_abs_error), double(max_rel_error), row, col,
                double(h_C[std::size_t(max_index)]), double(h_C_reference[std::size_t(max_index)]));
  } else {
    std::printf("max_abs_error=skipped max_rel_error=skipped\n");
  }

  CUTE_TOPS_CHECK(topsMemcpy(d_C.ptr, h_C_initial.data(), h_C_initial.size() * sizeof(float), topsMemcpyHostToDevice));
  CUTE_TOPS_CHECK(topsDeviceSynchronize());

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < timing_iterations; ++i) {
    gemm(transA, transB, m, n, k,
         alpha, d_A.ptr, ldA,
         d_B.ptr, ldB,
         beta, d_C.ptr, ldC);
  }
  CUTE_TOPS_CHECK(topsGetLastError());
  CUTE_TOPS_CHECK(topsDeviceSynchronize());
  auto stop = std::chrono::steady_clock::now();

  double elapsed = std::chrono::duration<double>(stop - start).count();
  double cute_time = elapsed / double(timing_iterations);
  double gflops = (2.0 * double(m) * double(n) * double(k)) * 1.0e-9;
  std::printf("CUTE_GEMM:     [%6.1f]GFlop/s  (%6.4f)ms\n",
              gflops / cute_time, cute_time * 1000.0);
  std::printf("%s\n", passed ? "PASS" : "FAIL");

  return passed ? 0 : 1;
}
