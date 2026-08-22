# CuTe TOPS Compiler Support

本目录用于验证 TOPS/TopsCC 编译器路径。示例重点是确认 CuTe C++ 核心模板、
host/device 修饰、基础 TopsRuntime、kernel launch、DTE copy facade 和标量 GEMM
代码能够被 TopsCC 编译和运行。它不是 TOPS 平台的最终高性能 GEMM 实现，也暂不包含
平台专用矩阵指令适配。

## SGEMM NT

`sgemm_1.cpp` 对照 `examples/cute/maca/sgemm_1.maca` 的结构，实现一个 TOPS 版本的
基础验证用例。它使用 TOPS `tops*` runtime API，包含确定性的 host 输入、可选 CPU
reference GEMM、device kernel launch、device-to-host copy、误差检查和基础耗时输出。
考虑到 GCU 2.0 不支持 kernel 直接访问 Global/Shared 地址空间，示例当前使用包含
shared memory 的 DTE 完整流程：Global(L3) 通过 shared DTE 搬到 Shared(L2)，再通过
thread-private DTE 搬到 Private(L1) buffer，在 Private 中完成标量计算，然后按
Private(L1) -> Shared(L2) -> Global(L3) 写回。该版本使用 `1` thread/block，先建立
可运行正确性基线。DTE 调用已经封装成类似 TMA 的 CuTe 风格：

```cpp
auto dte_g2s = make_dte_copy(GCU300_DTE_G2S{}, gmem_tensor, smem_tensor);
copy(dte_g2s.with(dte.shared()),
     dte_g2s.partition_S(gmem_tensor),
     dte_g2s.partition_D(smem_tensor));
```

第一版 `partition_S` / `partition_D` 只保留接口形态并返回原 tensor，底层 DTE copy
按 `data()` 和 `size()` 生成 contiguous `tops::mdspan`。后续 tiled TOPS GEMM 需要在
这个接口下继续补齐 layout 到 DTE mdspan 的映射。

## 已知差异和兼容记录

- TopsCC 使用 `-arch=gcu300` 指定目标，不能写成 `-arch gcu300`。
- TopsCC 文档明确的内建宏是 `__TOPS_DEVICE_COMPILE__` 和 `__GCU_ARCH__`，当前
  CuTe/CUTLASS 兼容分支只依赖这两个宏，不额外要求用户传 `-D` 开关。
- gcu300 实机运行 MACA/CUDA 教程配置时，`16x16=256` threads/block 会被 runtime
  拒绝。错误中显示 `Block Dims params: (256, 1, 1)` 且 `limit=12`。
- 将 TOPS 示例降到 `4x2=8` threads/block 和 `32x32x8` CTA tile 后，实机运行仍在
  kernel 内触发 `Sip exception`。该失败配置需要后续继续拆分定位 shared memory、
  `local_partition`、`__syncthreads()` 和每线程 accumulator 规模。
- GCU 2.0 不支持 kernel 直接访问 Global/Shared 地址空间。直接读写 `A/B/C` global
  指针的 baseline 也会触发 `Sip exception`，因此完整 TOPS kernel 必须通过 DTE 将
  Global/Shared 数据搬到 Private(L1) 后再计算。
- 使用 shared DTE 时，一个 Block 中只有一个 Thread 可以做 L3->L2 或 L2->L3 搬运。
  因此本示例先使用 `1` thread/block 的 DTE 标量 kernel，显式覆盖
  Global(L3)->Shared(L2)->Private(L1)->Shared(L2)->Global(L3) 完整链路。该配置用于
  验证编译器、runtime、DTE 搬运和基础 GEMM 正确性，不代表最终高性能 TOPS GEMM tile。
- 后续兼容处理应把 TOPS 的 launch 限制和 tile/thread layout 选择收敛到平台配置层，
  避免在更多示例或 kernel 中散落硬编码。

目标机器为 gcu300 时，直接使用 TopsCC 编译运行：

```bash
/opt/tops/bin/topscc -arch=gcu300 -std=c++17 -O3 \
  -I/path/to/cutex/include \
  -I/opt/tops/include \
  examples/cute/tops/sgemm_1.cpp \
  -ltops \
  -o cute_tops_sgemm_1

./cute_tops_sgemm_1
./cute_tops_sgemm_1 256 256 16 N T 1
./cute_tops_sgemm_1 512 512 1024 N T 1 0
```

最后一个参数控制是否执行 CPU reference 校验。省略或传 `1` 会执行正确性校验；
传 `0` 会跳过 CPU reference，更适合观察 GCU kernel timing。当前 DTE 标量基线较慢，
默认 timing iteration 为 `1`。

输出保留 CUDA tutorial 的 `CUTE_GEMM` 吞吐格式，同时增加 TOPS 路径的正确性信息：

```text
M = 128
N = 128
K = 8
C = A^N B^T
alpha=1.25 beta=0.5
result_check=enabled
Computing CPU reference...
max_abs_error=0 max_rel_error=0 at C(0,0): got=1.66992 ref=1.66992
CUTE_GEMM:     [   ...]GFlop/s  (...ms)
PASS
```

CMake 构建：

```bash
cmake -S examples/cute/tops -B build-cute-tops \
  -DCMAKE_CXX_COMPILER=/opt/tops/bin/topscc \
  -DCUTE_TOPS_ROOT=/opt/tops \
  -DCUTE_TOPS_ARCH=gcu300
cmake --build build-cute-tops --target cute_tops_sgemm_1 -v
```
