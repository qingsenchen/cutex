/***************************************************************************************************
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <tops.h>

#include <cute/algorithm/copy.hpp>
#include <cute/pointer.hpp>
#include <cute/tensor.hpp>

namespace cute
{

struct GCU300_DTE_G2S {};
struct GCU300_DTE_S2P {};
struct GCU300_DTE_P2S {};
struct GCU300_DTE_S2G {};

struct dte_context {
  tops_dte_ctx_t* shared_ctx_ = nullptr;
  tops_dte_ctx_t* private_ctx_ = nullptr;

  CUTE_HOST_DEVICE
  dte_context(tops_dte_ctx_t& shared_ctx, tops_dte_ctx_t& private_ctx)
      : shared_ctx_(&shared_ctx), private_ctx_(&private_ctx) {}

  CUTE_HOST_DEVICE
  tops_dte_ctx_t& shared() const {
    return *shared_ctx_;
  }

  CUTE_HOST_DEVICE
  tops_dte_ctx_t& private_() const {
    return *private_ctx_;
  }
};

template <class CopyOp>
struct GCU300_DTE_COPY;

template <class CopyOp>
struct GCU300_DTE_COPY_WITH_CTX {
  tops_dte_ctx_t* ctx = nullptr;
};

template <class CopyOp>
struct GCU300_DTE_COPY {
  template <class SliceCoord>
  CUTE_HOST_DEVICE constexpr
  GCU300_DTE_COPY
  get_slice(SliceCoord const&) const {
    return *this;
  }

  template <class Tensor>
  CUTE_HOST_DEVICE constexpr
  Tensor const&
  partition_S(Tensor const& tensor) const {
    return tensor;
  }

  template <class Tensor>
  CUTE_HOST_DEVICE constexpr
  Tensor&
  partition_D(Tensor& tensor) const {
    return tensor;
  }

  CUTE_HOST_DEVICE constexpr
  GCU300_DTE_COPY_WITH_CTX<CopyOp>
  with(tops_dte_ctx_t& ctx) const {
    return {&ctx};
  }
};

template <class CopyOp,
          class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE constexpr
GCU300_DTE_COPY<CopyOp>
make_dte_copy(CopyOp,
              Tensor<SrcEngine, SrcLayout> const&,
              Tensor<DstEngine, DstLayout> const&)
{
  return {};
}

namespace detail {

template <class CopyOp, class SrcEngine, class DstEngine>
struct is_gcu300_dte_direction : false_type {};

template <class SrcEngine, class DstEngine>
struct is_gcu300_dte_direction<GCU300_DTE_G2S, SrcEngine, DstEngine>
    : bool_constant<is_gmem<SrcEngine>::value && is_smem<DstEngine>::value> {};

template <class SrcEngine, class DstEngine>
struct is_gcu300_dte_direction<GCU300_DTE_S2P, SrcEngine, DstEngine>
    : bool_constant<is_smem<SrcEngine>::value && is_rmem<DstEngine>::value> {};

template <class SrcEngine, class DstEngine>
struct is_gcu300_dte_direction<GCU300_DTE_P2S, SrcEngine, DstEngine>
    : bool_constant<is_rmem<SrcEngine>::value && is_smem<DstEngine>::value> {};

template <class SrcEngine, class DstEngine>
struct is_gcu300_dte_direction<GCU300_DTE_S2G, SrcEngine, DstEngine>
    : bool_constant<is_smem<SrcEngine>::value && is_gmem<DstEngine>::value> {};

template <class Engine>
CUTE_HOST_DEVICE constexpr
auto
gcu300_dte_space()
{
  if constexpr (is_gmem<Engine>::value) {
    return tops::Global;
  } else if constexpr (is_smem<Engine>::value) {
    return tops::Shared;
  } else {
    static_assert(is_rmem<Engine>::value, "GCU300 DTE copy expects gmem, smem, or rmem tensors.");
    return tops::Private;
  }
}

} // namespace detail

template <class CopyOp,
          class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE
void
copy(GCU300_DTE_COPY_WITH_CTX<CopyOp> const& dte,
     Tensor<SrcEngine, SrcLayout>     const& src,
     Tensor<DstEngine, DstLayout>          & dst)
{
  static_assert(detail::is_gcu300_dte_direction<CopyOp, SrcEngine, DstEngine>::value,
                "Unsupported GCU300 DTE copy direction.");

  auto src_ptr = raw_pointer_cast(src.data());
  auto dst_ptr = raw_pointer_cast(dst.data());

  tops::mdspan src_mdspan(detail::gcu300_dte_space<SrcEngine>(), src_ptr, int(size(src)));
  tops::mdspan dst_mdspan(detail::gcu300_dte_space<DstEngine>(), dst_ptr, int(size(dst)));
  tops::memcpy(*dte.ctx, dst_mdspan, src_mdspan);
}

template <class CopyOp,
          class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE
void
copy(GCU300_DTE_COPY_WITH_CTX<CopyOp> const& dte,
     Tensor<SrcEngine, SrcLayout>     const& src,
     Tensor<DstEngine, DstLayout>         && dst)
{
  return copy(dte, src, dst);
}

} // namespace cute
