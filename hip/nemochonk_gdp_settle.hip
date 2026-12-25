// A verification's kept rows applied to the session's GDP states and
// histories outside a pass (see GdpReplay in nemochonk_kernels.hpp).
// Compiled without -ffast-math, like nemochonk_kernels.hip: the updates are
// the verification's, bit for bit.
#include <hip/hip_runtime.h>

#include <stdexcept>

#include "hip/nemochonk_kernels_common.hpp"

namespace gufo::models::nemochonk::hipk {

namespace {

/// GdpSettle: grid (waves of a block's conv groups and recurrence slices,
/// blocks).
template<int kH>
__global__ __launch_bounds__(kWave) void GdpSettleKernel(GdpSettleList A) {
  constexpr int kCh =
      (1 + kGdpSteps) * kH * kGdpKey + kGdpSteps * kH * kGdpValue;
  constexpr int kSettleConv = kCh / kConvGroup;
  const int u = static_cast<int>(blockIdx.x), il = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  GdpReplay rp = A.replay;
  const std::size_t off = il * A.log_stride;
  rp.log.proj += off;
  rp.log.conv += off;
  rp.log.delta += off;
  rp.log.g += off;
  if (u < kSettleConv) {
    // The history moves past the replayed rows.
    float* hist = A.hist[il];
    float v[3][4];
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        v[i][c] = GdpReplayedInput<kH>(hist, rp, kCh, i - 3,
                                       u * kConvGroup + lane + 32 * c);
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        hist[i * kCh + u * kConvGroup + lane + 32 * c] = v[i][c];
    return;
  }
  const int r = u - kSettleConv;
  const int h = r / kRecurBlocksPerHead;
  const int j = r % kRecurBlocksPerHead * kRecurRowsPerBlock +
                lane / kRecurLanes;
  const int sub = lane % kRecurLanes;
  float4* st = reinterpret_cast<float4*>(
      A.state[il] + (static_cast<std::size_t>(h) * kGdpValue + j) * kGdpKey +
      sub * kRecurKeys);
  float s[kRecurKeys];
#pragma unroll
  for (int i = 0; i < kRecurKeys / 4; ++i) {
    const float4 v = st[i];
    s[4 * i] = v.x;
    s[4 * i + 1] = v.y;
    s[4 * i + 2] = v.z;
    s[4 * i + 3] = v.w;
  }
  GdpReplayRows<kH>(h, j, sub, rp, s);
#pragma unroll
  for (int i = 0; i < kRecurKeys / 4; ++i)
    st[i] = float4{s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]};
}

}  // namespace

void GdpSettle(hipStream_t s, const GdpSettleList& list) {
  if (list.n <= 0 || list.replay.n <= 0)
    return;
  const auto run = [&]<int kH>() {
    constexpr int kCh =
        (1 + kGdpSteps) * kH * kGdpKey + kGdpSteps * kH * kGdpValue;
    constexpr int kSettleWaves = kCh / kConvGroup + kH * kRecurBlocksPerHead;
    GdpSettleKernel<kH><<<dim3(kSettleWaves, list.n), kWave, 0, s>>>(list);
  };
  if (list.gdp_heads == 24)
    run.template operator()<24>();
  else if (list.gdp_heads == 12)
    run.template operator()<12>();
  else
    throw std::invalid_argument("nemochonk: unsupported GDP head count");
}

}  // namespace gufo::models::nemochonk::hipk
