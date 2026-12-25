// GPU unit tests for NemoChonk Nano TP=2 packed BF16 all-reduce kernels:
// IEEE-754 RNE edge cases (NaN/Inf/subnormals/ties-to-even/overflow/-0),
// padded-row stripping, exact rank-to-rank commutativity, failed_value
// short-circuit, and launch-wrapper defensive validation. No model required.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "hip/nemochonk_kernels.hpp"

namespace {

namespace hipk = gufo::models::nemochonk::hipk;

int g_failures = 0;

void CheckHip(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(e));
    std::exit(2);
  }
}

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

#define CHECK_THROWS(expr)                                            \
  do {                                                                \
    bool threw = false;                                               \
    try {                                                             \
      (void)(expr);                                                   \
    } catch (const std::invalid_argument&) {                          \
      threw = true;                                                   \
    } catch (...) {                                                   \
      std::fprintf(stderr, "%s:%d: wrong exception: %s\n", __FILE__,  \
                   __LINE__, #expr);                                  \
      ++g_failures;                                                   \
      threw = true;                                                   \
    }                                                                 \
    if (!threw) {                                                     \
      std::fprintf(stderr, "%s:%d: expected invalid_argument: %s\n",  \
                   __FILE__, __LINE__, #expr);                        \
      ++g_failures;                                                   \
    }                                                                 \
  } while (false)

std::uint16_t HostBf16Rne(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u)
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  const std::uint32_t lsb = (u >> 16) & 1u;
  return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float HostBf16ToFloat(std::uint16_t h) {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

float BitsToFloat(std::uint32_t u) {
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

std::uint32_t FloatToBits(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

void TestBf16StageAndCommutativity() {
  constexpr int kRows = 128;
  constexpr int kCols = 3072;
  constexpr int kLd = 3136;  // padded stride as in Scratch::upd
  constexpr std::uint64_t kFailed = ~std::uint64_t{0};

  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 3.0f);
  std::vector<float> h_r0(static_cast<std::size_t>(kRows) * kLd, 1234.5f);
  std::vector<float> h_r1(static_cast<std::size_t>(kRows) * kLd, -9876.5f);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      h_r0[static_cast<std::size_t>(r) * kLd + c] = norm(rng);
      h_r1[static_cast<std::size_t>(r) * kLd + c] = norm(rng);
    }
  }
  // Inject IEEE-754 edge cases into row 0 (both ranks).
  const std::uint32_t edges[] = {
      0x00000000u,  // +0
      0x80000000u,  // -0
      0x00008000u,  // subnormal tie to even -> 0x0000
      0x00018000u,  // subnormal tie to even -> 0x0002
      0x007F8000u,  // subnormal rounding into normal -> 0x0080
      0x3F808000u,  // 1.0 + half-ULP -> tie to even (1.0)
      0x3F818000u,  // 1.0 + 1.5 ULP -> tie to even (round up)
      0x7F7F7FFFu,  // max finite BF16 without overflow -> 0x7F7F
      0x7F7F8000u,  // overflow to +Inf -> 0x7F80
      0x7F800000u,  // +Inf
      0xFF800000u,  // -Inf
      0x7F800001u,  // low-payload sNaN -> must stay quiet NaN (not Inf!)
      0x7FC00000u,  // qNaN
      0xFFFFFFFFu,  // negative NaN with all payload bits set
      0xBF800000u,  // -1.0
      0x3F800000u,  // +1.0
  };
  for (std::size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i) {
    h_r0[i] = BitsToFloat(edges[i]);
    h_r1[i] = BitsToFloat(edges[i]);
  }
  // Cross-sign zero check: +0 + -0 == +0 on both ranks.
  h_r0[20] = BitsToFloat(0x00000000u);
  h_r1[20] = BitsToFloat(0x80000000u);

  float* d_r0 = nullptr;
  float* d_r1 = nullptr;
  std::uint16_t* d_send0 = nullptr;
  std::uint16_t* d_send1 = nullptr;
  std::uint32_t* d_arrivals = nullptr;
  std::uint64_t* d_ready = nullptr;
  std::uint64_t* d_arrived = nullptr;
  const std::size_t full_bytes = h_r0.size() * sizeof(float);
  const std::size_t pack_bytes =
      static_cast<std::size_t>(kRows) * kCols * sizeof(std::uint16_t);
  CheckHip(hipMalloc(&d_r0, full_bytes));
  CheckHip(hipMalloc(&d_r1, full_bytes));
  CheckHip(hipMalloc(&d_send0, pack_bytes));
  CheckHip(hipMalloc(&d_send1, pack_bytes));
  CheckHip(hipMalloc(&d_arrivals, sizeof(std::uint32_t)));
  CheckHip(hipMalloc(&d_ready, sizeof(std::uint64_t)));
  CheckHip(hipMalloc(&d_arrived, sizeof(std::uint64_t)));

  CheckHip(hipMemcpy(d_r0, h_r0.data(), full_bytes, hipMemcpyHostToDevice));
  CheckHip(hipMemcpy(d_r1, h_r1.data(), full_bytes, hipMemcpyHostToDevice));
  CheckHip(hipMemset(d_arrivals, 0, sizeof(std::uint32_t)));
  CheckHip(hipMemset(d_ready, 0, sizeof(std::uint64_t)));
  CheckHip(hipMemset(d_arrived, 0, sizeof(std::uint64_t)));

  hipk::StagePartialBf16(nullptr, d_r0, d_send0, kRows, kCols, kLd, d_arrivals,
                         d_ready, d_arrived, 7u, kFailed);
  CheckHip(hipDeviceSynchronize());
  std::uint64_t ready_val = 0;
  std::uint32_t arrivals_val = 99;
  CheckHip(hipMemcpy(&ready_val, d_ready, sizeof(ready_val),
                     hipMemcpyDeviceToHost));
  CheckHip(hipMemcpy(&arrivals_val, d_arrivals, sizeof(arrivals_val),
                     hipMemcpyDeviceToHost));
  CHECK(ready_val == 7u);
  CHECK(arrivals_val == 0u);

  hipk::StagePartialBf16(nullptr, d_r1, d_send1, kRows, kCols, kLd, d_arrivals,
                         d_ready, d_arrived, 8u, kFailed);
  CheckHip(hipDeviceSynchronize());
  CheckHip(hipMemcpy(&ready_val, d_ready, sizeof(ready_val),
                     hipMemcpyDeviceToHost));
  CHECK(ready_val == 8u);

  // Verify packed BF16 values match exact IEEE-754 RNE on host.
  std::vector<std::uint16_t> h_send0(static_cast<std::size_t>(kRows) * kCols);
  CheckHip(hipMemcpy(h_send0.data(), d_send0, pack_bytes, hipMemcpyDeviceToHost));
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const std::uint16_t want =
          HostBf16Rne(h_r0[static_cast<std::size_t>(r) * kLd + c]);
      const std::uint16_t got = h_send0[static_cast<std::size_t>(r) * kCols + c];
      if (got != want) {
        std::fprintf(stderr, "BF16 mismatch at (%d,%d): got=0x%04x want=0x%04x\n",
                     r, c, got, want);
        ++g_failures;
        break;
      }
    }
  }
  // Confirm low-payload sNaN stayed quiet NaN (not Inf).
  CHECK((h_send0[11] & 0x7FFFu) > 0x7F80u);

  // Rank 0 adds peer (d_send1); Rank 1 adds peer (d_send0).
  hipk::AddPeerPartialBf16(nullptr, d_send1, d_r0, kRows, kCols, kLd);
  hipk::AddPeerPartialBf16(nullptr, d_send0, d_r1, kRows, kCols, kLd);
  CheckHip(hipDeviceSynchronize());

  std::vector<float> out0(h_r0.size());
  std::vector<float> out1(h_r1.size());
  CheckHip(hipMemcpy(out0.data(), d_r0, full_bytes, hipMemcpyDeviceToHost));
  CheckHip(hipMemcpy(out1.data(), d_r1, full_bytes, hipMemcpyDeviceToHost));

  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const std::size_t idx = static_cast<std::size_t>(r) * kLd + c;
      const float expected =
          HostBf16ToFloat(HostBf16Rne(h_r0[idx])) +
          HostBf16ToFloat(HostBf16Rne(h_r1[idx]));
      if (std::isnan(expected)) {
        CHECK(std::isnan(out0[idx]) && std::isnan(out1[idx]));
      } else {
        if (FloatToBits(out0[idx]) != FloatToBits(out1[idx]) ||
            FloatToBits(out0[idx]) != FloatToBits(expected)) {
          std::fprintf(stderr,
                       "Commutativity mismatch at (%d,%d): r0=0x%08x r1=0x%08x "
                       "want=0x%08x\n",
                       r, c, FloatToBits(out0[idx]), FloatToBits(out1[idx]),
                       FloatToBits(expected));
          ++g_failures;
          break;
        }
      }
    }
    // Padding columns [kCols..kLd) must remain completely untouched.
    for (int c = kCols; c < kLd; ++c) {
      const std::size_t idx = static_cast<std::size_t>(r) * kLd + c;
      if (out0[idx] != 1234.5f || out1[idx] != -9876.5f) {
        std::fprintf(stderr, "Padding clobbered at (%d,%d)\n", r, c);
        ++g_failures;
        break;
      }
    }
  }

  // Verify failed_value short-circuits without updating ready.
  CheckHip(hipMemcpy(d_arrived, &kFailed, sizeof(kFailed),
                     hipMemcpyHostToDevice));
  hipk::StagePartialBf16(nullptr, d_r0, d_send0, kRows, kCols, kLd, d_arrivals,
                         d_ready, d_arrived, 99u, kFailed);
  CheckHip(hipDeviceSynchronize());
  CheckHip(hipMemcpy(&ready_val, d_ready, sizeof(ready_val),
                     hipMemcpyDeviceToHost));
  CHECK(ready_val == 8u);

  // Defensive validation checks on launch wrappers.
  CHECK_THROWS(hipk::StagePartialBf16(nullptr, d_r0, d_send0, -1, kCols, kLd,
                                      d_arrivals, d_ready, d_arrived, 1u,
                                      kFailed));
  CHECK_THROWS(hipk::StagePartialBf16(nullptr, d_r0, d_send0, 1, 3070, kLd,
                                      d_arrivals, d_ready, d_arrived, 1u,
                                      kFailed));
  CHECK_THROWS(hipk::StagePartialBf16(nullptr, d_r0, d_send0, 1, kCols, 3068,
                                      d_arrivals, d_ready, d_arrived, 1u,
                                      kFailed));
  CHECK_THROWS(hipk::StagePartialBf16(nullptr, d_r0 + 1, d_send0, 1, kCols, kLd,
                                      d_arrivals, d_ready, d_arrived, 1u,
                                      kFailed));
  CHECK_THROWS(hipk::StagePartialBf16(nullptr, d_r0, d_send0 + 1, 1, kCols, kLd,
                                      d_arrivals, d_ready, d_arrived, 1u,
                                      kFailed));
  CHECK_THROWS(hipk::AddPeerPartialBf16(nullptr, d_send0, d_r0, -1, kCols, kLd));
  CHECK_THROWS(hipk::AddPeerPartialBf16(nullptr, d_send0, d_r0, 1, 3070, kLd));
  CHECK_THROWS(hipk::AddPeerPartialBf16(nullptr, d_send0, d_r0 + 1, 1, kCols, kLd));
  CHECK_THROWS(hipk::GdpGateNorm(nullptr, d_r0, d_r0, kLd, d_r0, 1, 1e-6f, kLd,
                                 nullptr, 13));
  CHECK_THROWS(hipk::Attention(nullptr, d_r0, kLd, nullptr, nullptr, 0, 1,
                               nullptr, nullptr, 0, d_r0, kLd, nullptr, 0, 0));

  for (void* p : {static_cast<void*>(d_r0), static_cast<void*>(d_r1),
                  static_cast<void*>(d_send0), static_cast<void*>(d_send1),
                  static_cast<void*>(d_arrivals), static_cast<void*>(d_ready),
                  static_cast<void*>(d_arrived)})
    CheckHip(hipFree(p));
}

/// Decode and verify exchange 1 to 16 rows: a row's sum has the same bits
/// whether its pass exchanges it alone or among others, for both widths the
/// engine sums (upd with row padding, the packed latent).
void TestBf16RowsStandAlone() {
  constexpr int kRows = 16;
  constexpr std::uint64_t kFailed = ~std::uint64_t{0};
  struct Shape {
    int cols, ld;
  };
  for (const Shape shape : {Shape{3072, 3136}, Shape{768, 768}}) {
    const auto [cols, ld] = shape;
    const std::size_t floats = static_cast<std::size_t>(kRows) * ld;
    const std::size_t packed =
        static_cast<std::size_t>(kRows) * cols * sizeof(std::uint16_t);
    std::mt19937 rng(static_cast<unsigned>(cols));
    std::normal_distribution<float> norm(0.0f, 3.0f);
    std::vector<float> own(floats, 0.5f), peer(floats, 0.25f);
    for (std::size_t i = 0; i < floats; ++i) {
      if (static_cast<int>(i % static_cast<std::size_t>(ld)) >= cols)
        continue;
      own[i] = norm(rng);
      peer[i] = norm(rng);
    }
    float *d_own = nullptr, *d_peer = nullptr;
    std::uint16_t* d_send = nullptr;
    std::uint32_t* d_arrivals = nullptr;
    std::uint64_t *d_ready = nullptr, *d_arrived = nullptr;
    CheckHip(hipMalloc(&d_own, floats * sizeof(float)));
    CheckHip(hipMalloc(&d_peer, floats * sizeof(float)));
    CheckHip(hipMalloc(&d_send, packed));
    CheckHip(hipMalloc(&d_arrivals, sizeof(std::uint32_t)));
    CheckHip(hipMalloc(&d_ready, sizeof(std::uint64_t)));
    CheckHip(hipMalloc(&d_arrived, sizeof(std::uint64_t)));
    CheckHip(hipMemset(d_arrivals, 0, sizeof(std::uint32_t)));
    CheckHip(hipMemset(d_arrived, 0, sizeof(std::uint64_t)));
    CheckHip(hipMemcpy(d_peer, peer.data(), floats * sizeof(float),
                       hipMemcpyHostToDevice));
    std::vector<float> want;
    std::uint64_t value = 0;
    for (const int step : {1, 2, 3, 4, 6, 16}) {
      CheckHip(hipMemcpy(d_own, own.data(), floats * sizeof(float),
                         hipMemcpyHostToDevice));
      for (int r = 0; r < kRows; r += step) {
        const int n = std::min(step, kRows - r);
        const std::size_t at = static_cast<std::size_t>(r) * ld;
        hipk::StagePartialBf16(nullptr, d_peer + at, d_send, n, cols, ld,
                               d_arrivals, d_ready, d_arrived, ++value,
                               kFailed);
        hipk::AddPeerPartialBf16(nullptr, d_send, d_own + at, n, cols, ld);
      }
      CheckHip(hipDeviceSynchronize());
      std::uint64_t ready = 0;
      CheckHip(
          hipMemcpy(&ready, d_ready, sizeof(ready), hipMemcpyDeviceToHost));
      CHECK(ready == value);
      std::vector<float> got(floats);
      CheckHip(hipMemcpy(got.data(), d_own, floats * sizeof(float),
                         hipMemcpyDeviceToHost));
      if (want.empty())
        want = got;
      CHECK(std::memcmp(got.data(), want.data(), floats * sizeof(float)) == 0);
      for (std::size_t i = 0; i < floats; ++i) {
        const bool pad =
            static_cast<int>(i % static_cast<std::size_t>(ld)) >= cols;
        const float expected = pad ? own[i]
                                   : HostBf16ToFloat(HostBf16Rne(own[i])) +
                                         HostBf16ToFloat(HostBf16Rne(peer[i]));
        if (FloatToBits(got[i]) != FloatToBits(expected)) {
          std::fprintf(stderr, "width %d, %d rows at once: float %zu differs\n",
                       cols, step, i);
          ++g_failures;
          break;
        }
      }
    }
    for (void* p : {static_cast<void*>(d_own), static_cast<void*>(d_peer),
                    static_cast<void*>(d_send), static_cast<void*>(d_arrivals),
                    static_cast<void*>(d_ready), static_cast<void*>(d_arrived)})
      CheckHip(hipFree(p));
  }
}

}  // namespace

int main() {
  TestBf16StageAndCommutativity();
  TestBf16RowsStandAlone();
  if (g_failures != 0) {
    std::fprintf(stderr, "nemochonk_tp_kernels_test: %d failure(s)\n",
                 g_failures);
    return 1;
  }
  std::printf("nemochonk_tp_kernels_test: ok\n");
  return 0;
}
