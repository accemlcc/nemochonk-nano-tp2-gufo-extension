// The GDP recurrence of prompt passes (GdpRecurPrefill) against the plain one
// (GdpRecur), bit for bit: outputs, final state and captured states, on random
// inputs, for row counts around its 8-token stages. A changed input must be
// found, so the comparison itself is checked. No model.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "hip/nemochonk_kernels.hpp"
#include "nemochonk_config.hpp"

namespace {

namespace hipk = gufo::models::nemochonk::hipk;
using C = gufo::models::nemochonk::Config;

constexpr int kMaxRows = 333;

void Check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(2);
  }
}

float* Device(const std::vector<float>& v) {
  float* p = nullptr;
  Check(hipMalloc(&p, v.size() * sizeof(float)));
  Check(
      hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
  return p;
}

std::vector<float> Host(const float* p, std::size_t n) {
  std::vector<float> v(n);
  Check(hipMemcpy(v.data(), p, n * sizeof(float), hipMemcpyDeviceToHost));
  return v;
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Result {
  std::vector<float> out, state, captured;
};

}  // namespace

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal;
  const auto random = [&](std::size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v)
      x = normal(rng) * scale;
    return v;
  };
  const std::size_t rows = kMaxRows;
  int failures = 0;
  for (const int gdp_heads : {static_cast<int>(C::kGdpHeads), 12}) {
    const std::size_t heads = static_cast<std::size_t>(gdp_heads);
    const std::size_t channels =
        ((1 + C::kGdpSteps) * C::kGdpKey + C::kGdpSteps * C::kGdpValue) * heads;
    const std::size_t beta_cols = C::kGdpSteps * heads;
    const int ldo = gdp_heads * static_cast<int>(C::kGdpValue) + 64;
    const std::size_t state_floats = heads * C::kGdpValue * C::kGdpKey;

    // Unit-norm keys on average, factors around 1, a slow decay (g its log).
    std::vector<float> conv = random(rows * channels, 0.09f);
    std::vector<float> g = random(rows * heads, 0.02f);
    for (float& x : g)
      x = -std::abs(x);
    float* const d_conv = Device(conv);
    float* const d_beta = Device(random(rows * beta_cols, 1.0f));
    float* const d_g = Device(g);
    const std::vector<float> state0 = random(state_floats, 1.0f);
    float* const d_state = Device(state0);
    float* const d_out = Device(std::vector<float>(rows * ldo));
    float* const d_cap = Device(std::vector<float>(2 * state_floats));

    const auto run = [&](auto recur, int n, bool capture) {
      Check(hipMemcpy(d_state, state0.data(), state_floats * sizeof(float),
                      hipMemcpyHostToDevice));
      Check(hipMemset(d_out, 0, rows * ldo * sizeof(float)));
      Check(hipMemset(d_cap, 0, 2 * state_floats * sizeof(float)));
      hipk::RowCaptures cap;
      cap.n = capture ? 2 : 0;
      cap.rows[0] = n / 3;
      cap.rows[1] = n / 2;
      cap.dst[0] = d_cap;
      cap.dst[1] = d_cap + state_floats;
      recur(nullptr, d_state, d_conv, d_beta, d_g, d_out, n, ldo,
            capture ? &cap : nullptr, gdp_heads);
      Check(hipDeviceSynchronize());
      return Result{Host(d_out, rows * ldo), Host(d_state, state_floats),
                    Host(d_cap, 2 * state_floats)};
    };

    const auto expect = [&](bool ok, int n, const char* what) {
      std::printf("%s: heads=%d %d rows, %s\n", ok ? "ok" : "FAIL", gdp_heads,
                  n, what);
      failures += ok ? 0 : 1;
    };
    for (const int n : {1, 2, 7, 8, 9, 16, 17, kMaxRows}) {
      const bool capture = n / 2 > n / 3;  // ascending rows
      const Result want = run(hipk::GdpRecur, n, capture);
      const Result got = run(hipk::GdpRecurPrefill, n, capture);
      expect(Same(want.out, got.out), n, "outputs");
      expect(Same(want.state, got.state), n, "state");
      if (capture)
        expect(Same(want.captured, got.captured), n, "captured states");
    }
    const Result before = run(hipk::GdpRecur, kMaxRows, false);
    conv[heads * C::kGdpKey] += 0.5f;  // a key of the first token
    Check(hipMemcpy(d_conv, conv.data(), conv.size() * sizeof(float),
                    hipMemcpyHostToDevice));
    const Result after = run(hipk::GdpRecurPrefill, kMaxRows, false);
    expect(!Same(before.out, after.out), kMaxRows, "a changed key is found");
    for (float* p : {d_conv, d_beta, d_g, d_state, d_out, d_cap})
      Check(hipFree(p));
  }
  return failures == 0 ? 0 : 1;
}
