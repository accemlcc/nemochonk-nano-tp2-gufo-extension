// Host-only unit tests for NemoChonk Nano TP=2 geometry, TP-aware component
// cache state layout, and vision prompt-context wire serialization.
// No GPU or model files required.

#include "nemochonk_tp.hpp"

#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "hip/nemochonk_prefill.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_state_layout.hpp"

namespace {

using namespace gufo::models::nemochonk;

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

#define CHECK_THROWS(expr)                                                   \
  do {                                                                       \
    bool threw = false;                                                      \
    try {                                                                    \
      (void)(expr);                                                          \
    } catch (const std::invalid_argument&) {                                 \
      threw = true;                                                          \
    } catch (...) {                                                          \
      std::fprintf(stderr, "%s:%d: unexpected exception type: %s\n",         \
                   __FILE__, __LINE__, #expr);                               \
      ++g_failures;                                                          \
      threw = true;                                                          \
    }                                                                        \
    if (!threw) {                                                            \
      std::fprintf(stderr, "%s:%d: expected invalid_argument: %s\n",         \
                   __FILE__, __LINE__, #expr);                               \
      ++g_failures;                                                          \
    }                                                                        \
  } while (false)

Config MakeNanoConfig() {
  Config c;
  c.context_length = 1048576;
  // 32 GDP + 8 MQA blocks (matching Nano's 40-block topology).
  for (int i = 0; i < 40; ++i) {
    const bool mqa = (i % 5) == 4;
    c.blocks.push_back(
        {mqa ? Mixer::kMqa : Mixer::kGdp, (i < 3 || i == 39) ? Ffn::kDense
                                                             : Ffn::kMoe});
  }
  return c;
}

void TestTpLayout() {
  const TpLayout single{0, 1};
  CHECK(single.Valid());
  CHECK(!single.distributed());
  CHECK(single.gdp_heads() == Config::kGdpHeads);
  CHECK(single.gdp_head_begin() == 0);
  CHECK(single.gdp_q() == Config::kGdpQ);
  CHECK(single.gdp_k() == Config::kGdpK);
  CHECK(single.gdp_v() == Config::kGdpV);
  CHECK(single.gdp_channels() == Config::kGdpChannels);
  CHECK(single.gdp_inner() == Config::kGdpInner);
  CHECK(single.gdp_beta() == Config::kGdpBeta);
  CHECK(single.gdp_gate_off() == static_cast<std::uint32_t>(Fused::kGdpGate));
  CHECK(single.gdp_alpha_off() == static_cast<std::uint32_t>(Fused::kGdpAlpha));
  CHECK(single.gdp_beta_off() == static_cast<std::uint32_t>(Fused::kGdpBeta));
  CHECK(single.gdp_rows() == static_cast<std::uint32_t>(Fused::kGdpRows));
  CHECK(single.mqa_heads() == Config::kHeads);
  CHECK(single.mqa_q() == Config::kQ);
  CHECK(single.mqa_k_off() == static_cast<std::uint32_t>(Fused::kMqaK));
  CHECK(single.mqa_v_off() == static_cast<std::uint32_t>(Fused::kMqaV));
  CHECK(single.mqa_idx_k_off() == static_cast<std::uint32_t>(Fused::kMqaIdxK));
  CHECK(single.mqa_rows() == static_cast<std::uint32_t>(Fused::kMqaRows));
  CHECK(single.dense_ff() == Config::kDenseFf);
  CHECK(single.expert_ff() == Config::kExpertFf);

  const TpLayout r0{0, 2};
  const TpLayout r1{1, 2};
  CHECK(r0.Valid() && r1.Valid());
  CHECK(r0.distributed() && r1.distributed());
  CHECK(!(TpLayout{1, 1}).Valid());
  CHECK(!(TpLayout{2, 2}).Valid());
  CHECK(!(TpLayout{0, 0}).Valid());
  CHECK(!(TpLayout{0, 4}).Valid());

  // Exact halving + disjoint partition coverage.
  CHECK(r0.gdp_heads() == 12 && r1.gdp_heads() == 12);
  CHECK(r0.gdp_head_begin() == 0 && r1.gdp_head_begin() == 12);
  CHECK(r0.gdp_heads() + r1.gdp_heads() == Config::kGdpHeads);
  CHECK(r0.gdp_channels() * 2 == Config::kGdpChannels);
  CHECK(r0.gdp_inner() * 2 == Config::kGdpInner);
  CHECK(r0.gdp_rows() * 2 == static_cast<std::uint32_t>(Fused::kGdpRows));
  CHECK(r0.gdp_state_floats() * 2 == single.gdp_state_floats());
  CHECK(r0.gdp_conv_floats() * 2 == single.gdp_conv_floats());

  CHECK(r0.mqa_heads() == 8 && r1.mqa_heads() == 8);
  CHECK(r0.mqa_head_begin() == 0 && r1.mqa_head_begin() == 8);
  CHECK(r0.mqa_q() == 2048);
  CHECK(r0.mqa_k_off() == 2048);
  CHECK(r0.mqa_v_off() == 2304);
  CHECK(r0.mqa_idx_k_off() == 2560);
  CHECK(r0.mqa_rows() == 2688);

  CHECK(r0.dense_ff() == 6144 && r1.dense_ff_begin() == 6144);
  CHECK(r0.expert_ff() == 2048 && r1.expert_ff_begin() == 2048);

  // Quantization / WMMA / ColGemv alignment invariants.
  CHECK(r0.expert_ff() % 128 == 0);
  CHECK(r0.dense_ff() % 512 == 0);
  CHECK(r0.expert_ff() % 512 == 0);
  CHECK(r0.gdp_channels() % 256 == 0);
  CHECK((r0.gdp_q() + r0.gdp_k()) % 256 == 0);
  // MtpInput writes [enorm(3072) | hnorm(3072)] = 6144 floats into sc.hid.
  CHECK(static_cast<std::uint32_t>(r0.ld_hid()) >= 2 * Config::kEmbd);

  // ActStride parity with hipk::ActStride.
  for (int k : {768, 1536, 2048, 3072, 4096, 6144, 12288})
    CHECK(TpLayout::ActStride(k) == hipk::ActStride(k));
}

void TestStateLayout() {
  const Config cfg = MakeNanoConfig();
  for (const bool mtp : {false, true}) {
    const StateLayout s1(cfg, mtp, 1);
    const StateLayout s2(cfg, mtp, 2);
    CHECK(s1.tp_world_size() == 1);
    CHECK(s2.tp_world_size() == 2);
    CHECK(s1.mqa_blocks() == 8 && s2.mqa_blocks() == 8);
    CHECK(s1.gdp_blocks() == 32 && s2.gdp_blocks() == 32);
    CHECK(s1.components().size() == s2.components().size());
    CHECK(s1.RowBytesPerToken() == s2.RowBytesPerToken());

    std::size_t gdp_state_checked = 0;
    std::size_t gdp_conv_checked = 0;
    for (std::size_t i = 0; i < s1.components().size(); ++i) {
      const auto& c1 = s1.components()[i];
      const auto& c2 = s2.components()[i];
      CHECK(c1.part == c2.part);
      CHECK(c1.descriptor.id == c2.descriptor.id);
      if (c1.part == Part::kGdpState) {
        CHECK(c1.descriptor.state_bytes == kGdpStateBytes);
        CHECK(c2.descriptor.state_bytes == kGdpStateBytes / 2);
        ++gdp_state_checked;
      } else if (c1.part == Part::kGdpConv) {
        CHECK(c1.descriptor.state_bytes == kGdpConvBytes);
        CHECK(c2.descriptor.state_bytes == kGdpConvBytes / 2);
        ++gdp_conv_checked;
      } else {
        CHECK(c1.descriptor.state_bytes == c2.descriptor.state_bytes);
        CHECK(c1.descriptor.row_bytes == c2.descriptor.row_bytes);
      }
    }
    CHECK(gdp_state_checked == 32);
    CHECK(gdp_conv_checked == 32);
    const std::size_t expected_saved =
        std::size_t{32} * (kGdpStateBytes / 2 + kGdpConvBytes / 2);
    CHECK(s1.PrivateBytes() - s2.PrivateBytes() == expected_saved);
  }
  CHECK_THROWS(StateLayout(cfg, false, 0));
  CHECK_THROWS(StateLayout(cfg, false, 3));
  CHECK_THROWS(StateLayout(cfg, true, 4));
}

TpWireImage MakeImage(std::size_t first, int w, int h, std::uint8_t seed) {
  TpWireImage img;
  img.first = first;
  img.grid = vision::PlanGrid(w, h);
  for (std::size_t i = 0; i < img.digest.size(); ++i)
    img.digest[i] = static_cast<std::uint8_t>(seed + i);
  img.image.width = w;
  img.image.height = h;
  img.image.rgb.resize(static_cast<std::size_t>(w) * h * 3);
  for (std::size_t i = 0; i < img.image.rgb.size(); ++i)
    img.image.rgb[i] = static_cast<std::uint8_t>((seed + i * 31) & 0xFFu);
  return img;
}

void TestPromptContextCodec() {
  // Empty input rejected on both encode and decode.
  CHECK_THROWS(EncodeTpPromptImages({}));
  {
    std::vector<std::uint8_t> empty_wire = {'N', 'C', 'P', 'C', 1, 0,
                                            0,   0,   0,   0,   0, 0};
    CHECK_THROWS(DecodeTpPromptImages(empty_wire, 4096));
  }
  // Allocation bomb: huge count in 12-byte buffer must be rejected before reserve.
  {
    std::vector<std::uint8_t> bomb = {'N', 'C', 'P', 'C', 1, 0,
                                      0,   0,   0,   0,   16, 0};  // count = 1,048,576
    CHECK_THROWS(DecodeTpPromptImages(bomb, 1048576));
  }

  // Multi-image round-trip.
  const std::vector<TpWireImage> orig = {
      MakeImage(10, 56, 28, 7),
      MakeImage(100, 84, 56, 91),
  };
  const auto bytes = EncodeTpPromptImages(orig);
  const auto decoded = DecodeTpPromptImages(bytes, 4096);
  CHECK(decoded.size() == orig.size());
  for (std::size_t i = 0; i < orig.size(); ++i) {
    CHECK(decoded[i].first == orig[i].first);
    CHECK(decoded[i].digest == orig[i].digest);
    CHECK(decoded[i].grid == orig[i].grid);
    CHECK(decoded[i].image.width == orig[i].image.width);
    CHECK(decoded[i].image.height == orig[i].image.height);
    CHECK(decoded[i].image.rgb == orig[i].image.rgb);
  }

  // Bad magic.
  {
    auto bad = bytes;
    bad[0] = 'X';
    CHECK_THROWS(DecodeTpPromptImages(bad, 4096));
  }
  // Bad version.
  {
    auto bad = bytes;
    bad[4] = 2;
    CHECK_THROWS(DecodeTpPromptImages(bad, 4096));
  }
  // Truncated.
  CHECK_THROWS(DecodeTpPromptImages(
      std::span<const std::uint8_t>(bytes).first(bytes.size() - 1), 4096));
  CHECK_THROWS(DecodeTpPromptImages(
      std::span<const std::uint8_t>(bytes).first(8), 4096));
  // Trailing bytes.
  {
    auto bad = bytes;
    bad.push_back(0);
    CHECK_THROWS(DecodeTpPromptImages(bad, 4096));
  }
  // Exceeds max_context.
  CHECK_THROWS(DecodeTpPromptImages(bytes, 105));
  // Overlapping images rejected at encode AND on manually crafted wire bytes.
  {
    const std::vector<TpWireImage> overlap = {
        MakeImage(10, 56, 28, 1),  // grid 2x1 -> 3 tokens -> [10, 13)
        MakeImage(12, 28, 28, 2),
    };
    CHECK_THROWS(EncodeTpPromptImages(overlap));
    // Craft wire with second image's `first` patched to 11 (< 13).
    auto bad = bytes;
    // Entry 0 size: 12 header + (8 + 16 + 32 + 8 + 56*28*3 = 4768) -> entry 1 at 4780.
    const std::size_t e1 = 12 + 64 + 56 * 28 * 3;
    bad[e1] = 11;
    CHECK_THROWS(DecodeTpPromptImages(bad, 4096));
  }
  // Bad grid rejected at encode AND decode.
  {
    auto img = MakeImage(10, 56, 28, 3);
    img.grid.cols = 5;
    std::vector<TpWireImage> bad_vec = {img};
    CHECK_THROWS(EncodeTpPromptImages(bad_vec));
    auto bad = bytes;
    // Header 12 + first 8 + width 4 + height 4 = offset 28 is cols.
    bad[28] = 5;
    CHECK_THROWS(DecodeTpPromptImages(bad, 4096));
  }
  // Exceeds core::kMaxImagePixels (32M pixels): 6000x6000 = 36M > 32M.
  {
    auto bad = bytes;
    // Patch width=6000 (0x1770) at offset 20, height=6000 at offset 24,
    // cols/rows to PlanGrid(6000, 6000).
    const auto g = vision::PlanGrid(6000, 6000);
    bad[20] = 0x70;
    bad[21] = 0x17;
    bad[22] = 0;
    bad[23] = 0;
    bad[24] = 0x70;
    bad[25] = 0x17;
    bad[26] = 0;
    bad[27] = 0;
    bad[28] = static_cast<std::uint8_t>(g.cols);
    bad[29] = 0;
    bad[32] = static_cast<std::uint8_t>(g.rows);
    bad[33] = 0;
    CHECK_THROWS(DecodeTpPromptImages(bad, 1048576));
  }
}

}  // namespace

int main() {
  TestTpLayout();
  TestStateLayout();
  TestPromptContextCodec();
  if (g_failures != 0) {
    std::fprintf(stderr, "nemochonk_tp_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("nemochonk_tp_test: ok\n");
  return 0;
}
