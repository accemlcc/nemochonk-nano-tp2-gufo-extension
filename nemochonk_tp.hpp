// Tensor-parallel (TP=2) partition geometry for NemoChonk Nano 95B-A7B.
//
// World size 1 reproduces the exact single-host Nano constants; world size 2
// splits every heavy dimension evenly across ranks on exact quantization and
// chunk boundaries (128-value MXFP4 chunks, 512-column Q8 ColGemv slots):
//   - Routed MoE intermediate: 4096 -> 2048 per rank (AllReduce in 768-dim latent)
//   - Shared expert intermediate: 4096 -> 2048 per rank (AllReduce in 3072-dim embd)
//   - Dense FFN intermediate: 12288 -> 6144 per rank (AllReduce in 3072-dim embd)
//   - GDP heads: 24 -> 12 per rank (AllReduce in 3072-dim embd)
//   - Sparse MQA query heads: 16 -> 8 per rank over replicated 1-head KV/indexer
//     (AllReduce in 3072-dim embd)
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <gufo/ext/image.hpp>
#include "nemochonk_config.hpp"
#include "vision/nemochonk_vision_image.hpp"

namespace gufo::models::nemochonk {

struct TpLayout {
  std::uint32_t rank{0};
  std::uint32_t world_size{1};

  /// Matches hipk::ActStride without pulling HIP headers into CPU targets.
  [[nodiscard]] static constexpr int ActStride(int k) noexcept {
    return k % 256 == 0 ? k + 64 : k;
  }

  [[nodiscard]] constexpr bool distributed() const noexcept {
    return world_size > 1;
  }
  [[nodiscard]] constexpr bool Valid() const noexcept {
    return (world_size == 1 || world_size == 2) && rank < world_size;
  }

  // GDP local geometry.
  [[nodiscard]] constexpr std::uint32_t gdp_heads() const noexcept {
    return Config::kGdpHeads / world_size;
  }
  [[nodiscard]] constexpr std::uint32_t gdp_head_begin() const noexcept {
    return rank * gdp_heads();
  }
  [[nodiscard]] constexpr std::uint32_t gdp_q() const noexcept {
    return gdp_heads() * Config::kGdpKey;
  }
  [[nodiscard]] constexpr std::uint32_t gdp_k() const noexcept {
    return Config::kGdpSteps * gdp_heads() * Config::kGdpKey;
  }
  [[nodiscard]] constexpr std::uint32_t gdp_v() const noexcept {
    return Config::kGdpSteps * gdp_heads() * Config::kGdpValue;
  }
  [[nodiscard]] constexpr std::uint32_t gdp_channels() const noexcept {
    return gdp_q() + gdp_k() + gdp_v();
  }
  [[nodiscard]] constexpr std::uint32_t gdp_inner() const noexcept {
    return gdp_heads() * Config::kGdpValue;
  }
  [[nodiscard]] constexpr std::uint32_t gdp_beta() const noexcept {
    return Config::kGdpSteps * gdp_heads();
  }
  [[nodiscard]] constexpr std::uint32_t gdp_gate_off() const noexcept {
    return gdp_channels();
  }
  [[nodiscard]] constexpr std::uint32_t gdp_alpha_off() const noexcept {
    return gdp_gate_off() + gdp_inner();
  }
  [[nodiscard]] constexpr std::uint32_t gdp_beta_off() const noexcept {
    return gdp_alpha_off() + gdp_heads();
  }
  [[nodiscard]] constexpr std::uint32_t gdp_rows() const noexcept {
    return gdp_beta_off() + gdp_beta();
  }
  [[nodiscard]] constexpr std::size_t gdp_state_floats() const noexcept {
    return static_cast<std::size_t>(gdp_heads()) * Config::kGdpValue *
           Config::kGdpKey;
  }
  [[nodiscard]] constexpr std::size_t gdp_conv_floats() const noexcept {
    return static_cast<std::size_t>(Config::kGdpConv - 1) * gdp_channels();
  }
  [[nodiscard]] constexpr std::size_t gdp_log_proj() const noexcept {
    return gdp_rows();
  }
  [[nodiscard]] constexpr std::size_t gdp_log_conv() const noexcept {
    return gdp_channels();
  }
  [[nodiscard]] constexpr std::size_t gdp_log_delta() const noexcept {
    return static_cast<std::size_t>(Config::kGdpSteps) * gdp_heads() *
           Config::kGdpValue;
  }
  [[nodiscard]] constexpr std::size_t gdp_log_g() const noexcept {
    return gdp_heads();
  }
  [[nodiscard]] constexpr int ld_gdp() const noexcept {
    return ActStride(static_cast<int>(gdp_inner()));
  }

  // Sparse MQA local geometry (KV + indexer replicated across ranks).
  [[nodiscard]] constexpr std::uint32_t mqa_heads() const noexcept {
    return Config::kHeads / world_size;
  }
  [[nodiscard]] constexpr std::uint32_t mqa_head_begin() const noexcept {
    return rank * mqa_heads();
  }
  [[nodiscard]] constexpr std::uint32_t mqa_q() const noexcept {
    return mqa_heads() * Config::kHeadDim;
  }
  [[nodiscard]] constexpr std::uint32_t mqa_k_off() const noexcept {
    return mqa_q();
  }
  [[nodiscard]] constexpr std::uint32_t mqa_v_off() const noexcept {
    return mqa_k_off() + Config::kHeadDim;
  }
  [[nodiscard]] constexpr std::uint32_t mqa_idx_k_off() const noexcept {
    return mqa_v_off() + Config::kHeadDim;
  }
  [[nodiscard]] constexpr std::uint32_t mqa_rows() const noexcept {
    return mqa_idx_k_off() + Config::kIdxDim;
  }
  [[nodiscard]] constexpr int ld_q() const noexcept {
    return ActStride(static_cast<int>(mqa_q()));
  }

  // FFN local geometry.
  [[nodiscard]] constexpr std::uint32_t dense_ff() const noexcept {
    return Config::kDenseFf / world_size;
  }
  [[nodiscard]] constexpr std::uint32_t dense_ff_begin() const noexcept {
    return rank * dense_ff();
  }
  [[nodiscard]] constexpr std::uint32_t expert_ff() const noexcept {
    return Config::kExpertFf / world_size;
  }
  [[nodiscard]] constexpr std::uint32_t expert_ff_begin() const noexcept {
    return rank * expert_ff();
  }
  [[nodiscard]] constexpr int ld_hid() const noexcept {
    return ActStride(static_cast<int>(dense_ff()));
  }
};

/// One decoded image carried across a TP=2 control channel so Rank 1 builds
/// the exact same VisionEncoder inputs and ImageCache keys as Rank 0.
struct TpWireImage {
  std::size_t first{0};
  std::array<std::uint8_t, 32> digest{};
  vision::ImageGrid grid{};
  vision::RgbImage image{};
};

inline constexpr std::array<std::uint8_t, 4> kTpPromptContextMagic = {
    'N', 'C', 'P', 'C'};
inline constexpr std::uint32_t kTpPromptContextVersion = 1;

/// Serializes NemoChonk prompt images into a compact little-endian payload.
[[nodiscard]] inline std::vector<std::uint8_t> EncodeTpPromptImages(
    std::span<const TpWireImage> images) {
  if (images.empty() ||
      images.size() > static_cast<std::size_t>(
                          std::numeric_limits<std::uint32_t>::max()))
    throw std::invalid_argument("nemochonk: invalid TP prompt image count");
  std::size_t total = 12;  // magic (4) + version (4) + count (4)
  std::size_t prev_end = 0;
  for (const auto& img : images) {
    if (img.image.width <= 0 || img.image.height <= 0 ||
        img.grid.cols <= 0 || img.grid.cols > vision::kMaxGridSide ||
        img.grid.rows <= 0 || img.grid.rows > vision::kMaxGridSide)
      throw std::invalid_argument("nemochonk: invalid TP prompt image");
    if (img.grid != vision::PlanGrid(img.image.width, img.image.height))
      throw std::invalid_argument("nemochonk: TP prompt image grid mismatch");
    const std::size_t span_tokens = img.grid.tokens();
    if (img.first < prev_end ||
        span_tokens > std::numeric_limits<std::size_t>::max() - img.first)
      throw std::invalid_argument("nemochonk: TP prompt image span out of range");
    prev_end = img.first + span_tokens;
    const std::uint64_t pixels = static_cast<std::uint64_t>(img.image.width) *
                                 static_cast<std::uint64_t>(img.image.height);
    if (pixels > core::kMaxImagePixels ||
        pixels > std::numeric_limits<std::size_t>::max() / 3)
      throw std::invalid_argument("nemochonk: TP prompt image exceeds pixel limit");
    const std::size_t expected_rgb = static_cast<std::size_t>(pixels) * 3;
    if (img.image.rgb.size() != expected_rgb)
      throw std::invalid_argument("nemochonk: TP prompt image RGB size mismatch");
    constexpr std::size_t kEntryHeader = 8 + 4 * 4 + 32 + 8;
    const std::size_t entry_bytes = kEntryHeader + img.image.rgb.size();
    if (entry_bytes > std::numeric_limits<std::size_t>::max() - total)
      throw std::invalid_argument("nemochonk: TP prompt context payload overflow");
    total += entry_bytes;
  }
  std::vector<std::uint8_t> out;
  out.reserve(total);
  const auto push_u32 = [&](std::uint32_t v) {
    for (int b = 0; b < 4; ++b)
      out.push_back(static_cast<std::uint8_t>((v >> (8 * b)) & 0xFFu));
  };
  const auto push_u64 = [&](std::uint64_t v) {
    for (int b = 0; b < 8; ++b)
      out.push_back(static_cast<std::uint8_t>((v >> (8 * b)) & 0xFFu));
  };
  out.insert(out.end(), kTpPromptContextMagic.begin(),
             kTpPromptContextMagic.end());
  push_u32(kTpPromptContextVersion);
  push_u32(static_cast<std::uint32_t>(images.size()));
  for (const auto& img : images) {
    push_u64(static_cast<std::uint64_t>(img.first));
    push_u32(static_cast<std::uint32_t>(img.image.width));
    push_u32(static_cast<std::uint32_t>(img.image.height));
    push_u32(static_cast<std::uint32_t>(img.grid.cols));
    push_u32(static_cast<std::uint32_t>(img.grid.rows));
    out.insert(out.end(), img.digest.begin(), img.digest.end());
    push_u64(static_cast<std::uint64_t>(img.image.rgb.size()));
    out.insert(out.end(), img.image.rgb.begin(), img.image.rgb.end());
  }
  return out;
}

/// Validates and decodes a serialized TP=2 prompt image payload.
[[nodiscard]] inline std::vector<TpWireImage> DecodeTpPromptImages(
    std::span<const std::uint8_t> bytes, std::size_t max_context) {
  std::size_t at = 0;
  const auto need = [&](std::size_t n) {
    if (n > bytes.size() - at)
      throw std::invalid_argument("nemochonk: truncated TP prompt context");
  };
  const auto read_u32 = [&]() {
    need(4);
    std::uint32_t v = 0;
    for (int b = 0; b < 4; ++b)
      v |= static_cast<std::uint32_t>(bytes[at++]) << (8 * b);
    return v;
  };
  const auto read_u64 = [&]() {
    need(8);
    std::uint64_t v = 0;
    for (int b = 0; b < 8; ++b)
      v |= static_cast<std::uint64_t>(bytes[at++]) << (8 * b);
    return v;
  };
  need(kTpPromptContextMagic.size());
  if (!std::equal(kTpPromptContextMagic.begin(), kTpPromptContextMagic.end(),
                  bytes.begin()))
    throw std::invalid_argument("nemochonk: invalid TP prompt context magic");
  at += kTpPromptContextMagic.size();
  if (read_u32() != kTpPromptContextVersion)
    throw std::invalid_argument("nemochonk: unsupported TP prompt context version");
  const std::uint32_t count = read_u32();
  // Minimum encoded entry: first(8) + 4*u32(16) + digest(32) + rgb_len(8) + 1px(3).
  constexpr std::size_t kMinEntryBytes = 8 + 4 * 4 + 32 + 8 + 3;
  if (count == 0 || count > max_context ||
      count > (bytes.size() - at) / kMinEntryBytes)
    throw std::invalid_argument("nemochonk: TP prompt context image count out of range");
  std::vector<TpWireImage> out;
  out.reserve(count);
  std::size_t prev_end = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    TpWireImage img;
    const std::uint64_t first = read_u64();
    const std::uint32_t width = read_u32();
    const std::uint32_t height = read_u32();
    const std::uint32_t cols = read_u32();
    const std::uint32_t rows = read_u32();
    if (width == 0 || height == 0 ||
        width > static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
        height > static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
        cols == 0 || cols > static_cast<std::uint32_t>(vision::kMaxGridSide) ||
        rows == 0 || rows > static_cast<std::uint32_t>(vision::kMaxGridSide))
      throw std::invalid_argument("nemochonk: invalid TP prompt image dimensions");
    img.grid = {static_cast<int>(cols), static_cast<int>(rows)};
    if (img.grid != vision::PlanGrid(static_cast<int>(width),
                                     static_cast<int>(height)))
      throw std::invalid_argument("nemochonk: TP prompt image grid mismatch");
    const std::size_t span_tokens = img.grid.tokens();
    if (first > max_context || span_tokens > max_context - first ||
        first < prev_end)
      throw std::invalid_argument("nemochonk: TP prompt image span out of range");
    img.first = static_cast<std::size_t>(first);
    prev_end = img.first + span_tokens;
    need(img.digest.size());
    std::memcpy(img.digest.data(), bytes.data() + at, img.digest.size());
    at += img.digest.size();
    const std::uint64_t rgb_len = read_u64();
    const std::uint64_t pixels =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    if (pixels > core::kMaxImagePixels ||
        pixels > std::numeric_limits<std::uint64_t>::max() / 3 ||
        rgb_len != pixels * 3 || rgb_len > bytes.size() - at)
      throw std::invalid_argument("nemochonk: invalid TP prompt image RGB length");
    img.image.width = static_cast<int>(width);
    img.image.height = static_cast<int>(height);
    img.image.rgb.assign(bytes.begin() + static_cast<std::ptrdiff_t>(at),
                         bytes.begin() + static_cast<std::ptrdiff_t>(at + rgb_len));
    at += static_cast<std::size_t>(rgb_len);
    out.push_back(std::move(img));
  }
  if (at != bytes.size())
    throw std::invalid_argument("nemochonk: trailing bytes in TP prompt context");
  return out;
}

}  // namespace gufo::models::nemochonk
