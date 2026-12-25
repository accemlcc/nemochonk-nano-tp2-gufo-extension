#pragma once

#include <gufo/ext/experimental/text_tp.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::nemochonk {

/// Runner factory: loads the trunk, the tokenizer and (with --speculative mtp)
/// the MTP layer. Null with `*error` set when the model cannot be served.
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

/// TP=2 runner factory: connects the rank over `pair` and loads its shard of
/// the trunk, MTP head and vision encoder.
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTpTextRunner(
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error);

}  // namespace gufo::models::nemochonk
