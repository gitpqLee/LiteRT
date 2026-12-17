// Copyright 2026 Intel Corporation.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/intel_openvino/compiler/npudsl_compiler.h"
#include "litert/vendors/intel_openvino/compiler/npudsl_tensors.h"

namespace litert::openvino::npudsl {
namespace {

// The location names of the official Qwen3.5-4B_mixed_int4.litertlm (litert_torch export), shortened to what the rule reads.
constexpr char kPrefix[] =
    "LiteRTExportableModuleForDecoderOnlyLMGenerate/"
    "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5ForCausalLM_model/"
    "litert_torch.generative.export_hf.model_ext.qwen3_5.patch.PatchedQwen3_5TextModel_model/"
    "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5DecoderLayer_3/";

std::string Loc(const std::string& rest) { return std::string(kPrefix) + rest; }

TEST(NpuDslCompilerTest, FormatCallInfoDefaultAndReordered) {
  LlmSubgraphInfo decode_default{true, 0, 1, 0};
  EXPECT_EQ(FormatCallInfo(decode_default), "decode");
  LlmSubgraphInfo prefill_default{false, 0, 1, -1};
  EXPECT_EQ(FormatCallInfo(prefill_default), "prefill");
  LlmSubgraphInfo decode_reordered{true, 3, 2, 1};
  EXPECT_EQ(FormatCallInfo(decode_reordered), "decode;3,2,1");
  LlmSubgraphInfo prefill_reordered{false, 5, 4, -1};
  EXPECT_EQ(FormatCallInfo(prefill_reordered), "prefill;5,4");
}

TEST(NpuDslTensorsTest, LevelAttributes) {
  EXPECT_EQ(LevelAttr("transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5DecoderLayer_3"), "3");
  EXPECT_EQ(LevelAttr("torch.nn.modules.linear.Linear_in_proj_qkv"), "in_proj_qkv");
  EXPECT_EQ(LevelAttr("litert_torch.generative.export_hf.model_ext.qwen3_5.patch.PatchedQwen3_5GatedDeltaNet_linear_attn"),
            "linear_attn");
  EXPECT_EQ(LevelAttr("Qwen3_5RMSNorm_input_layernorm"), "input_layernorm");
  EXPECT_EQ(LevelAttr("LiteRTExportableModuleForDecoderOnlyLMGenerate"), "");
  EXPECT_EQ(LocationPath(Loc("torch.nn.modules.linear.Linear_k_proj")), "model.model.3.k_proj");
}

TEST(NpuDslTensorsTest, FusedLocationsResolveToTheirOwnLeaf) {
  // k_proj's name also lists the attention module and q_proj; up_proj's also lists gate_proj (the converter fuses locations)
  const std::string attn = Loc("transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Attention_self_attn");
  const std::string q = attn + "/torch.nn.modules.linear.Linear_q_proj";
  const std::string k = attn + "/torch.nn.modules.linear.Linear_k_proj";
  const std::string mlp = Loc("transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5MLP_mlp");
  const std::string gate = mlp + "/torch.nn.modules.linear.Linear_gate_proj";
  const std::string up = mlp + "/torch.nn.modules.linear.Linear_up_proj";
  EXPECT_EQ(Candidates(attn + ";;" + q + ";;" + k + ";"),
            (std::vector<std::string>{"model.model.3.self_attn.q_proj", "model.model.3.self_attn.k_proj"}));
  std::vector<KeyInput> in = {
      {attn + ";;" + q + ";;" + k + ";", "FULLY_CONNECTED", 1, "", 10, 1024 * 2560},
      {attn + ";;" + q + ";", "FULLY_CONNECTED", 1, "", 11, 8192 * 2560},
      {up + ";;" + gate + ";", "FULLY_CONNECTED", 1, "", 12, 9216 * 2560},
      {gate + ";", "FULLY_CONNECTED", 1, "", 13, 9216 * 2560},
  };
  EXPECT_EQ(ResolveKeys(in), (std::vector<std::string>{"model.model.3.self_attn.k_proj", "model.model.3.self_attn.q_proj",
                                                       "model.model.3.mlp.up_proj", "model.model.3.mlp.gate_proj"}));
}

TEST(NpuDslTensorsTest, SharedPathsAndAnonymousConstants) {
  const std::string gdn = Loc("litert_torch.generative.export_hf.model_ext.qwen3_5.patch.PatchedQwen3_5GatedDeltaNet_linear_attn");
  const std::string norm = Loc("transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5RMSNorm_input_layernorm");
  std::vector<KeyInput> in = {
      {gdn + ";1", "DEPTHWISE_CONV_2D", 1, "", 5, 4 * 8192},          // the largest holder keeps the path
      {gdn + ";", "FULLY_CONNECTED", 2, "", 3, 32},                   // dt_bias: by its consumer
      {gdn + ";2", "MUL", 1, "", 7, 32},                              // -exp(A_log)
      {gdn + ";", "ADD", 1, "", 8, 1},                                // two scalars of one consumer kind:
      {gdn + ";", "ADD", 1, "", 9, 1},                                //   numbered in the order of first use
      {norm + ";1", "MUL", 1, "", 1, 2560},
      {norm + ";", "ADD", 1, "", 0, 1},                               // the norm's eps
      {"arith.constant2403", "EMBEDDING_LOOKUP", 1, "model.model.embed_tokens", 0, 248320LL * 2560},
  };
  EXPECT_EQ(ResolveKeys(in), (std::vector<std::string>{
                                 "model.model.3.linear_attn", "model.model.3.linear_attn/FULLY_CONNECTED:2",
                                 "model.model.3.linear_attn/MUL:1", "model.model.3.linear_attn/ADD:1",
                                 "model.model.3.linear_attn/ADD:1#2", "model.model.3.input_layernorm",
                                 "model.model.3.input_layernorm/ADD:1", "model.model.embed_tokens/EMBEDDING_LOOKUP:1"}));
}

TEST(NpuDslTensorsTest, OpNames) {
  EXPECT_EQ(OpName(9), "FULLY_CONNECTED");
  EXPECT_EQ(OpName(4), "DEPTHWISE_CONV_2D");
  EXPECT_EQ(OpName(7), "EMBEDDING_LOOKUP");
  EXPECT_EQ(OpName(209), "STABLEHLO_CASE");
  EXPECT_EQ(OpName(4000), "OP4000");
}

// The cases of tflite_source.py's TestScalesRule: both sides offer the same
// scales, or a package fulfilled on one is refused by the other.
TEST(NpuDslTensorsTest, ScalesApplySymmetricPerRowOnly) {
  const uint8_t zeros[16] = {};
  uint8_t asym[16] = {};
  asym[8] = 0x80;
  EXPECT_TRUE(ScalesApply({2560, 9216}, 0, nullptr, 0));
  EXPECT_TRUE(ScalesApply({2560, 9216}, 0, zeros, sizeof(zeros)));
  EXPECT_TRUE(ScalesApply({1, 2560, 9216}, 1, nullptr, 0));
  EXPECT_FALSE(ScalesApply({2560, 2560}, 1, nullptr, 0));   // per input channel
  EXPECT_FALSE(ScalesApply({2560, 9216}, 0, asym, sizeof(asym)));
  EXPECT_FALSE(ScalesApply({2560, 9216}, 2, nullptr, 0));
}

}  // namespace
}  // namespace litert::openvino::npudsl
