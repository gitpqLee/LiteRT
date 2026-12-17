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

#include "litert/vendors/intel_openvino/compiler/npudsl_tensors.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

namespace litert::openvino::npudsl {
namespace {

// tflite BuiltinOperator names by code (schema 3.x)
constexpr const char* kOpNames[] = {
    "ADD", "AVERAGE_POOL_2D", "CONCATENATION", "CONV_2D", "DEPTHWISE_CONV_2D",
    "DEPTH_TO_SPACE", "DEQUANTIZE", "EMBEDDING_LOOKUP", "FLOOR",
    "FULLY_CONNECTED", "HASHTABLE_LOOKUP", "L2_NORMALIZATION", "L2_POOL_2D",
    "LOCAL_RESPONSE_NORMALIZATION", "LOGISTIC", "LSH_PROJECTION", "LSTM",
    "MAX_POOL_2D", "MUL", "RELU", "RELU_N1_TO_1", "RELU6", "RESHAPE",
    "RESIZE_BILINEAR", "RNN", "SOFTMAX", "SPACE_TO_DEPTH", "SVDF", "TANH",
    "CONCAT_EMBEDDINGS", "SKIP_GRAM", "CALL", "CUSTOM", "EMBEDDING_LOOKUP_SPARSE",
    "PAD", "UNIDIRECTIONAL_SEQUENCE_RNN", "GATHER", "BATCH_TO_SPACE_ND",
    "SPACE_TO_BATCH_ND", "TRANSPOSE", "MEAN", "SUB", "DIV", "SQUEEZE",
    "UNIDIRECTIONAL_SEQUENCE_LSTM", "STRIDED_SLICE", "BIDIRECTIONAL_SEQUENCE_RNN",
    "EXP", "TOPK_V2", "SPLIT", "LOG_SOFTMAX", "DELEGATE",
    "BIDIRECTIONAL_SEQUENCE_LSTM", "CAST", "PRELU", "MAXIMUM", "ARG_MAX",
    "MINIMUM", "LESS", "NEG", "PADV2", "GREATER", "GREATER_EQUAL", "LESS_EQUAL",
    "SELECT", "SLICE", "SIN", "TRANSPOSE_CONV", "SPARSE_TO_DENSE", "TILE",
    "EXPAND_DIMS", "EQUAL", "NOT_EQUAL", "LOG", "SUM", "SQRT", "RSQRT", "SHAPE",
    "POW", "ARG_MIN", "FAKE_QUANT", "REDUCE_PROD", "REDUCE_MAX", "PACK",
    "LOGICAL_OR", "ONE_HOT", "LOGICAL_AND", "LOGICAL_NOT", "UNPACK",
    "REDUCE_MIN", "FLOOR_DIV", "REDUCE_ANY", "SQUARE", "ZEROS_LIKE", "FILL",
    "FLOOR_MOD", "RANGE", "RESIZE_NEAREST_NEIGHBOR", "LEAKY_RELU",
    "SQUARED_DIFFERENCE", "MIRROR_PAD", "ABS", "SPLIT_V", "UNIQUE", "CEIL",
    "REVERSE_V2", "ADD_N", "GATHER_ND", "COS", "WHERE", "RANK", "ELU",
    "REVERSE_SEQUENCE", "MATRIX_DIAG", "QUANTIZE", "MATRIX_SET_DIAG", "ROUND",
    "HARD_SWISH", "IF", "WHILE", "NON_MAX_SUPPRESSION_V4",
    "NON_MAX_SUPPRESSION_V5", "SCATTER_ND", "SELECT_V2", "DENSIFY",
    "SEGMENT_SUM", "BATCH_MATMUL", "PLACEHOLDER_FOR_GREATER_OP_CODES",
    "CUMSUM", "CALL_ONCE", "BROADCAST_TO", "RFFT2D", "CONV_3D", "IMAG", "REAL",
    "COMPLEX_ABS", "HASHTABLE", "HASHTABLE_FIND", "HASHTABLE_IMPORT",
    "HASHTABLE_SIZE", "REDUCE_ALL", "CONV_3D_TRANSPOSE", "VAR_HANDLE",
    "READ_VARIABLE", "ASSIGN_VARIABLE", "BROADCAST_ARGS", "RANDOM_STANDARD_NORMAL",
    "BUCKETIZE", "RANDOM_UNIFORM", "MULTINOMIAL", "GELU",
    "DYNAMIC_UPDATE_SLICE", "RELU_0_TO_1", "UNSORTED_SEGMENT_PROD",
    "UNSORTED_SEGMENT_MAX", "UNSORTED_SEGMENT_SUM", "ATAN2", "UNSORTED_SEGMENT_MIN",
    "SIGN", "BITCAST", "BITWISE_XOR", "RIGHT_SHIFT", "STABLEHLO_LOGISTIC",
    "STABLEHLO_ADD", "STABLEHLO_DIVIDE", "STABLEHLO_MULTIPLY", "STABLEHLO_MAXIMUM",
    "STABLEHLO_RESHAPE", "STABLEHLO_CLAMP", "STABLEHLO_CONCATENATE",
    "STABLEHLO_BROADCAST_IN_DIM", "STABLEHLO_CONVOLUTION", "STABLEHLO_SLICE",
    "STABLEHLO_CUSTOM_CALL", "STABLEHLO_REDUCE", "STABLEHLO_ABS", "STABLEHLO_AND",
    "STABLEHLO_COSINE", "STABLEHLO_EXPONENTIAL", "STABLEHLO_FLOOR", "STABLEHLO_LOG",
    "STABLEHLO_MINIMUM", "STABLEHLO_NEGATE", "STABLEHLO_OR", "STABLEHLO_POWER",
    "STABLEHLO_REMAINDER", "STABLEHLO_RSQRT", "STABLEHLO_SELECT",
    "STABLEHLO_SUBTRACT", "STABLEHLO_TANH", "STABLEHLO_SCATTER",
    "STABLEHLO_COMPARE", "STABLEHLO_CONVERT", "STABLEHLO_DYNAMIC_SLICE",
    "STABLEHLO_DYNAMIC_UPDATE_SLICE", "STABLEHLO_PAD", "STABLEHLO_IOTA",
    "STABLEHLO_DOT_GENERAL", "STABLEHLO_REDUCE_WINDOW", "STABLEHLO_SORT",
    "STABLEHLO_WHILE", "STABLEHLO_GATHER", "STABLEHLO_TRANSPOSE", "DILATE",
    "STABLEHLO_RNG_BIT_GENERATOR", "REDUCE_WINDOW", "STABLEHLO_COMPOSITE",
    "STABLEHLO_SHIFT_LEFT", "STABLEHLO_CBRT", "STABLEHLO_CASE",
};

bool AllDigits(absl::string_view s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
  });
}

const char* TypeName(litert::ElementType t) {
  switch (t) {
    case litert::ElementType::Float32:
      return "f32";
    case litert::ElementType::Float16:
      return "f16";
    case litert::ElementType::Int8:
      return "i8";
    case litert::ElementType::Int4:
      return "i4";
    default:
      return nullptr;
  }
}

std::vector<int64_t> Ne(const litert::compiler::Tensor& t, int64_t* elements) {
  std::vector<int64_t> ne;
  *elements = 1;
  auto rt = t.RankedTensorType();
  if (!rt.HasValue()) return {1};
  const auto dims = rt.Value().Layout().Dimensions();
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    *elements *= *it;
    if (*it != 1) ne.push_back(*it);
  }
  if (ne.empty()) ne.push_back(1);
  return ne;
}

// The TFLite shape of `t` (outermost first), empty if it has none.
std::vector<int64_t> Shape(const litert::compiler::Tensor& t) {
  auto rt = t.RankedTensorType();
  if (!rt.HasValue()) return {};
  const auto dims = rt.Value().Layout().Dimensions();
  return std::vector<int64_t>(dims.begin(), dims.end());
}

}  // namespace

std::string LevelAttr(absl::string_view level) {
  const auto dot = level.rfind('.');
  if (dot != absl::string_view::npos) level = level.substr(dot + 1);
  const std::vector<absl::string_view> toks = absl::StrSplit(level, '_');
  for (size_t i = 1; i < toks.size(); ++i) {
    const auto t = toks[i];
    if (!t.empty() &&
        (AllDigits(t) || std::islower(static_cast<unsigned char>(t[0])))) {
      std::string out(t);
      for (size_t j = i + 1; j < toks.size(); ++j) absl::StrAppend(&out, "_", toks[j]);
      return out;
    }
  }
  return "";
}

std::string LocationPath(absl::string_view location) {
  std::string out;
  for (const auto level : absl::StrSplit(location, '/')) {
    const auto attr = LevelAttr(level);
    if (attr.empty()) continue;
    if (!out.empty()) out += '.';
    out += attr;
  }
  return out;
}

std::vector<std::string> Candidates(absl::string_view name) {
  std::vector<std::string> paths;
  for (const auto seg : absl::StrSplit(name, ';')) {
    if (seg.find('/') == absl::string_view::npos) continue;
    auto p = LocationPath(seg);
    if (!p.empty() && std::find(paths.begin(), paths.end(), p) == paths.end()) {
      paths.push_back(std::move(p));
    }
  }
  std::vector<std::string> out;
  for (const auto& p : paths) {
    const bool extended = std::any_of(paths.begin(), paths.end(), [&](const std::string& q) {
      return q != p && q.size() > p.size() && q.compare(0, p.size(), p) == 0 && q[p.size()] == '.';
    });
    if (!extended) out.push_back(p);
  }
  return out;
}

std::vector<std::string> ResolveKeys(const std::vector<KeyInput>& tensors) {
  const size_t n = tensors.size();
  std::vector<std::vector<std::string>> cand(n);
  for (size_t i = 0; i < n; ++i) cand[i] = Candidates(tensors[i].name);
  for (bool changed = true; changed;) {
    changed = false;
    std::set<std::string> claimed;
    for (const auto& c : cand) {
      if (c.size() == 1) claimed.insert(c[0]);
    }
    for (auto& c : cand) {
      if (c.size() <= 1) continue;
      std::vector<std::string> keep;
      for (const auto& p : c) {
        if (!claimed.count(p)) keep.push_back(p);
      }
      if (!keep.empty() && keep != c) {
        c = std::move(keep);
        changed = true;
      }
    }
  }
  std::map<std::string, std::vector<size_t>> holders;
  for (size_t i = 0; i < n; ++i) {
    if (cand[i].size() == 1) holders[cand[i][0]].push_back(i);
  }
  std::map<std::string, size_t> owner;
  for (const auto& h : holders) {
    std::vector<size_t> ranked = h.second;
    std::stable_sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
      return tensors[a].elements > tensors[b].elements;
    });
    if (ranked.size() == 1 ||
        tensors[ranked[0]].elements > tensors[ranked[1]].elements) {
      owner[h.first] = ranked[0];
    }
  }
  std::vector<std::string> keys(n);
  for (size_t i = 0; i < n; ++i) {
    const auto& c = cand[i];
    if (c.size() == 1) {
      const auto it = owner.find(c[0]);
      if (it != owner.end() && it->second == i) {
        keys[i] = c[0];
        continue;
      }
    }
    const std::string base =
        c.size() == 1 ? c[0] : (tensors[i].out_path.empty() ? "?" : tensors[i].out_path);
    keys[i] = absl::StrCat(base, "/", tensors[i].op, ":", tensors[i].input);
  }
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (tensors[a].op_index != tensors[b].op_index) return tensors[a].op_index < tensors[b].op_index;
    return tensors[a].input < tensors[b].input;
  });
  std::map<std::string, int> seen;
  for (const size_t i : order) {
    const int k = ++seen[keys[i]];
    if (k > 1) keys[i] = absl::StrCat(keys[i], "#", k);
  }
  return keys;
}

bool ScalesApply(const std::vector<int64_t>& shape, int32_t axis,
                 const uint8_t* zero_points, size_t zero_point_bytes) {
  for (size_t i = 0; zero_points && i < zero_point_bytes; ++i) {
    if (zero_points[i]) return false;
  }
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size()) return false;
  for (int32_t d = 0; d < axis; ++d) {
    if (shape[d] != 1) return false;
  }
  return true;
}

std::string OpName(int code) {
  constexpr int kCount = static_cast<int>(sizeof(kOpNames) / sizeof(kOpNames[0]));
  return code >= 0 && code < kCount ? kOpNames[code] : absl::StrCat("OP", code);
}

std::map<std::string, HostTensor> HostTensors(
    const litert::compiler::Subgraph& subgraph) {
  struct Use {
    litert::compiler::Tensor tensor;
    KeyInput key;
  };
  std::vector<Use> uses;   // constants in the order of first use
  std::map<LiteRtTensor, size_t> seen;
  std::set<LiteRtTensor> scales;
  const auto ops = subgraph.Ops();
  for (int oi = 0; oi < static_cast<int>(ops.size()); ++oi) {
    const auto& op = ops[oi];
    std::string out_path;
    if (const auto outs = op.Outputs(); !outs.empty() && outs[0].Get()) {
      const auto c = Candidates(outs[0].Name());
      if (!c.empty()) out_path = c[0];
    }
    const auto ins = op.Inputs();
    for (int k = 0; k < static_cast<int>(ins.size()); ++k) {
      const auto& t = ins[k];
      if (!t.Get() || seen.count(t.Get())) continue;
      seen[t.Get()] = uses.size();
      KeyInput key;
      key.name = std::string(t.Name());
      key.op = OpName(static_cast<int>(op.Code()));
      key.input = k;
      key.out_path = out_path;
      key.op_index = oi;
      uses.push_back({t, std::move(key)});
      if (t.QTypeId() == kLiteRtQuantizationBlockWise) {
        scales.insert(t.BlockWiseQuantization().scales);
      }
    }
  }
  std::vector<Use> constants;
  std::vector<KeyInput> keys_in;
  for (auto& u : uses) {
    if (scales.count(u.tensor.Get()) || !TypeName(u.tensor.ElementType()) ||
        !u.tensor.HasWeights()) {
      continue;
    }
    Ne(u.tensor, &u.key.elements);
    keys_in.push_back(u.key);
    constants.push_back(u);
  }
  const auto keys = ResolveKeys(keys_in);
  std::map<std::string, HostTensor> out;
  for (size_t i = 0; i < constants.size(); ++i) {
    const auto& t = constants[i].tensor;
    int64_t elements = 0;
    HostTensor h;
    h.type = TypeName(t.ElementType());
    h.ne = Ne(t, &elements);
    const auto bytes = t.Weights().Bytes();
    h.data = bytes.data();
    h.bytes = bytes.size();
    if (t.QTypeId() == kLiteRtQuantizationBlockWise) {
      const auto bw = t.BlockWiseQuantization();
      const litert::compiler::Tensor s(t.Context(), bw.scales);
      // blocks run along the innermost dimension: a row's scales are its own
      bool apply = ScalesApply(Shape(t), 0, nullptr, 0);
      if (bw.zero_points) {
        const litert::compiler::Tensor z(t.Context(), bw.zero_points);
        if (!z.HasWeights()) {
          apply = false;   // zero points that cannot be read: not known to be 0
        } else {
          const auto zb = z.Weights().Bytes();
          apply = apply && ScalesApply(Shape(t), 0, zb.data(), zb.size());
        }
      }
      if (const char* st = TypeName(s.ElementType());
          st && s.HasWeights() && apply) {
        HostTensor hs;
        hs.type = st;
        hs.ne = Ne(s, &elements);
        const auto sb = s.Weights().Bytes();
        hs.data = sb.data();
        hs.bytes = sb.size();
        out[keys[i] + "#scales"] = std::move(hs);
      }
    } else if (t.QTypeId() == kLiteRtQuantizationPerChannel &&
               (h.type == "i8" || h.type == "i4")) {
      const auto pc = t.PerChannelQuantization();
      const auto* zp = reinterpret_cast<const uint8_t*>(pc.zero_points);
      if (pc.scales && pc.num_channels > 1 &&
          ScalesApply(Shape(t), pc.quantized_dimension, zp,
                      zp ? pc.num_channels * sizeof(int64_t) : 0)) {
        HostTensor hs;
        hs.type = "f32";
        hs.ne = {static_cast<int64_t>(pc.num_channels)};
        hs.data = reinterpret_cast<const uint8_t*>(pc.scales);
        hs.bytes = pc.num_channels * sizeof(float);
        out[keys[i] + "#scales"] = std::move(hs);
      }
    }
    out[keys[i]] = std::move(h);
  }
  return out;
}

}  // namespace litert::openvino::npudsl
