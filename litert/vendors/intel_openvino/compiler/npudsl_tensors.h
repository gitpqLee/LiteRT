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

#ifndef ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_COMPILER_NPUDSL_TENSORS_H_
#define ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_COMPILER_NPUDSL_TENSORS_H_

// The constant tensors of a TFLite subgraph by key: the host tensors (format
// "tflite") an NPU DSL package's `sources` contract names. The rule is the NPU
// DSL repository's eng/models_e2e/common/tflite_source.py, format "tflite" v1:
//
// * a host tensor is a float or quantized constant an op of the subgraph reads
//   (f32, f16, i8, i4: signed, two per byte, low nibble first);
// * its name is a list of MLIR locations separated by ';'; a location is module
//   levels `<python.dotted.Class>_<attr>` separated by '/', a level's attribute
//   starting at its first '_'-separated token that is all digits or starts
//   lower case; the path of a location is its attributes joined by '.';
// * candidates: the paths of its locations, without one another of them
//   extends; then, until nothing changes, a tensor with one candidate claims
//   it and the others drop the claimed paths (while they keep one);
// * a tensor with one candidate keeps it as its key when no other tensor holds
//   it, or when it has strictly more elements than every other holder;
// * any other is keyed `<path>/<OPCODE>:<input>` of its first consumer, <path>
//   its own candidate, else the path of that consumer's first output; `#2`,
//   `#3` ... in the order of first use (op, then input) tell apart the rest;
// * shape: the TFLite shape without its size-1 dimensions, innermost first;
//   a quantized tensor is two host tensors, `<key>` (its integers) and
//   `<key>#scales` (blockwise int4: f16 [N, K / block]; per-channel: f32 [N]).

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/compiler/cc/litert_model.h"

namespace litert::openvino::npudsl {

// The rule's parts, on names alone (tested on their own).
std::string LevelAttr(absl::string_view level);
std::string LocationPath(absl::string_view location);
std::vector<std::string> Candidates(absl::string_view name);

struct KeyInput {
  std::string name;      // the tensor's name
  std::string op;        // its first consumer's builtin name (FULLY_CONNECTED)
  int input = 0;         // the input index it has there
  std::string out_path;  // the path of that consumer's first output
  int op_index = 0;      // the consumer's index in the subgraph
  int64_t elements = 0;
};
// The keys of `tensors`, in the same order.
std::vector<std::string> ResolveKeys(const std::vector<KeyInput>& tensors);

// The builtin operator name of a TFLite / LiteRT op code ("OP<n>" if unknown).
std::string OpName(int code);

// Whether a quantized tensor's scales are offered as "<key>#scales": the ones a
// contract's `mul` applies as they are, every zero point 0 (symmetric) and the
// quantized dimension `axis` of the TFLite `shape` the outermost one that is
// not 1 (one scale per row). Otherwise no contract that dequantizes the tensor
// is fulfilled and the plugin falls back to OpenVINO (tflite_source.py
// `scales_apply`, the same rule).
bool ScalesApply(const std::vector<int64_t>& shape, int32_t axis,
                 const uint8_t* zero_points, size_t zero_point_bytes);

struct HostTensor {
  std::string type;          // f32 f16 i8 i4
  std::vector<int64_t> ne;   // innermost first, size-1 dimensions dropped
  const uint8_t* data = nullptr;
  uint64_t bytes = 0;
};

// Every host tensor of `subgraph` by key (its scales as "<key>#scales"). The
// data points into the model the compiler holds.
std::map<std::string, HostTensor> HostTensors(
    const litert::compiler::Subgraph& subgraph);

}  // namespace litert::openvino::npudsl

#endif  // ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_COMPILER_NPUDSL_TENSORS_H_
