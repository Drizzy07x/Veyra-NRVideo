#pragma once

// The `scale` option of Practical-RIFE on an exported graph: the flow blocks run
// at 1/scale of their usual resolution (scale 0.5: blocks at 1/32 ... 1/2 of the
// picture instead of 1/16 ... 1/1). The vs-mlrt exports bake scale 1:
//   block i < last: Resize(1/s_i) -> convs -> Resize_1(s_i) -> flow * s_i,
//                   and the flow entering block i is multiplied by 1/s_i;
//   last block:     no Resize at all (s = 1).
// This rewrites those constants (down x scale, up / scale, flow factor / scale,
// flow input x scale) and inserts the Resize / Mul nodes the last block needs,
// exactly as IFNet.forward does with scale_list = [16, 8, 4, 2, 1] / scale.
// The input then has to be a multiple of 64 / scale.
//
// Anything that does not match this structure is an error, never a guess.

#include "veyra/beauty/OnnxLite.h"

#include <string>

namespace veyra::lnx::fg {

bool applyRifeScale(::veyra::beauty::OnnxModel& model, float scale, std::string& error);

} // namespace veyra::lnx::fg
