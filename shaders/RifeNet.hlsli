// SPDX-License-Identifier: GPL-3.0-only
// Shared by the RIFE network kernels (shaders/RifeNet*.hlsl, linux/fg/RifeVk.cpp).
// Tensor data lives in four "spaces" (linux/fg/RifePlan.h Space):
//   0 arena      fp16 activations (read t0, write u0, the same buffer)
//   1 constants  fp32 weights / biases / folded tensors (t1; t2 is the same as float4)
//   2 input      fp32 model input (t3)
//   3 output     fp32 model output (u1)
// Views are offsets and strides in elements of their space. An "operand" is up
// to 8 channel ranges, each its own view: segInfo = (offset, first channel,
// end channel, space), segStrides = (n, c, y, x).
// Compiled with -enable-16bit-types (shader model 6.2).

#define RIFE_ARENA 0
#define RIFE_CONSTANTS 1
#define RIFE_INPUT 2
#define RIFE_OUTPUT 3
#define RIFE_MAX_SEGMENTS 8

StructuredBuffer<float16_t> arenaIn : register(t0);
StructuredBuffer<float> constF : register(t1);
StructuredBuffer<float4> constF4 : register(t2);
StructuredBuffer<float> netInput : register(t3);
RWStructuredBuffer<float16_t> arenaOut : register(u0);
RWStructuredBuffer<float> netOutput : register(u1);

float loadAt(uint space, uint index)
{
    [branch] if (space == RIFE_ARENA) return float(arenaIn[index]);
    [branch] if (space == RIFE_CONSTANTS) return constF[index];
    return netInput[index];
}

void storeAt(uint space, uint index, float v)
{
    [branch] if (space == RIFE_OUTPUT) netOutput[index] = v;
    else arenaOut[index] = float16_t(clamp(v, -65504.0, 65504.0));
}
