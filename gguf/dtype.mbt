// GGML quantization dtype tables.
// Block layout (weights per block, bytes per block) follows
// ggml/src/ggml-common.h of llama.cpp.

///|
/// Human-readable name of a GGML_TYPE.
pub fn dtype_name(dtype : UInt32) -> String {
  match dtype {
    0 => "F32"
    1 => "F16"
    2 => "Q4_0"
    3 => "Q4_1"
    6 => "Q5_0"
    7 => "Q5_1"
    8 => "Q8_0"
    9 => "Q8_1"
    10 => "Q2_K"
    11 => "Q3_K"
    12 => "Q4_K"
    13 => "Q5_K"
    14 => "Q6_K"
    15 => "Q8_K"
    16 => "IQ2_XXS"
    17 => "IQ2_XS"
    18 => "IQ3_XXS"
    19 => "IQ1_S"
    20 => "IQ4_NL"
    21 => "IQ3_S"
    22 => "IQ2_S"
    23 => "IQ4_XS"
    24 => "I8"
    25 => "I16"
    26 => "I32"
    27 => "I64"
    28 => "F64"
    29 => "IQ1_M"
    30 => "BF16"
    34 => "TQ1_0"
    35 => "TQ2_0"
    _ => "UNKNOWN(\{dtype})"
  }
}

///|
/// Returns `(weights per block, bytes per block)` for a GGML dtype.
/// Raises on unsupported dtypes.
pub fn dtype_layout(dtype : UInt32) -> (UInt64, UInt64) raise {
  match dtype {
    0 => (1, 4) // F32
    1 => (1, 2) // F16
    2 => (32, 18) // Q4_0:  f16 d + 32 nibbles
    3 => (32, 20) // Q4_1:  f16 d + f16 m + 32 nibbles
    6 => (32, 22) // Q5_0:  f16 d + u32 qh + 32 nibbles
    7 => (32, 24) // Q5_1:  f16 d + f16 m + u32 qh + 32 nibbles
    8 => (32, 34) // Q8_0:  f16 d + 32 i8
    9 => (32, 36) // Q8_1:  f16 d + f16 s + 32 i8
    10 => (256, 84) // Q2_K:  16 scales + 64 qs + f16 d + f16 dmin
    11 => (256, 110) // Q3_K:  32 hmask + 64 qs + 12 scales + f16 d
    12 => (256, 144) // Q4_K:  f16 d + f16 dmin + 12 scales + 128 qs
    13 => (256, 176) // Q5_K:  f16 d + f16 dmin + 12 scales + 32 qh + 128 qs
    14 => (256, 210) // Q6_K:  128 ql + 64 qh + 16 scales + f16 d
    15 => (256, 292) // Q8_K:  f32 d + 256 i8 + 16 i16 bsums
    16 => (256, 66) // IQ2_XXS
    17 => (256, 74) // IQ2_XS
    18 => (256, 98) // IQ3_XXS
    19 => (256, 50) // IQ1_S
    20 => (32, 18) // IQ4_NL
    21 => (256, 110) // IQ3_S
    22 => (256, 82) // IQ2_S
    23 => (256, 136) // IQ4_XS
    24 => (1, 1) // I8
    25 => (1, 2) // I16
    26 => (1, 4) // I32
    27 => (1, 8) // I64
    28 => (1, 8) // F64
    29 => (256, 56) // IQ1_M
    30 => (1, 2) // BF16
    34 => (256, 54) // TQ1_0
    35 => (256, 66) // TQ2_0
    _ => fail("gguf: unsupported ggml dtype \{dtype} (\{dtype_name(dtype)})")
  }
}
