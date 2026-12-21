///|
/// For each quantized dtype, `row_dot` on the dequantized output must equal
/// the sum of squares of the dequantized values. This cross-checks the fused
/// dot kernels against the reference dequantization.
test "fused dot matches dequant for q8_0" {
  // two blocks of Q8_0: d=f16, 32 x i8
  let bytes : Array[Byte] = [
    0x00, 0x3C, // d = 1.0
     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, //
     17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, //
     0x00, 0x40, // d = 2.0
     200, 201, 202, 203, 204, 205, 206, 207, //
     208, 209, 210, 211, 212, 213, 214, 215, //
     216, 217, 218, 219, 220, 221, 222, 223, //
     224, 225, 226, 227, 228, 229, 230, 231, //
  ]
  let buf = Bytes::from_array(bytes)
  let out : Array[Float] = Array::make(64, 0.0)
  dequant_row(8, buf, 0, 64, out, 0)
  let got = dot_q8_0(buf, 0, 64, out, 0)
  let mut want : Float = 0.0
  for i in 0..<64 {
    want += out[i] * out[i]
  }
  assert_eq(got, want)
}

///|
test "fused dot matches dequant for q5_0" {
  // two blocks of Q5_0: d(f16), qh(u32), qs[16]
  let bytes : Array[Byte] = [
    0x00, 0x3C, // d = 1.0
     0x11, 0x22, 0x33, 0x44, // qh
     0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F, //
     0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, //
     0x00, 0x40, // d = 2.0
     0x55, 0x66, 0x77, 0x88, // qh
     0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00, //
     0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, //
  ]
  let buf = Bytes::from_array(bytes)
  let out : Array[Float] = Array::make(64, 0.0)
  dequant_row(6, buf, 0, 64, out, 0)
  let got = dot_q5_0(buf, 0, 64, out, 0)
  let mut want : Float = 0.0
  for i in 0..<64 {
    want += out[i] * out[i]
  }
  assert_eq(got, want)
}

///|
test "fused dot matches dequant for q4_k" {
  // one block of Q4_K (256 weights, 144 bytes): d, dmin, scales[12], qs[128]
  let bytes : Array[Byte] = Array::make(144, b'\x00')
  bytes[0] = 0x00
  bytes[1] = 0x3C // d = 1.0
  bytes[2] = 0x00
  bytes[3] = 0x3E // dmin = 1.5
  // scales: use 6-bit values
  bytes[4] = 0x15 // sc0=21 m? scales[0]&63
  bytes[5] = 0x27
  bytes[6] = 0x39
  bytes[7] = 0x4B
  bytes[8] = 0x5D
  bytes[9] = 0x6F
  bytes[10] = 0x71
  bytes[11] = 0x83
  bytes[12] = 0x95
  bytes[13] = 0xA7
  bytes[14] = 0xB9
  bytes[15] = 0xCB
  for i in 16..<144 {
    bytes[i] = ((i * 7 + 3) % 256).to_byte()
  }
  let buf = Bytes::from_array(bytes)
  let out : Array[Float] = Array::make(256, 0.0)
  dequant_row(12, buf, 0, 256, out, 0)
  let got = dot_q4_k(buf, 0, 256, out, 0)
  let mut want : Float = 0.0
  for i in 0..<256 {
    want += out[i] * out[i]
  }
  assert_eq(got, want)
}

///|
test "fused dot matches dequant for q6_k" {
  // one block of Q6_K (256 weights, 210 bytes): ql[128], qh[64], sc[16], d
  let bytes : Array[Byte] = Array::make(210, b'\x00')
  for i in 0..<210 {
    bytes[i] = ((i * 13 + 5) % 256).to_byte()
  }
  bytes[208] = 0x00
  bytes[209] = 0x3C // d = 1.0
  let buf = Bytes::from_array(bytes)
  let out : Array[Float] = Array::make(256, 0.0)
  dequant_row(14, buf, 0, 256, out, 0)
  let got = dot_q6_k(buf, 0, 256, out, 0)
  let mut want : Float = 0.0
  for i in 0..<256 {
    want += out[i] * out[i]
  }
  // float32 accumulation order differs; allow small relative error
  let diff = (got - want).abs()
  assert_true(diff < want * 0.001)
}
