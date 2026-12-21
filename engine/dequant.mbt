// Dequantization of GGML quantized rows.
// Formulas follow ggml/src/ggml-quants.c of llama.cpp.

///|
/// Convert a little-endian f16 bit pattern to a Float.
fn f16_to_f32(u : UInt32) -> Float {
  let sign = u >> 15
  let exp = (u >> 10) & 31
  let man = u & 0x3FF
  let bits : UInt32 = if exp == 0 {
    if man == 0 {
      sign << 31 // signed zero
    } else {
      // subnormal: normalize the mantissa
      let mut m = man
      let mut e : UInt32 = 0
      while (m & 0x400) == 0 {
        m = m << 1
        e += 1
      }
      (sign << 31).lor((113 - e) << 23).lor((m & 0x3FF) << 13)
    }
  } else if exp == 31 {
    // inf or nan
    (sign << 31).lor(0x7F800000).lor(man << 13)
  } else {
    (sign << 31).lor((exp + 112) << 23).lor(man << 13)
  }
  Float::reinterpret_from_uint(bits)
}

///|
/// Read a little-endian f16 at byte position `p` of `buf`.
fn read_f16(buf : Bytes, p : Int32) -> Float {
  let u = buf[p].to_uint().lor(buf[p + 1].to_uint() << 8)
  f16_to_f32(u)
}

///|
/// Read a little-endian u32 at byte position `p` of `buf`.
fn read_u32_at(buf : Bytes, p : Int32) -> UInt32 {
  buf[p]
  .to_uint()
  .lor(buf[p + 1].to_uint() << 8)
  .lor(buf[p + 2].to_uint() << 16)
  .lor(buf[p + 3].to_uint() << 24)
}

///|
/// Interpret a byte as a signed int8.
fn i8_of(b : Byte) -> Int32 {
  let v = b.to_int()
  if v > 127 {
    v - 256
  } else {
    v
  }
}

///|
/// Dequantize one row of F32 data into `out`.
fn dequant_row_f32(
  buf : Bytes,
  p : Int32,
  n : Int32,
  out : Array[Float],
  oi : Int32,
) -> Unit {
  for i in 0..<n {
    out[oi + i] = Float::reinterpret_from_uint(read_u32_at(buf, p + i * 4))
  }
}

///|
/// Dequantize one row of Q8_0 data into `out` (n must be a multiple of 32).
fn dequant_row_q8_0(
  buf : Bytes,
  p : Int32,
  n : Int32,
  out : Array[Float],
  oi : Int32,
) -> Unit {
  let nb = n / 32
  let mut pos = p
  let mut o = oi
  for _ in 0..<nb {
    let d = read_f16(buf, pos)
    pos += 2
    for j in 0..<32 {
      out[o + j] = Float::from_double(i8_of(buf[pos + j]).to_double()) * d
    }
    pos += 32
    o += 32
  }
}

///|
/// Dequantize one row of Q5_0 data into `out` (n must be a multiple of 32).
fn dequant_row_q5_0(
  buf : Bytes,
  p : Int32,
  n : Int32,
  out : Array[Float],
  oi : Int32,
) -> Unit {
  let nb = n / 32
  let mut pos = p
  let mut o = oi
  for _ in 0..<nb {
    let d = read_f16(buf, pos)
    let qh = read_u32_at(buf, pos + 2)
    let qs = pos + 6
    for j in 0..<16 {
      let xh_0 = (qh >> j << 4) & 0x10
      let xh_1 = (qh >> (j + 12)) & 0x10
      let q0 = (buf[qs + j].to_int() & 0x0F) | xh_0.to_int()
      let q1 = (buf[qs + j].to_int() >> 4) | xh_1.to_int()
      out[o + j] = Float::from_double((q0 - 16).to_double()) * d
      out[o + 16 + j] = Float::from_double((q1 - 16).to_double()) * d
    }
    pos += 22
    o += 32
  }
}

///|
/// Look up the 6-bit scale/min pair `j` inside a Q4_K/Q5_K `scales` field.
fn get_scale_min_k4(j : Int32, q : Int32, buf : Bytes) -> (Int32, Int32) {
  // buf is the 12-byte scales field; q is its start offset
  if j < 4 {
    (buf[q + j].to_int() & 63, buf[q + j + 4].to_int() & 63)
  } else {
    let sc = (buf[q + j + 4].to_int() & 0x0F) |
      (buf[q + j - 4].to_int() >> 6 << 4)
    let m = (buf[q + j + 4].to_int() >> 4) | (buf[q + j].to_int() >> 6 << 4)
    (sc, m)
  }
}

///|
/// Dequantize one row of Q4_K data into `out` (n must be a multiple of 256).
fn dequant_row_q4_k(
  buf : Bytes,
  p : Int32,
  n : Int32,
  out : Array[Float],
  oi : Int32,
) -> Unit {
  let nb = n / 256
  let mut pos = p
  let mut o = oi
  for _ in 0..<nb {
    let d = read_f16(buf, pos)
    let min = read_f16(buf, pos + 2)
    let scales = pos + 4
    let qs = pos + 16
    let mut si = 0
    let mut q = qs
    for _ in 0..<(256 / 64) {
      let (sc1, m1) = get_scale_min_k4(si + 0, scales, buf)
      let d1 = d * Float::from_double(sc1.to_double())
      let m1f = min * Float::from_double(m1.to_double())
      let (sc2, m2) = get_scale_min_k4(si + 1, scales, buf)
      let d2 = d * Float::from_double(sc2.to_double())
      let m2f = min * Float::from_double(m2.to_double())
      for l in 0..<32 {
        out[o + l] = Float::from_int(buf[q + l].to_int() & 0x0F) * d1 - m1f
      }
      for l in 0..<32 {
        out[o + 32 + l] = Float::from_int(buf[q + l].to_int() >> 4) * d2 - m2f
      }
      q += 32
      o += 64
      si += 2
    }
    pos += 144
  }
}

///|
/// Dequantize one row of Q6_K data into `out` (n must be a multiple of 256).
fn dequant_row_q6_k(
  buf : Bytes,
  p : Int32,
  n : Int32,
  out : Array[Float],
  oi : Int32,
) -> Unit {
  let nb = n / 256
  let mut blk = p
  let mut o = oi
  for _ in 0..<nb {
    let d = read_f16(buf, blk + 208)
    let mut ql = blk
    let mut qh = blk + 128
    let mut sc = blk + 192
    for _ in 0..<(256 / 128) {
      for l in 0..<32 {
        let si = l / 16
        let q1 = (
            (buf[ql + l].to_int() & 0x0F) |
            (((buf[qh + l].to_int() >> 0) & 3) << 4)
          ) -
          32
        let q2 = (
            (buf[ql + l + 32].to_int() & 0x0F) |
            (((buf[qh + l].to_int() >> 2) & 3) << 4)
          ) -
          32
        let q3 = (
            (buf[ql + l].to_int() >> 4) |
            (((buf[qh + l].to_int() >> 4) & 3) << 4)
          ) -
          32
        let q4 = (
            (buf[ql + l + 32].to_int() >> 4) |
            (((buf[qh + l].to_int() >> 6) & 3) << 4)
          ) -
          32
        let s1 = Float::from_int(i8_of(buf[sc + si + 0]))
        let s2 = Float::from_int(i8_of(buf[sc + si + 2]))
        let s3 = Float::from_int(i8_of(buf[sc + si + 4]))
        let s4 = Float::from_int(i8_of(buf[sc + si + 6]))
        out[o + l + 0] = d * s1 * Float::from_int(q1)
        out[o + l + 32] = d * s2 * Float::from_int(q2)
        out[o + l + 64] = d * s3 * Float::from_int(q3)
        out[o + l + 96] = d * s4 * Float::from_int(q4)
      }
      o += 128
      ql += 64
      qh += 32
      sc += 8
    }
    blk += 210
  }
}

///|
/// Dequantize `n` elements of one row starting at byte `p` into `out`,
/// honoring the ggml dtype. `off` is the write offset inside `out`.
pub fn dequant_row(
  dtype : UInt32,
  buf : Bytes,
  p : Int32,
  n : Int32,
  out : Array[Float],
  off : Int32,
) -> Unit raise {
  match dtype {
    0 => dequant_row_f32(buf, p, n, out, off)
    8 => dequant_row_q8_0(buf, p, n, out, off)
    6 => dequant_row_q5_0(buf, p, n, out, off)
    12 => dequant_row_q4_k(buf, p, n, out, off)
    14 => dequant_row_q6_k(buf, p, n, out, off)
    1 => dequant_row_f16(buf, p, n, out, off)
    _ => fail("engine: dequant for dtype \{dtype} not implemented")
  }
}

///|
/// Dequantize little-endian f16 values.
fn dequant_row_f16(
  buf : Bytes,
  p : Int32,
  n : Int32,
  out : Array[Float],
  oi : Int32,
) -> Unit {
  for i in 0..<n {
    out[oi + i] = read_f16(buf, p + i * 2)
  }
}
