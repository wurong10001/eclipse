// Tensor views over a parsed GGUF file, with row-wise dequantization.
//
// GGUF stores 2D weights as [ne0, ne1] in row-major order with ne0 the
// fastest-changing dimension: row `i` occupies `i * row_bytes` bytes and
// holds `ne0` logical elements.

///|
/// A view onto one tensor inside a parsed GGUF file.
pub struct Tensor {
  name : String
  dtype : UInt32
  ne : Array[UInt64]
  data : Bytes
  base : Int64
  row_bytes : Int64
}

///|
/// Number of logical elements in one row (`ne[0]`).
pub fn Tensor::row_len(self : Tensor) -> Int32 {
  if self.ne.length() == 0 {
    0
  } else {
    self.ne[0].to_int()
  }
}

///|
/// Number of rows (product of `ne[1..]`).
pub fn Tensor::n_rows(self : Tensor) -> Int32 {
  let mut n : Int32 = 1
  for i in 1..<self.ne.length() {
    n *= self.ne[i].to_int()
  }
  n
}

///|
/// Byte offset of row `row` inside the file buffer.
pub fn Tensor::row_byte_offset(self : Tensor, row : Int32) -> Int64 {
  self.base + row.to_int64() * self.row_bytes
}

///|
/// Build a tensor view by name; `None` if the tensor is absent.
pub fn Tensor::from_gguf(f : @gguf.GgufFile, name : String) -> Tensor? raise {
  match f.tensor(name) {
    Some(info) => {
      let (block, size) = @gguf.dtype_layout(info.dtype)
      let row_len = if info.dims.length() == 0 {
        0
      } else {
        info.dims[0].to_int()
      }
      let row_bytes = row_len.to_int64() /
        block.reinterpret_as_int64() *
        size.reinterpret_as_int64()
      Some({
        name,
        dtype: info.dtype,
        ne: info.dims,
        data: f.data,
        base: (f.data_offset + info.offset).reinterpret_as_int64(),
        row_bytes,
      })
    }
    None => None
  }
}

///|
/// Build a tensor view by name, failing if absent.
fn require_tensor(f : @gguf.GgufFile, name : String) -> Tensor raise {
  match Tensor::from_gguf(f, name) {
    Some(t) => t
    None => fail("engine: required tensor '\{name}' not found in model")
  }
}

///|
/// Dequantize row `row` into `out` at offset `off`.
pub fn Tensor::dequant_row(
  self : Tensor,
  row : Int32,
  out : Array[Float],
  off : Int32,
) -> Unit raise {
  let n = self.row_len()
  if n == 0 {
    return
  }
  let p = self.row_byte_offset(row).to_int()
  dequant_row(self.dtype, self.data, p, n, out, off)
}

///|
/// Fused dot products: dequantize and accumulate without staging through
/// `scratch`, which is roughly 2x faster than dequant + dot.
fn dot_f32(
  buf : Bytes,
  p : Int32,
  n : Int32,
  x : Array[Float],
  xi : Int32,
) -> Float {
  let mut sum : Float = 0.0
  for i in 0..<n {
    sum += Float::reinterpret_from_uint(read_u32_at(buf, p + i * 4)) * x[xi + i]
  }
  sum
}

///|
fn dot_q8_0(
  buf : Bytes,
  p : Int32,
  n : Int32,
  x : Array[Float],
  xi : Int32,
) -> Float {
  let nb = n / 32
  let mut pos = p
  let mut xo = xi
  let zero : Float = 0.0
  let mut sum : Float = zero
  for _ in 0..<nb {
    let d = read_f16(buf, pos)
    pos += 2
    for j in 0..<32 {
      sum += Float::from_int(i8_of(buf[pos + j])) * d * x[xo + j]
    }
    pos += 32
    xo += 32
  }
  sum
}

///|
fn dot_q5_0(
  buf : Bytes,
  p : Int32,
  n : Int32,
  x : Array[Float],
  xi : Int32,
) -> Float {
  let nb = n / 32
  let mut pos = p
  let mut xo = xi
  let zero : Float = 0.0
  let mut sum : Float = zero
  for _ in 0..<nb {
    let d = read_f16(buf, pos)
    let qh = read_u32_at(buf, pos + 2)
    let qs = pos + 6
    for j in 0..<16 {
      let xh_0 = (qh >> j << 4) & 0x10
      let xh_1 = (qh >> (j + 12)) & 0x10
      let q0 = ((buf[qs + j].to_int() & 0x0F) | xh_0.to_int()) - 16
      let q1 = ((buf[qs + j].to_int() >> 4) | xh_1.to_int()) - 16
      sum += Float::from_int(q0) * d * x[xo + j]
      sum += Float::from_int(q1) * d * x[xo + 16 + j]
    }
    pos += 22
    xo += 32
  }
  sum
}

///|
fn dot_q4_k(
  buf : Bytes,
  p : Int32,
  n : Int32,
  x : Array[Float],
  xi : Int32,
) -> Float {
  let nb = n / 256
  let mut pos = p
  let mut xo = xi
  let zero : Float = 0.0
  let mut sum : Float = zero
  for _ in 0..<nb {
    let d = read_f16(buf, pos)
    let min = read_f16(buf, pos + 2)
    let scales = pos + 4
    let mut q = pos + 16
    let mut si = 0
    for _ in 0..<(256 / 64) {
      let (sc1, m1) = get_scale_min_k4(si + 0, scales, buf)
      let d1 = d * Float::from_int(sc1)
      let m1f = min * Float::from_int(m1)
      let (sc2, m2) = get_scale_min_k4(si + 1, scales, buf)
      let d2 = d * Float::from_int(sc2)
      let m2f = min * Float::from_int(m2)
      for l in 0..<32 {
        let w1 = Float::from_int(buf[q + l].to_int() & 0x0F) * d1 - m1f
        sum += w1 * x[xo + l]
      }
      for l in 0..<32 {
        let w2 = Float::from_int(buf[q + l].to_int() >> 4) * d2 - m2f
        sum += w2 * x[xo + 32 + l]
      }
      q += 32
      si += 2
      xo += 64
    }
    pos += 144
    xo = xi + (pos - p) / 144 * 256
  }
  sum
}

///|
fn dot_q6_k(
  buf : Bytes,
  p : Int32,
  n : Int32,
  x : Array[Float],
  xi : Int32,
) -> Float {
  let nb = n / 256
  let zero : Float = 0.0
  let mut sum : Float = zero
  let mut blk = p
  let mut xo = xi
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
        sum += d * s1 * Float::from_int(q1) * x[xo + l + 0]
        sum += d * s2 * Float::from_int(q2) * x[xo + l + 32]
        sum += d * s3 * Float::from_int(q3) * x[xo + l + 64]
        sum += d * s4 * Float::from_int(q4) * x[xo + l + 96]
      }
      ql += 64
      qh += 32
      sc += 8
      xo += 128
    }
    blk += 210
  }
  sum
}

///|
///Dot product of row `row` with the vector `x[x_off..]`.
/// Row data is dequantized into `scratch` first.
pub fn Tensor::row_dot(
  self : Tensor,
  row : Int32,
  x : Array[Float],
  x_off : Int32,
  scratch : Array[Float],
) -> Float raise {
  let n = self.row_len()
  if n == 0 {
    return 0.0
  }
  let p = self.row_byte_offset(row).to_int()
  match self.dtype {
    0 => dot_f32(self.data, p, n, x, x_off)
    8 => dot_q8_0(self.data, p, n, x, x_off)
    6 => dot_q5_0(self.data, p, n, x, x_off)
    12 => dot_q4_k(self.data, p, n, x, x_off)
    14 => dot_q6_k(self.data, p, n, x, x_off)
    _ => {
      dequant_row(self.dtype, self.data, p, n, scratch, 0)
      let zero : Float = 0.0
      let mut sum : Float = zero
      for i in 0..<n {
        sum += scratch[i] * x[x_off + i]
      }
      sum
    }
  }
}

///|
/// Read element `i` of a 1D F32 tensor (norms, biases).
pub fn Tensor::get_f32(self : Tensor, i : Int32) -> Float raise {
  let p = self.row_byte_offset(0).to_int()
  Float::reinterpret_from_uint(
    self.data[p + i * 4]
    .to_uint()
    .lor(self.data[p + i * 4 + 1].to_uint() << 8)
    .lor(self.data[p + i * 4 + 2].to_uint() << 16)
    .lor(self.data[p + i * 4 + 3].to_uint() << 24),
  )
}
