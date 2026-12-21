// GGUF binary format parser.
// Format reference: ggml/include/gguf.h of llama.cpp.
//
// Layout (all integers little-endian):
//   1. magic "GGUF" (4 bytes)
//   2. version (u32)
//   3. tensor count (i64)
//   4. kv count (i64)
//   5. kv pairs:  key (u64 len + bytes), value type (i32), value
//      (arrays are: i32 elem type + u64 len + elements)
//   6. tensor infos: name (u64 len + bytes), n_dims (u32),
//      dims (i64 each), dtype (i32), offset (u64)
//   7. tensor data blob, aligned to `general.alignment` (default 32)

///|
/// A metadata value from the GGUF key-value section.
pub(all) enum GgufValue {
  I8(Int64)
  I16(Int64)
  I32(Int64)
  I64(Int64)
  U8(UInt64)
  U16(UInt64)
  U32(UInt64)
  U64(UInt64)
  F32(Double)
  F64(Double)
  Boolean(Bool)
  Str(String)
  Arr(Array[GgufValue])
}

///|
/// Format a metadata value for display (long values are abbreviated).
pub fn GgufValue::display(self : GgufValue) -> String {
  match self {
    I8(v) | I16(v) | I32(v) | I64(v) => v.to_string()
    U8(v) | U16(v) | U32(v) | U64(v) => v.to_string()
    F32(v) | F64(v) => v.to_string()
    Boolean(v) => v.to_string()
    Str(v) => v
    Arr(items) => "<array of \{items.length()}>"
  }
}

///|
fn GgufValue::as_int(self : GgufValue) -> Int64? {
  match self {
    I8(v) | I16(v) | I32(v) | I64(v) => Some(v)
    U8(v) => Some(v.reinterpret_as_int64())
    U16(v) => Some(v.reinterpret_as_int64())
    U32(v) => Some(v.reinterpret_as_int64())
    U64(v) => Some(v.reinterpret_as_int64())
    _ => None
  }
}

///|
fn GgufValue::as_uint(self : GgufValue) -> UInt64? {
  match self {
    U8(v) | U16(v) | U32(v) | U64(v) => Some(v)
    _ => None
  }
}

///|
fn GgufValue::as_string(self : GgufValue) -> String? {
  match self {
    Str(v) => Some(v)
    _ => None
  }
}

///|
/// A tensor directory entry: shape, dtype and offset into the data blob.
pub struct GgufTensorInfo {
  name : String
  dims : Array[UInt64]
  dtype : UInt32
  offset : UInt64
}

///|
/// Number of elements (product of dims).
pub fn GgufTensorInfo::nelems(self : GgufTensorInfo) -> UInt64 {
  let mut n : UInt64 = 1
  for d in self.dims {
    n = n * d
  }
  n
}

///|
/// Packed size of this tensor in bytes.
pub fn GgufTensorInfo::byte_size(self : GgufTensorInfo) -> UInt64 raise {
  let (block, size) = dtype_layout(self.dtype)
  self.nelems() / block * size
}

///|
/// A parsed GGUF file: metadata, tensor directory, data layout and the
/// raw file bytes (tensor data is accessed via `data` + `data_offset`).
pub struct GgufFile {
  version : UInt32
  tensor_count : UInt64
  metadata_count : UInt64
  metadata : Map[String, GgufValue]
  tensors : Array[GgufTensorInfo]
  alignment : UInt32
  data_offset : UInt64
  file_size : Int64
  data : Bytes
}

///|
pub fn GgufFile::meta(self : GgufFile, key : String) -> GgufValue? {
  self.metadata.get(key)
}

///|
pub fn GgufFile::meta_string(self : GgufFile, key : String) -> String? {
  match self.metadata.get(key) {
    Some(v) => v.as_string()
    None => None
  }
}

///|
pub fn GgufFile::meta_int(self : GgufFile, key : String) -> Int64? {
  match self.metadata.get(key) {
    Some(v) => v.as_int()
    None => None
  }
}

///|
pub fn GgufFile::meta_uint(self : GgufFile, key : String) -> UInt64? {
  match self.metadata.get(key) {
    Some(v) => v.as_uint()
    None => None
  }
}

///|
pub fn GgufFile::meta_array_len(self : GgufFile, key : String) -> Int32? {
  match self.metadata.get(key) {
    Some(Arr(items)) => Some(items.length())
    _ => None
  }
}

///|
/// Total parameter count across all tensors.
pub fn GgufFile::param_count(self : GgufFile) -> UInt64 {
  let mut total : UInt64 = 0
  for t in self.tensors {
    total += t.nelems()
  }
  total
}

///|
/// Per-dtype stats: dtype name -> (tensor count, element count).
pub fn GgufFile::quant_stats(self : GgufFile) -> Map[String, (UInt64, UInt64)] {
  let stats : Map[String, (UInt64, UInt64)] = Map([])
  for t in self.tensors {
    let name = dtype_name(t.dtype)
    let (cnt, elems) = stats.get_or_default(name, (0, 0))
    stats.set(name, (cnt + 1, elems + t.nelems()))
  }
  stats
}

///|
/// Look up a tensor by name.
pub fn GgufFile::tensor(self : GgufFile, name : String) -> GgufTensorInfo? {
  for t in self.tensors {
    if t.name == name {
      return Some(t)
    }
  }
  None
}

///|
priv struct Reader {
  buf : Bytes
  mut pos : Int32
}

///|
fn Reader::new(buf : Bytes) -> Reader {
  { buf, pos: 0, }
}

///|
fn Reader::remaining(self : Reader) -> Int32 {
  self.buf.length() - self.pos
}

///|
fn Reader::require(self : Reader, n : Int32) -> Unit raise {
  if self.remaining() < n {
    fail("gguf: unexpected end of file at byte \{self.pos} (need \{n} more)")
  }
}

///|
fn Reader::read_byte(self : Reader) -> Byte raise {
  self.require(1)
  let b = self.buf.at(self.pos)
  self.pos += 1
  b
}

///|
fn Reader::read_u16(self : Reader) -> UInt16 raise {
  self.require(2)
  let p = self.pos
  let buf = self.buf
  let v = buf.at(p).to_uint().lor(buf.at(p + 1).to_uint() << 8).to_uint16()
  self.pos = p + 2
  v
}

///|
fn Reader::read_u32(self : Reader) -> UInt32 raise {
  self.require(4)
  let p = self.pos
  let buf = self.buf
  let v = buf
    .at(p)
    .to_uint()
    .lor(buf.at(p + 1).to_uint() << 8)
    .lor(buf.at(p + 2).to_uint() << 16)
    .lor(buf.at(p + 3).to_uint() << 24)
  self.pos = p + 4
  v
}

///|
fn Reader::read_u64(self : Reader) -> UInt64 raise {
  self.require(8)
  let p = self.pos
  let buf = self.buf
  let mut v : UInt64 = buf.at(p).to_uint64()
  v = v.lor(buf.at(p + 1).to_uint64() << 8)
  v = v.lor(buf.at(p + 2).to_uint64() << 16)
  v = v.lor(buf.at(p + 3).to_uint64() << 24)
  v = v.lor(buf.at(p + 4).to_uint64() << 32)
  v = v.lor(buf.at(p + 5).to_uint64() << 40)
  v = v.lor(buf.at(p + 6).to_uint64() << 48)
  v = v.lor(buf.at(p + 7).to_uint64() << 56)
  self.pos = p + 8
  v
}

///|
fn Reader::read_i32(self : Reader) -> Int32 raise {
  self.read_u32().reinterpret_as_int()
}

///|
fn Reader::read_i64(self : Reader) -> Int64 raise {
  self.read_u64().reinterpret_as_int64()
}

///|
fn Reader::read_f32(self : Reader) -> Float raise {
  Float::reinterpret_from_uint(self.read_u32())
}

///|
fn Reader::read_f64(self : Reader) -> Double raise {
  self.read_u64().reinterpret_as_double()
}

///|
fn Reader::read_i8(self : Reader) -> Int64 raise {
  let v = self.read_byte().to_int()
  (if v > 127 { v - 256 } else { v }).to_int64()
}

///|
fn Reader::read_i16(self : Reader) -> Int64 raise {
  let v = self.read_u16().to_int()
  (if v > 32767 { v - 65536 } else { v }).to_int64()
}

///|
fn Reader::read_string(self : Reader) -> String raise {
  let len = self.read_u64().to_int()
  if len < 0 || len > self.remaining() {
    fail("gguf: invalid string length \{len} at byte \{self.pos}")
  }
  let p = self.pos
  self.pos += len
  @utf8.decode_lossy(self.buf.unsafe_view(start=p, end=p + len))
}

///|
fn Reader::read_value(self : Reader, tag : Int32) -> GgufValue raise {
  match tag {
    0 => U8(self.read_byte().to_uint64())
    1 => I8(self.read_i8())
    2 => U16(self.read_u16().to_uint64())
    3 => I16(self.read_i16())
    4 => U32(self.read_u32().to_uint64())
    5 => I32(self.read_i32().to_int64())
    6 => F32(self.read_f32().to_double())
    7 => Boolean(self.read_i8() != 0)
    8 => Str(self.read_string())
    9 => {
      let elem_type = self.read_i32()
      let n = self.read_u64().to_int()
      if n < 0 {
        fail("gguf: negative array length \{n}")
      }
      let items : Array[GgufValue] = []
      for _ in 0..<n {
        items.push(self.read_value(elem_type))
      }
      Arr(items)
    }
    10 => U64(self.read_u64())
    11 => I64(self.read_i64())
    12 => F64(self.read_f64())
    _ => fail("gguf: unknown metadata value type \{tag}")
  }
}

///|
fn align_up(v : UInt64, a : UInt32) -> UInt64 {
  let aa = a.to_uint64()
  if aa == 0 {
    return v
  }
  (v + aa - 1) / aa * aa
}

///|
/// Load and parse a GGUF file into memory.
pub async fn load(path : String) -> GgufFile {
  let buf = @fs.read_binary(path)
  let r = Reader::new(buf)
  let gguf_magic : UInt32 = 0x46554747 // "GGUF"
  let magic = r.read_u32()
  if magic != gguf_magic {
    fail("gguf: bad magic 0x\{magic}, not a GGUF file")
  }
  let version = r.read_u32()
  if version != 3 {
    fail("gguf: unsupported GGUF version \{version} (expected 3)")
  }
  let tensor_count = r.read_i64().reinterpret_as_uint64()
  let kv_count = r.read_i64().reinterpret_as_uint64()
  let metadata : Map[String, GgufValue] = Map([])
  for _ in 0..<kv_count.to_int() {
    let key = r.read_string()
    let tag = r.read_i32()
    metadata.set(key, r.read_value(tag))
  }
  let alignment : UInt32 = match metadata.get("general.alignment") {
    Some(v) =>
      match v {
        U32(u) => u.to_uint()
        U64(u) => u.to_uint()
        _ => 32
      }
    None => 32
  }
  let tensors : Array[GgufTensorInfo] = []
  for _ in 0..<tensor_count.to_int() {
    let name = r.read_string()
    let n_dims = r.read_u32()
    let dims : Array[UInt64] = []
    for _ in 0..<n_dims.reinterpret_as_int() {
      dims.push(r.read_i64().reinterpret_as_uint64())
    }
    let dtype = r.read_u32()
    let _ = dtype_layout(dtype) // validate known dtype
    let offset = r.read_u64()
    tensors.push({ name, dims, dtype, offset, })
  }
  let header_end = r.pos.to_uint64()
  let data_offset = align_up(header_end, alignment)
  let file_size = buf.length().to_int64()
  let data_end_limit = file_size.reinterpret_as_uint64()
  for t in tensors {
    let end = data_offset + t.offset + t.byte_size()
    if end > data_end_limit {
      fail("gguf: tensor '\{t.name}' extends past end of file")
    }
  }
  {
    version,
    tensor_count,
    metadata_count: kv_count,
    metadata,
    tensors,
    alignment,
    data_offset,
    file_size,
    data: buf,
  }
}
