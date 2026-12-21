///|
test "byte_to_code / code_to_byte roundtrip" {
  for b in 0..<256 {
    let code = byte_to_code(b)
    assert_true(code_to_byte(code) is Some(_))
    match code_to_byte(code) {
      Some(back) => assert_eq(back, b)
      None => fail("unreachable")
    }
  }
}

///|
test "gpt2 byte level mapping values" {
  assert_eq(byte_to_code(32), 288) // ' ' maps to U+0120
  assert_eq(byte_to_code(173), 323) // soft hyphen maps to U+0143
  assert_eq(byte_to_code(0), 256)
  assert_eq(byte_to_code(255), 255)
  assert_eq(byte_to_code(33), 33) // '!' stays
}

///|
test "decode utf8 lossy" {
  let bytes : Array[Byte] = [
    b'\xE4', b'\xBD', b'\xA0', b'\xE5', b'\xA5', b'\xBD', // 你好
  ]
  assert_eq(decode_utf8_lossy(bytes), "\u{4F60}\u{597D}")
  let bad : Array[Byte] = [b'\xE4', b'\xBD'] // incomplete
  assert_eq(decode_utf8_lossy(bad), "\u{FFFD}\u{FFFD}")
}

///|
test "stream decoder defers partial sequence" {
  let d = StreamDecoder::new()
  let s1 = d.feed([b'\xE4', b'\xBD'])
  assert_eq(s1, "")
  let s2 = d.feed([b'\xA0', b'\xE5', b'\xA5'])
  assert_eq(s2, "\u{4F60}")
  let s3 = d.feed([b'\xBD'])
  assert_eq(s3, "\u{597D}")
}

///|
test "contraction matching" {
  let chars : Array[Char] = "I'll don't we'VE I'M".iter().to_array()
  assert_eq(contraction_len(chars, 1), 3) // 'll
  assert_eq(contraction_len(chars, 0), 0)
  let chars2 : Array[Char] = "it's".iter().to_array()
  assert_eq(contraction_len(chars2, 2), 2) // 's
}

///|
test "push utf8 encodes code points" {
  let out : Array[Byte] = []
  push_utf8(65, out) // 'A'
  push_utf8(0x4E2D, out) // 中
  push_utf8(0x1F600, out) // emoji
  let s = decode_utf8_lossy(out)
  assert_eq(s, "A\u{4E2D}\u{1F600}")
}
