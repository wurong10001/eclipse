///|
test "dtype layouts" {
  let (w, b) = @gguf.dtype_layout(12) catch { _ => (0UL, 0UL) }
  assert_eq(w, 256UL)
  assert_eq(b, 144UL)
  let (w2, b2) = @gguf.dtype_layout(6) catch { _ => (0UL, 0UL) }
  assert_eq(w2, 32UL)
  assert_eq(b2, 22UL)
}
