// HTTP helpers for the serve entry point.

///|
/// ASCII lowercase for HTTP header names.
fn lower(s : String) -> String {
  let buf = StringBuilder()
  for c in s {
    buf.write_char(c.to_ascii_lowercase())
  }
  buf.to_string()
}
