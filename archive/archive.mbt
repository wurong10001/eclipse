// Conversation archive: dialogues are stored as JSON token id arrays in a
// directory, so a saved chat can be resumed exactly (same tokens, same
// BPE boundaries as a fresh encoding).

///|
pub struct Archive {
  dir : String
}

///|
pub fn Archive::new(dir : String) -> Archive {
  { dir, }
}

///|
pub fn Archive::path(self : Archive, name : String) -> String {
  self.dir + "/" + name + ".json"
}

///|
/// Make sure the archive directory exists.
pub async fn Archive::ensure(self : Archive) -> Unit {
  if not(@fs.exists(self.dir)) {
    @fs.mkdir(self.dir, recursive=true, allow_existing=true)
  }
}

///|
/// Save a dialogue (token ids) under `name`.
pub async fn Archive::save(
  self : Archive,
  name : String,
  ids : Array[Int32],
) -> Unit {
  self.ensure()
  let buf = StringBuilder()
  buf.write_string("[")
  for i, id in ids {
    if i > 0 {
      buf.write_string(",")
    }
    buf.write_string(id.to_string())
  }
  buf.write_string("]")
  @fs.write_binary(self.path(name), @utf8.encode(buf.to_string()))
}

///|
/// Load a dialogue by name.
pub async fn Archive::load(self : Archive, name : String) -> Array[Int32]? {
  let path = self.path(name)
  if not(@fs.exists(path)) {
    return None
  }
  let text = @fs.read_text(path)
  let t = text.trim()
  if t.length() < 2 {
    return None
  }
  // parse "[1,2,3]"
  let inner = if t[0] == '[' && t[t.length() - 1] == ']' {
    t[1:t.length() - 1].to_string()
  } else {
    return None
  }
  let ids : Array[Int32] = []
  for part in inner.split(",") {
    let s = part.to_string().trim()
    if s != "" {
      let v = @string.parse_int(s) catch { _ => return None }
      ids.push(v)
    }
  }
  Some(ids)
}

///|
/// List saved dialogues (file stems).
pub async fn Archive::list(self : Archive) -> Array[String] {
  if not(@fs.exists(self.dir)) {
    return []
  }
  let names : Array[String] = []
  for f in @fs.readdir(self.dir) {
    if f.length() >= 5 && f[f.length() - 5:] == ".json" {
      names.push(f[:f.length() - 5].to_string())
    }
  }
  names
}
