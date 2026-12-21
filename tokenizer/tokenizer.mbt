// GPT-2 style byte-level BPE tokenizer driven by GGUF metadata.
//
// Qwen2.5 uses a GPT-2 byte-level vocabulary with a Qwen2 pre-tokenizer.
// The pre-tokenizer regex is:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// The core regex engine has no lookahead, so the last two whitespace
// alternatives are implemented by hand in `pretokenize`.

///|
pub struct Tokenizer {
  vocab : Map[String, Int32]
  tokens : Array[String]
  token_types : Array[Int32]
  merges : Map[String, Int32]
  specials : Array[(String, Int32)]
  eos : Int32
}

///|
fn meta_tokens(f : @gguf.GgufFile, key : String) -> Array[String] raise {
  match f.meta(key) {
    Some(Arr(items)) => {
      let out : Array[String] = []
      for it in items {
        match it {
          Str(s) => out.push(s)
          _ => fail("tokenizer: \{key} should be an array of strings")
        }
      }
      out
    }
    _ => fail("tokenizer: missing metadata \{key}")
  }
}

///|
fn meta_ints(f : @gguf.GgufFile, key : String) -> Array[Int32] raise {
  match f.meta(key) {
    Some(Arr(items)) => {
      let out : Array[Int32] = []
      for it in items {
        match it {
          I32(v) | I64(v) | I16(v) | I8(v) => out.push(v.to_int())
          U32(v) | U64(v) | U16(v) | U8(v) => out.push(v.to_int())
          _ => fail("tokenizer: \{key} should be an array of integers")
        }
      }
      out
    }
    _ => fail("tokenizer: missing metadata \{key}")
  }
}

///|
/// Build a tokenizer from a parsed GGUF model file.
pub fn Tokenizer::from_gguf(f : @gguf.GgufFile) -> Tokenizer raise {
  let tokens = meta_tokens(f, "tokenizer.ggml.tokens")
  let token_types = meta_ints(f, "tokenizer.ggml.token_type")
  let merges_arr = meta_tokens(f, "tokenizer.ggml.merges")
  let vocab : Map[String, Int32] = Map([])
  for i, tok in tokens {
    vocab.set(tok, i)
  }
  let merges : Map[String, Int32] = Map([])
  for i, m in merges_arr {
    merges.set(m, i)
  }
  let specials : Array[(String, Int32)] = []
  for i, tok in tokens {
    if i < token_types.length() && token_types[i] == 3 {
      specials.push((tok, i))
    }
  }
  let eos = match f.meta_int("tokenizer.ggml.eos_token_id") {
    Some(v) => v.to_int()
    None => 151645
  }
  { vocab, tokens, token_types, merges, specials, eos, }
}

///|
pub fn Tokenizer::eos_id(self : Tokenizer) -> Int32 {
  self.eos
}

///|
pub fn Tokenizer::vocab_size(self : Tokenizer) -> Int32 {
  self.tokens.length()
}

///|
pub fn Tokenizer::token_type(self : Tokenizer, id : Int32) -> Int32 {
  if id >= 0 && id < self.token_types.length() {
    self.token_types[id]
  } else {
    1
  }
}

///|
/// Look up a token id by its literal string.
pub fn Tokenizer::token_id(self : Tokenizer, text : String) -> Int32? {
  self.vocab.get(text)
}

///|
/// Is this a Unicode letter (approximation of `\p{L}`)? Covers Latin,
/// Greek, Cyrillic, CJK, Hiragana, Katakana,Hangul and other common ranges.
fn is_unicode_letter(c : Char) -> Bool {
  let n = c.to_int()
  if n < 0xAA {
    // quick path: ASCII letters
    return (n >= 65 && n <= 90) || (n >= 97 && n <= 122)
  }
  if n >= 0xAA && n <= 0x052F {
    // Latin-1 supplement, Latin Extended, Greek, Cyrillic and extensions
    return !(n >= 0x370 && n <= 0x377) && !(n >= 0x37A && n <= 0x37F)
  }
  if n >= 0x0531 && n <= 0x058F {
    return !(n >= 0x0559 && n <= 0x055F) // Armenian
  }
  if n >= 0x0620 && n <= 0x064A {
    return true // Arabic
  }
  if n >= 0x066E && n <= 0x06D5 {
    return true // Arabic extended
  }
  if n >= 0x0900 && n <= 0x097F {
    return n != 0x093A && n != 0x093B && !(n >= 0x094D && n <= 0x094F)
  }
  if n >= 0x0E00 && n <= 0x0E7F {
    return true // Thai (approximate: letters only subset)
  }
  if n >= 0x1100 && n <= 0x11FF {
    return true // Hangul Jamo
  }
  if n >= 0x1E00 && n <= 0x1FFF {
    return true // Latin Extended Additional, Greek Extended
  }
  if n >= 0x3040 && n <= 0x30FF {
    return true // Hiragana, Katakana
  }
  if n >= 0x3400 && n <= 0x4DBF {
    return true // CJK Ext A
  }
  if n >= 0x4E00 && n <= 0x9FFF {
    return true // CJK Unified
  }
  if n >= 0xA000 && n <= 0xA48F {
    return true // Yi
  }
  if n >= 0xAC00 && n <= 0xD7AF {
    return true // Hangul syllables
  }
  if n >= 0xF900 && n <= 0xFAFF {
    return true // CJK compat ideographs
  }
  if n >= 0xFB00 && n <= 0xFB4F {
    return true // Latin ligatures, Hebrew presentation
  }
  if n >= 0x20000 && n <= 0x2FFFF {
    return true // CJK ext B/C/D...
  }
  false
}

///|
fn Tokenizer::is_letter(self : Tokenizer, c : Char) -> Bool {
  ignore(self)
  is_unicode_letter(c)
}

///|
fn is_newline(c : Char) -> Bool {
  c == '\n' || c == '\r'
}

///|
fn Tokenizer::is_other(self : Tokenizer, c : Char) -> Bool {
  !(self.is_letter(c) || c.is_numeric() || c.is_whitespace())
}

///|
/// Contraction match length: `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`
/// (case-insensitive). Returns 0 when there is no match at index `i`.
pub fn contraction_len(chars : Array[Char], i : Int32) -> Int32 {
  let n = chars.length()
  if i + 1 >= n || chars[i] != '\'' {
    return 0
  }
  let c1 = chars[i + 1].to_ascii_lowercase()
  if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
    return 2
  }
  if i + 2 < n {
    let c2 = chars[i + 2].to_ascii_lowercase()
    if (c1 == 'r' && c2 == 'e') ||
      (c1 == 'v' && c2 == 'e') ||
      (c1 == 'l' && c2 == 'l') {
      return 3
    }
  }
  0
}

///|
/// Split text into pre-token pieces following the Qwen2 regex.
fn Tokenizer::pretokenize(
  self : Tokenizer,
  chars : Array[Char],
) -> Array[Array[Char]] {
  let pieces : Array[Array[Char]] = []
  let n = chars.length()
  let mut i = 0
  while i < n {
    let c0 = chars[i]
    // 1. contractions
    let clen = contraction_len(chars, i)
    if clen > 0 {
      pieces.push(chars[i:i + clen].to_owned())
      i += clen
      continue
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if self.is_letter(c0) {
      let mut j = i + 1
      while j < n && self.is_letter(chars[j]) {
        j += 1
      }
      pieces.push(chars[i:j].to_owned())
      i = j
      continue
    }
    if i + 1 < n &&
      !is_newline(c0) &&
      !self.is_letter(c0) &&
      !c0.is_numeric() &&
      self.is_letter(chars[i + 1]) {
      let mut j = i + 2
      while j < n && self.is_letter(chars[j]) {
        j += 1
      }
      pieces.push(chars[i:j].to_owned())
      i = j
      continue
    }
    // 3. \p{N} — a single digit
    if c0.is_numeric() {
      pieces.push(chars[i:i + 1].to_owned())
      i += 1
      continue
    }
    // 4. ' ?'[^\s\p{L}\p{N}]+[\r\n]*
    let alt4 = (c0 == ' ' && i + 1 < n && self.is_other(chars[i + 1])) ||
      self.is_other(c0)
    if alt4 {
      let mut j = i
      if chars[j] == ' ' {
        j += 1
      }
      while j < n && self.is_other(chars[j]) {
        j += 1
      }
      while j < n && is_newline(chars[j]) {
        j += 1
      }
      pieces.push(chars[i:j].to_owned())
      i = j
      continue
    }
    // whitespace run
    let mut run_end = i
    while run_end < n && chars[run_end].is_whitespace() {
      run_end += 1
    }
    // 5. \s*[\r\n]+ — whitespace up to the last newline of the run
    let mut last_nl = -1
    let mut k = i
    while k < run_end {
      if is_newline(chars[k]) {
        last_nl = k
      }
      k += 1
    }
    if last_nl >= 0 {
      pieces.push(chars[i:last_nl + 1].to_owned())
      i = last_nl + 1
      continue
    }
    // 6. \s+(?!\S) / 7. \s+
    if run_end > i {
      if run_end == n {
        pieces.push(chars[i:run_end].to_owned())
        i = run_end
      } else if run_end - i >= 2 {
        pieces.push(chars[i:run_end - 1].to_owned())
        i = run_end - 1
      } else {
        pieces.push(chars[i:run_end].to_owned())
        i = run_end
      }
      continue
    }
    // fallback: single char (should not normally happen)
    pieces.push(chars[i:i + 1].to_owned())
    i += 1
  }
  pieces
}

///|
/// GPT-2 bytes_to_unicode: map a byte (0..255) to its mapped code point.
pub fn byte_to_code(b : Int32) -> Int32 {
  if (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255) {
    b
  } else if b <= 32 {
    256 + b
  } else if b >= 127 && b <= 160 {
    162 + b
  } else {
    323 // b == 173
  }
}

///|
/// Inverse of `byte_to_code`: returns the byte for a mapped code point.
pub fn code_to_byte(code : Int32) -> Int32? {
  if (code >= 33 && code <= 126) ||
    (code >= 161 && code <= 172) ||
    (code >= 174 && code <= 255) {
    Some(code)
  } else if code >= 256 && code <= 288 {
    Some(code - 256)
  } else if code >= 289 && code <= 322 {
    Some(code - 162)
  } else if code == 323 {
    Some(173)
  } else {
    None
  }
}

///|
/// Push the UTF-8 bytes of one code point into `out`.
pub fn push_utf8(cp : Int32, out : Array[Byte]) -> Unit {
  if cp < 0x80 {
    out.push(cp.to_byte())
  } else if cp < 0x800 {
    out.push((0xC0 | (cp >> 6)).to_byte())
    out.push((0x80 | (cp & 0x3F)).to_byte())
  } else if cp < 0x10000 {
    out.push((0xE0 | (cp >> 12)).to_byte())
    out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
    out.push((0x80 | (cp & 0x3F)).to_byte())
  } else {
    out.push((0xF0 | (cp >> 18)).to_byte())
    out.push((0x80 | ((cp >> 12) & 0x3F)).to_byte())
    out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
    out.push((0x80 | (cp & 0x3F)).to_byte())
  }
}

///|
/// Map a piece of text (code points) to byte-level BPE symbols (strings of
/// GPT-2 mapped characters).
fn to_byte_level(piece : Array[Char]) -> Array[String] {
  let bytes : Array[Byte] = []
  for c in piece {
    push_utf8(c.to_int(), bytes)
  }
  let syms : Array[String] = []
  for b in bytes {
    syms.push(byte_to_code(b.to_int()).unsafe_to_char().to_string())
  }
  syms
}

///|
/// BPE-merge a piece of byte-level symbols into final symbols.
fn Tokenizer::bpe(self : Tokenizer, syms : Array[String]) -> Array[String] {
  let mut cur = syms
  while cur.length() > 1 {
    let mut best_rank = -1
    let mut best_pair = ""
    let mut best_i = -1
    let len = cur.length()
    for i in 0..<(len - 1) {
      let key = cur[i] + " " + cur[i + 1]
      match self.merges.get(key) {
        Some(rank) =>
          if best_rank < 0 || rank < best_rank {
            best_rank = rank
            best_pair = key
            best_i = i
          }
        None => ()
      }
    }
    if best_i < 0 {
      break
    }
    let _ = best_pair
    let a = cur[best_i]
    let b = cur[best_i + 1]
    let next : Array[String] = []
    let mut i = 0
    let m = cur.length()
    while i < m {
      if i + 1 < m && cur[i] == a && cur[i + 1] == b {
        next.push(cur[i] + cur[i + 1])
        i += 2
      } else {
        next.push(cur[i])
        i += 1
      }
    }
    cur = next
  }
  cur
}

///|
fn Tokenizer::encode_piece(
  self : Tokenizer,
  piece : Array[Char],
) -> Array[Int32] {
  let syms = to_byte_level(piece)
  let merged = self.bpe(syms)
  let ids : Array[Int32] = []
  for s in merged {
    match self.vocab.get(s) {
      Some(id) => ids.push(id)
      None =>
        // Fall back to encoding the symbol character by character, then
        // byte tokens if even that fails. This keeps unknown pieces from
        // silently producing wrong upstream text.
        for c in s {
          match self.vocab.get(c.to_string()) {
            Some(id) => ids.push(id)
            None =>
              match self.vocab.get("\u{FFFD}") {
                Some(id) => ids.push(id)
                None => ()
              }
          }
        }
    }
  }
  ids
}

///|
/// Encode a plain-text segment (no special tokens) into token ids.
fn Tokenizer::encode_normal(self : Tokenizer, text : String) -> Array[Int32] {
  let chars : Array[Char] = []
  for c in text {
    chars.push(c)
  }
  let pieces = self.pretokenize(chars)
  let ids : Array[Int32] = []
  for p in pieces {
    for id in self.encode_piece(p) {
      ids.push(id)
    }
  }
  ids
}

///|
/// Does `text` have `special` starting at code unit index `at`?
fn match_at(text : String, at : Int32, special : String) -> Bool {
  if at + special.length() > text.length() {
    return false
  }
  let a = text.code_units()
  let b = special.code_units()
  for j in 0..<b.length() {
    if a[at + j] != b[j] {
      return false
    }
  }
  true
}

///|
/// Encode text, splitting out control tokens such as `<|im_start|>`.
pub fn Tokenizer::encode(self : Tokenizer, text : String) -> Array[Int32] {
  let ids : Array[Int32] = []
  let n = text.length()
  let mut seg_start = 0
  let mut pos = 0
  while pos < n {
    let mut found = false
    for pair in self.specials {
      let (tok, id) = pair
      if match_at(text, pos, tok) {
        if pos > seg_start {
          for x in self.encode_normal(text[seg_start:pos].to_string()) {
            ids.push(x)
          }
        }
        ids.push(id)
        pos += tok.length()
        seg_start = pos
        found = true
        break
      }
    }
    if !found {
      pos += 1
    }
  }
  if seg_start < n {
    for x in self.encode_normal(text[seg_start:n].to_string()) {
      ids.push(x)
    }
  }
  ids
}

///|
/// Bytes of a token's byte-level representation. Control tokens yield empty.
pub fn Tokenizer::token_bytes(self : Tokenizer, id : Int32) -> Array[Byte] {
  let out : Array[Byte] = []
  if id < 0 || id >= self.tokens.length() {
    return out
  }
  if self.token_type(id) == 3 {
    return out
  }
  let tok = self.tokens[id]
  for c in tok {
    match code_to_byte(c.to_int()) {
      Some(b) => out.push(b.to_byte())
      None =>
        // Non byte-level character (should not appear in GPT-2 vocab);
        // encode its UTF-8 directly.
        push_utf8(c.to_int(), out)
    }
  }
  out
}

///|
pub fn Tokenizer::token_string(self : Tokenizer, id : Int32) -> String {
  if id >= 0 && id < self.tokens.length() {
    self.tokens[id]
  } else {
    "<invalid>"
  }
}

///|
/// Decode a token id sequence to a string (control tokens are skipped).
pub fn Tokenizer::decode(self : Tokenizer, ids : Array[Int32]) -> String {
  let bytes : Array[Byte] = []
  for id in ids {
    for b in self.token_bytes(id) {
      bytes.push(b)
    }
  }
  decode_utf8_lossy(bytes)
}

///|
/// Decode UTF-8 bytes, replacing malformed sequences with U+FFFD.
pub fn decode_utf8_lossy(bytes : Array[Byte]) -> String {
  let out : Array[Char] = []
  let n = bytes.length()
  let mut i = 0
  while i < n {
    let b0 = bytes[i].to_int()
    if b0 < 0x80 {
      out.push(b0.unsafe_to_char())
      i += 1
    } else if b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n {
      let b1 = bytes[i + 1].to_int()
      if (b1 & 0xC0) == 0x80 {
        out.push((((b0 & 0x1F) << 6) | (b1 & 0x3F)).unsafe_to_char())
        i += 2
      } else {
        out.push((0xFFFD).unsafe_to_char())
        i += 1
      }
    } else if b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n {
      let b1 = bytes[i + 1].to_int()
      let b2 = bytes[i + 2].to_int()
      if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
        let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
        if cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF) {
          out.push(cp.unsafe_to_char())
          i += 3
        } else {
          out.push((0xFFFD).unsafe_to_char())
          i += 1
        }
      } else {
        out.push((0xFFFD).unsafe_to_char())
        i += 1
      }
    } else if b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n {
      let b1 = bytes[i + 1].to_int()
      let b2 = bytes[i + 2].to_int()
      let b3 = bytes[i + 3].to_int()
      if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
        let cp = ((b0 & 0x07) << 18) |
          ((b1 & 0x3F) << 12) |
          ((b2 & 0x3F) << 6) |
          (b3 & 0x3F)
        if cp >= 0x10000 && cp <= 0x10FFFF {
          out.push(cp.unsafe_to_char())
          i += 4
        } else {
          out.push((0xFFFD).unsafe_to_char())
          i += 1
        }
      } else {
        out.push((0xFFFD).unsafe_to_char())
        i += 1
      }
    } else {
      // incomplete or invalid leading byte: if it's an incomplete sequence
      // at the end, emit replacement for each byte (caller may buffer).
      out.push((0xFFFD).unsafe_to_char())
      i += 1
    }
  }
  String::from_array(out)
}

///|
/// Incremental UTF-8 decoder for streaming output. Feeds bytes in and
/// returns the longest valid complete prefix, keeping any trailing partial
/// sequence buffered for the next call.
pub struct StreamDecoder {
  mut pending : Array[Byte]
}

///|
pub fn StreamDecoder::new() -> StreamDecoder {
  { pending: [], }
}

///|
pub fn StreamDecoder::feed(self : StreamDecoder, bytes : Array[Byte]) -> String {
  for b in bytes {
    self.pending.push(b)
  }
  // Find the length of the complete prefix.
  let n = self.pending.length()
  let mut i = 0
  let mut cut = 0
  while i < n {
    let b0 = self.pending[i].to_int()
    let need = if b0 < 0x80 {
      1
    } else if b0 >= 0xC2 && b0 <= 0xDF {
      2
    } else if b0 >= 0xE0 && b0 <= 0xEF {
      3
    } else if b0 >= 0xF0 && b0 <= 0xF4 {
      4
    } else {
      1 // invalid byte: consume it as replacement
    }
    if i + need > n {
      // incomplete trailing sequence: keep it for next time
      break
    }
    i += need
    cut = i
  }
  let complete : Array[Byte] = []
  let rest : Array[Byte] = []
  for j in 0..<cut {
    complete.push(self.pending[j])
  }
  for j in cut..<n {
    rest.push(self.pending[j])
  }
  self.pending = rest
  decode_utf8_lossy(complete)
}
