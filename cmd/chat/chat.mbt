///|
/// eclipse-chat: load a GGUF model and chat with it, fully on the local CPU.
async fn main {
  let argv = @env.args()
  match parse_model_path(argv) {
    None =>
      eprintln(
        "usage: eclipse-chat --model <path-to-gguf> [options]\n  --tok-test       verify tokenizer against reference ids\n  --gen-test       short greedy generation smoke test\n  --max-tokens N   generation cap per turn (default 512)\n  --temperature F  sampling temperature (default 0, greedy)\n  --n-ctx N        context window for the KV cache (default 1024)\n  --cache          keep the KV cache across turns (prefix reuse; server mode)\n  --quiet          skip the model summary",
      )
    Some(path) => {
      let f = @gguf.load(path)
      if not(has_flag(argv, "--quiet")) {
        print_summary(path, f)
      }
      if has_flag(argv, "--tok-test") {
        let tok = @tok.Tokenizer::from_gguf(f)
        tok_self_check(tok)
      } else if has_flag(argv, "--gen-test") {
        let tok = @tok.Tokenizer::from_gguf(f)
        let model = @engine.Qwen2Model::new(f, 256)
        gen_test(model, tok)
      } else {
        let tok = @tok.Tokenizer::from_gguf(f)
        let model = @engine.Qwen2Model::new(f, arg_int(argv, "--n-ctx", 1024))
        run_repl(
          model,
          tok,
          arg_int(argv, "--max-tokens", 512),
          arg_float(argv, "--temperature", 0.0),
          arg_str(argv, "--archive-dir", "archive"),
        )
      }
    }
  }
}

///|
fn has_flag(argv : Array[String], flag : String) -> Bool {
  for a in argv {
    if a == flag {
      return true
    }
  }
  false
}

///|
/// Read the integer value following `flag` in argv, or `default_`.
fn arg_int(argv : Array[String], flag : String, default_ : Int32) -> Int32 {
  let n = argv.length()
  for i in 0..<n {
    if argv[i] == flag && i + 1 < n {
      let v = @string.parse_int(argv[i + 1]) catch { _ => return default_ }
      return v
    }
  }
  default_
}

///|
/// Read the float value following `flag` in argv, or `default_`.
fn arg_float(argv : Array[String], flag : String, default_ : Float) -> Float {
  let n = argv.length()
  for i in 0..<n {
    if argv[i] == flag && i + 1 < n {
      let v = @string.parse_double(argv[i + 1]) catch { _ => return default_ }
      return Float::from_double(v)
    }
  }
  default_
}

///|
/// Find `--model <path>` or `-m <path>` in argv.
fn parse_model_path(argv : Array[String]) -> String? {
  let mut i = 1
  let mut path : String? = None
  let n = argv.length()
  while i < n {
    if (argv[i] == "--model" || argv[i] == "-m") && i + 1 < n {
      path = Some(argv[i + 1])
      i += 2
    } else {
      i += 1
    }
  }
  path
}

///|
/// Right-align a label in a fixed-width column.
fn pad(s : String, width : Int32) -> String {
  let mut out = s
  while out.length() < width {
    out = " " + out
  }
  out
}

///|
/// Format a parameter count with a K/M/B suffix, one decimal where useful.
fn format_count(n : UInt64) -> String {
  if n >= 10_000_000_000 {
    (n / 1_000_000_000).to_string() + "B"
  } else if n >= 10_000_000 {
    let m = n / 100_000 // millions * 10
    (m / 10).to_string() + "." + (m % 10).to_string() + "M"
  } else if n >= 10_000 {
    let k = n / 100 // thousands * 10
    (k / 10).to_string() + "." + (k % 10).to_string() + "K"
  } else {
    n.to_string()
  }
}

///|
/// Format a byte count in MB with one decimal.
fn format_bytes(n : Int64) -> String {
  let tenths = (n * 10 + 524288) / 1048576 // round to 0.1 MB
  (tenths / 10).to_string() + "." + (tenths % 10).to_string() + " MB"
}

///|
fn meta_s(f : @gguf.GgufFile, key : String) -> String {
  match f.meta_string(key) {
    Some(v) => v
    None => "-"
  }
}

///|
fn meta_i(f : @gguf.GgufFile, key : String) -> String {
  match f.meta_int(key) {
    Some(v) => v.to_string()
    None => "-"
  }
}

///|
/// Map a llama.cpp `general.file_type` tag to its name.
fn ftype_name(tag : Int64) -> String {
  match tag {
    0 => "F32"
    1 => "F16"
    2 => "Q4_0"
    3 => "Q4_1"
    7 => "Q8_0"
    8 => "Q5_0"
    9 => "Q5_1"
    10 => "Q2_K"
    11 => "Q3_K_S"
    12 => "Q3_K_M"
    13 => "Q3_K_L"
    14 => "Q4_K_S"
    15 => "Q4_K_M"
    16 => "Q5_K_S"
    17 => "Q5_K_M"
    18 => "Q6_K"
    _ => "file_type(\{tag})"
  }
}

///|
fn meta_arch_i(f : @gguf.GgufFile, arch : String, name : String) -> String {
  meta_i(f, arch + "." + name)
}

///|
fn print_summary(path : String, f : @gguf.GgufFile) -> Unit {
  let arch = meta_s(f, "general.architecture")
  let ftype = match f.meta_int("general.file_type") {
    Some(v) => ftype_name(v)
    None => "-"
  }
  let vocab = match f.meta_array_len("tokenizer.ggml.tokens") {
    Some(n) => n.to_string()
    None => "-"
  }
  println("== eclipse-chat ==")
  println("\{pad("file", 18)} \{path} (\{format_bytes(f.file_size)})")
  println("\{pad("gguf version", 18)} \{f.version}")
  println("\{pad("name", 18)} \{meta_s(f, "general.name")}")
  println("\{pad("architecture", 18)} \{arch}")
  println("\{pad("file_type", 18)} \{ftype}")
  println("\{pad("params", 18)} \{format_count(f.param_count())}")
  println("\{pad("tensors", 18)} \{f.tensors.length()}")
  println("== model ==")
  println("\{pad("block_count", 18)} \{meta_arch_i(f, arch, "block_count")}")
  println(
    "\{pad("context_length", 18)} \{meta_arch_i(f, arch, "context_length")}",
  )
  println(
    "\{pad("embedding_length", 18)} \{meta_arch_i(f, arch, "embedding_length")}",
  )
  println(
    "\{pad("ff_length", 18)} \{meta_arch_i(f, arch, "feed_forward_length")}",
  )
  println(
    "\{pad("attention.heads", 18)} \{meta_arch_i(f, arch, "attention.head_count")}",
  )
  println(
    "\{pad("attention.kv_heads", 18)} \{meta_arch_i(f, arch, "attention.head_count_kv")}",
  )
  println("== tokenizer ==")
  println("\{pad("ggml model", 18)} \{meta_s(f, "tokenizer.ggml.model")}")
  println("\{pad("vocab size", 18)} \{vocab}")
  println("== quantization mix ==")
  let stats = f.quant_stats()
  stats.each(fn(name, pair) {
    let (cnt, elems) = pair
    println(
      "\{pad(name, 18)} \{pad(cnt.to_string(), 10)} tensors   \{format_count(elems)} params",
    )
  })
}

///|
/// Expected ids from the reference Qwen2 tokenizer (transformers/tokenizers).
/// Third element is the expected decode output; `None` means the text
/// contains control tokens that decode() intentionally drops.
let tok_cases : Array[(String, Array[Int32], String?)] = [
  ("Hello, world!", [9707, 11, 1879, 0], Some("Hello, world!")),
  (
    "\u{4F60}\u{597D}\u{FF0C}\u{4E16}\u{754C}\u{FF01}",
    [108386, 3837, 99489, 6313],
    Some("\u{4F60}\u{597D}\u{FF0C}\u{4E16}\u{754C}\u{FF01}"),
  ),
  (
    "I'll don't we'VE I'M",
    [40, 3278, 1513, 944, 582, 6, 4491, 358, 27603],
    Some("I'll don't we'VE I'M"),
  ),
  (
    "  leading and  double  spaces\ttab\nnewline\n\n",
    [220, 6388, 323, 220, 1990, 220, 12621, 58149, 198, 89202, 271],
    Some("  leading and  double  spaces\ttab\nnewline\n\n"),
  ),
  (
    "The quick brown fox jumps over the lazy dog 1234567890",
    [
      785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 220, 16, 17, 18, 19,
      20, 21, 22, 23, 24, 15,
    ],
    Some("The quick brown fox jumps over the lazy dog 1234567890"),
  ),
  (
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
    [151644, 872, 198, 14990, 151645, 198, 151644, 77091, 198],
    Some("user\nhello\nassistant\n"),
  ),
  (
    "def foo(x): return x + 1  # comment",
    [750, 15229, 2075, 1648, 470, 856, 488, 220, 16, 220, 671, 3980],
    Some("def foo(x): return x + 1  # comment"),
  ),
  (
    "Mixed\u{4E2D}\u{6587}English\u{6570}\u{5B57}123 and\u{FF01}symbols",
    [86433, 104811, 22574, 82587, 16, 17, 18, 323, 6313, 67426],
    Some("Mixed\u{4E2D}\u{6587}English\u{6570}\u{5B57}123 and\u{FF01}symbols"),
  ),
]

///|
/// Encode/decode self-check against the reference tokenizer.
fn tok_self_check(tok : @tok.Tokenizer) -> Unit {
  println("== tokenizer self-check (vs reference Qwen2 tokenizer) ==")
  let mut pass = 0
  let mut fail = 0
  for case in tok_cases {
    let (text, expected, want_back) = case
    let got = tok.encode(text)
    let ok = ids_equal(got, expected)
    let round = match want_back {
      Some(want) => tok.decode(got) == want
      None => true
    }
    if ok && round {
      pass += 1
    } else {
      fail += 1
      println("FAIL \{text}")
      if !ok {
        println("  expected: \{show_ids(expected)}")
        println("  got     : \{show_ids(got)}")
      }
      if !round {
        println("  decode mismatch: \{tok.decode(got)}")
      }
    }
  }
  println("encode/decode: \{pass} passed, \{fail} failed")
  segmented_check(tok)
}

///|
/// Incremental chatting feeds the model `encode(history) + encode(new
/// fragment)` instead of re-encoding the whole text. With byte-level BPE,
/// pre-tokenization splits at control tokens, so the two must agree when
/// every segment boundary is a control token (as in the Qwen template).
fn segmented_check(tok : @tok.Tokenizer) -> Unit {
  println("== segmented encode check ==")
  let cases : Array[(String, String)] = [
    (
      "<|im_start|>system\nsys<|im_end|>\n", "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
    ),
    (
      "<|im_start|>user\n第一轮<|im_end|>\n<|im_start|>assistant\n回复<|im_end|>\n",
      "<|im_start|>user\n第二轮 abc 123<|im_end|>\n",
    ),
  ]
  let mut pass = 0
  let mut fail = 0
  for case in cases {
    let (a, b) = case
    let whole = tok.encode(a + b)
    let seg = tok.encode(a)
    let seg_b = tok.encode(b)
    let ok = whole.length() == seg.length() + seg_b.length()
    if ok {
      let mut i = 0
      let mut same = true
      while i < seg.length() {
        if whole[i] != seg[i] {
          same = false
          break
        }
        i += 1
      }
      if same {
        let mut j = 0
        while j < seg_b.length() {
          if whole[seg.length() + j] != seg_b[j] {
            same = false
            break
          }
          j += 1
        }
      }
      if same {
        pass += 1
      } else {
        fail += 1
        println("FAIL boundary: \{a[-20:]} | \{b[:20]}")
      }
    } else {
      fail += 1
      println(
        "FAIL lengths: whole=\{whole.length()} seg=\{seg.length()}+\{seg_b.length()}",
      )
    }
  }
  println("segmented encode: \{pass} passed, \{fail} failed")
}

///|
fn ids_equal(a : Array[Int32], b : Array[Int32]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///|
fn show_ids(ids : Array[Int32]) -> String {
  let out = StringBuilder()
  for i, id in ids {
    if i > 0 {
      out.write_string(", ")
    }
    out.write_string(id.to_string())
  }
  out.to_string()
}

///|
/// Smoke test: feed a short prompt and generate a few tokens with greedy
/// decoding, printing each token as it is produced.
fn gen_test(model : @engine.Qwen2Model, tok : @tok.Tokenizer) -> Unit raise {
  let prompt = "<|im_start|>assistant\n你好"
  let ids = tok.encode(prompt)
  let mut pos = 0
  let last_idx = ids.length() - 1
  for i, id in ids {
    model.forward(id, pos, i == last_idx)
    pos += 1
  }
  println("== generation smoke test (greedy, 12 tokens) ==")
  let dec = @tok.StreamDecoder::new()
  for _ in 0..<12 {
    let next = model.sample_argmax()
    let bytes = tok.token_bytes(next)
    let text = dec.feed(bytes)
    println("pos=\{pos} token=\{next} : \{text}")
    if next == tok.eos_id() {
      println("<eos>")
      break
    }
    model.forward(next, pos, true)
    pos += 1
  }
  println("flush: \{dec.feed([])}")
}

///|
/// Read the string value following `flag` in argv, or `default_`.
fn arg_str(argv : Array[String], flag : String, default_ : String) -> String {
  let n = argv.length()
  for i in 0..<n {
    if argv[i] == flag && i + 1 < n {
      return argv[i + 1]
    }
  }
  default_
}
