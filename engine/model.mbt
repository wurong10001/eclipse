// Qwen2 model structure and configuration, driven by GGUF metadata.

///|
pub struct Qwen2Config {
  n_blocks : Int32
  hidden : Int32
  ffn : Int32
  n_heads : Int32
  n_kv_heads : Int32
  head_dim : Int32
  rope_base : Float
  rms_eps : Float
  vocab : Int32
  n_ctx : Int32
}

///|
fn req_i(f : @gguf.GgufFile, key : String) -> Int32 raise {
  match f.meta_int(key) {
    Some(v) => v.to_int()
    None => fail("engine: required metadata missing: \{key}")
  }
}

///|
fn req_f(f : @gguf.GgufFile, key : String, default_ : Float) -> Float raise {
  match f.meta(key) {
    Some(F32(v)) | Some(F64(v)) => Float::from_double(v)
    _ => default_
  }
}

///|
/// Read the model hyper-parameters from GGUF metadata.
pub fn Qwen2Config::from_gguf(
  f : @gguf.GgufFile,
  n_ctx : Int32,
) -> Qwen2Config raise {
  let arch = match f.meta_string("general.architecture") {
    Some(a) => a
    None => fail("engine: missing general.architecture metadata")
  }
  if arch != "qwen2" {
    fail("engine: architecture '\{arch}' is not supported yet (want qwen2)")
  }
  let p = "qwen2."
  let hidden = req_i(f, p + "embedding_length")
  let n_heads = req_i(f, p + "attention.head_count")
  let n_kv_heads = req_i(f, p + "attention.head_count_kv")
  let head_dim = hidden / n_heads
  let vocab = match f.tensor("token_embd.weight") {
    Some(t) => t.dims[1].to_int()
    None => req_i(f, p + "vocab_size")
  }
  let cfg : Qwen2Config = {
    n_blocks: req_i(f, p + "block_count"),
    hidden,
    ffn: req_i(f, p + "feed_forward_length"),
    n_heads,
    n_kv_heads,
    head_dim,
    rope_base: req_f(f, p + "rope.freq_base", 10000.0),
    rms_eps: req_f(f, p + "attention.layer_norm_rms_epsilon", 0.000001),
    vocab,
    n_ctx,
  }
  if cfg.n_kv_heads > cfg.n_heads || cfg.n_heads % cfg.n_kv_heads != 0 {
    fail("engine: bad head counts: \{n_heads} q heads, \{n_kv_heads} kv heads")
  }
  if cfg.hidden != cfg.n_heads * cfg.head_dim {
    fail("engine: hidden \{hidden} != heads*head_dim")
  }
  cfg
}

///|
struct Layer {
  attn_norm : Tensor
  q_w : Tensor
  q_b : Tensor
  k_w : Tensor
  k_b : Tensor
  v_w : Tensor
  v_b : Tensor
  o_w : Tensor
  ffn_norm : Tensor
  gate_w : Tensor
  up_w : Tensor
  down_w : Tensor
}

///|
fn load_layer(f : @gguf.GgufFile, i : Int32) -> Layer raise {
  let blk = "blk.\{i}."
  {
    attn_norm: require_tensor(f, blk + "attn_norm.weight"),
    q_w: require_tensor(f, blk + "attn_q.weight"),
    q_b: require_tensor(f, blk + "attn_q.bias"),
    k_w: require_tensor(f, blk + "attn_k.weight"),
    k_b: require_tensor(f, blk + "attn_k.bias"),
    v_w: require_tensor(f, blk + "attn_v.weight"),
    v_b: require_tensor(f, blk + "attn_v.bias"),
    o_w: require_tensor(f, blk + "attn_output.weight"),
    ffn_norm: require_tensor(f, blk + "ffn_norm.weight"),
    gate_w: require_tensor(f, blk + "ffn_gate.weight"),
    up_w: require_tensor(f, blk + "ffn_up.weight"),
    down_w: require_tensor(f, blk + "ffn_down.weight"),
  }
}

///|
/// A loaded Qwen2 model with KV cache and reusable work buffers.
pub struct Qwen2Model {
  cfg : Qwen2Config
  tok_embd : Tensor
  output_w : Tensor
  output_norm : Tensor
  output_f32 : Array[Float] // dequantized output.weight, [vocab, hidden]
  layers : Array[Layer]
  // KV caches: one entry per layer, layout [n_ctx, kv_dim].
  k_cache : Array[Array[Float]]
  v_cache : Array[Array[Float]]
  // work buffers
  scratch : Array[Float] // dequantized row (>= max row length)
  x : Array[Float] // hidden state of the current token
  xnorm : Array[Float]
  q : Array[Float]
  k : Array[Float]
  v : Array[Float]
  att_out : Array[Float]
  tmp : Array[Float]
  ffn_buf : Array[Float]
  scores : Array[Float]
  logits : Array[Float]
  cos : Array[Float]
  sin : Array[Float]
  mut n_pos : Int32 // number of processed positions
}

///|
/// Load a Qwen2 model from a parsed GGUF file with a KV cache of `n_ctx`.
pub fn Qwen2Model::new(f : @gguf.GgufFile, n_ctx : Int32) -> Qwen2Model raise {
  let cfg = Qwen2Config::from_gguf(f, n_ctx)
  let kv_dim = cfg.n_kv_heads * cfg.head_dim
  let layers : Array[Layer] = []
  for i in 0..<cfg.n_blocks {
    layers.push(load_layer(f, i))
  }
  let k_cache : Array[Array[Float]] = []
  let v_cache : Array[Array[Float]] = []
  for _ in 0..<cfg.n_blocks {
    k_cache.push(Array::make(n_ctx * kv_dim, 0.0))
    v_cache.push(Array::make(n_ctx * kv_dim, 0.0))
  }
  let scratch_len = if cfg.ffn > cfg.hidden { cfg.ffn } else { cfg.hidden }
  let output_w_t = require_tensor(f, "output.weight")
  // dequantize the classifier once so per-token logits are plain dot products
  let output_f32 : Array[Float] = Array::make(cfg.vocab * cfg.hidden, 0.0)
  for v in 0..<cfg.vocab {
    output_w_t.dequant_row(v, output_f32, v * cfg.hidden)
  }
  {
    cfg,
    tok_embd: require_tensor(f, "token_embd.weight"),
    output_w: output_w_t,
    output_norm: require_tensor(f, "output_norm.weight"),
    output_f32,
    layers,
    k_cache,
    v_cache,
    scratch: Array::make(scratch_len, 0.0),
    x: Array::make(cfg.hidden, 0.0),
    xnorm: Array::make(cfg.hidden, 0.0),
    q: Array::make(cfg.hidden, 0.0),
    k: Array::make(kv_dim, 0.0),
    v: Array::make(kv_dim, 0.0),
    att_out: Array::make(cfg.hidden, 0.0),
    tmp: Array::make(cfg.hidden, 0.0),
    ffn_buf: Array::make(cfg.ffn, 0.0),
    scores: Array::make(n_ctx, 0.0),
    logits: Array::make(cfg.vocab, 0.0),
    cos: Array::make(cfg.head_dim / 2, 0.0),
    sin: Array::make(cfg.head_dim / 2, 0.0),
    n_pos: 0,
  }
}

///|
pub fn Qwen2Model::config(self : Qwen2Model) -> Qwen2Config {
  self.cfg
}

///|
pub fn Qwen2Model::logits(self : Qwen2Model) -> Array[Float] {
  self.logits
}

///|
/// Root mean square norm: y = x / sqrt(mean(x^2) + eps) * w.
fn rmsnorm(
  x : Array[Float],
  w : Tensor,
  out : Array[Float],
  eps : Float,
) -> Unit raise {
  let n = x.length()
  let mut ss : Float = 0.0
  for i in 0..<n {
    ss += x[i] * x[i]
  }
  let scale = (ss / Float::from_int(n) + eps).sqrt()
  let one_inv : Float = 1.0
  let inv = one_inv / scale
  for i in 0..<n {
    out[i] = x[i] * inv * w.get_f32(i)
  }
}

///|
/// Fill `cos`/`sin` tables for RoPE at position `pos`.
fn rope_tables(
  pos : Int32,
  base : Float,
  head_dim : Int32,
  cos : Array[Float],
  sin : Array[Float],
) -> Unit {
  let half = head_dim / 2
  let base_d = base.to_double()
  let dim_d = head_dim.to_double()
  for i in 0..<half {
    let theta = pos.to_double() *
      @math.pow(base_d, -2.0 * i.to_double() / dim_d)
    cos[i] = Float::from_double(@math.cos(theta))
    sin[i] = Float::from_double(@math.sin(theta))
  }
}

///|
/// Apply RoPE in-place to `buf`, interpreted as `n_heads` rows of `head_dim`.
fn rope_apply(
  buf : Array[Float],
  n_heads : Int32,
  head_dim : Int32,
  cos : Array[Float],
  sin : Array[Float],
) -> Unit {
  let half = head_dim / 2
  for _h in 0..<n_heads {
    let off = _h * head_dim
    for i in 0..<half {
      let c = cos[i]
      let s = sin[i]
      let x0 = buf[off + i]
      let x1 = buf[off + half + i]
      buf[off + i] = x0 * c - x1 * s
      buf[off + half + i] = x0 * s + x1 * c
    }
  }
}

///|
/// SiLU activation: x / (1 + exp(-x)).
fn silu(x : Float) -> Float {
  x / (1.0 + Float::from_double(@math.exp((-x).to_double())))
}

///|
/// Softmax over `buf[0..<n]` in place.
fn softmax(buf : Array[Float], n : Int32) -> Unit {
  let mut max_v : Float = buf[0]
  for i in 1..<n {
    if buf[i] > max_v {
      max_v = buf[i]
    }
  }
  let zero_f : Float = 0.0
  let mut sum : Float = zero_f
  for i in 0..<n {
    let e = Float::from_double(@math.exp((buf[i] - max_v).to_double()))
    buf[i] = e
    sum += e
  }
  let one_f2 : Float = 1.0
  let inv = one_f2 / sum
  for i in 0..<n {
    buf[i] = buf[i] * inv
  }
}

///|
/// Run one forward step: feed `token` at position `pos`, update the KV
/// cache and compute `self.logits`.
pub fn Qwen2Model::forward(
  self : Qwen2Model,
  token : Int32,
  pos : Int32,
  compute_logits : Bool,
) -> Unit raise {
  let cfg = self.cfg
  let hidden = cfg.hidden
  let kv_dim = cfg.n_kv_heads * cfg.head_dim
  let head_dim = cfg.head_dim
  let n_heads = cfg.n_heads
  let group = n_heads / cfg.n_kv_heads
  let one_f : Float = 1.0
  let scale = (one_f / Float::from_int(head_dim)).sqrt()

  // token embedding lookup (row `token` of token_embd)
  self.tok_embd.dequant_row(token, self.x, 0)

  rope_tables(pos, cfg.rope_base, head_dim, self.cos, self.sin)

  for li in 0..<cfg.n_blocks {
    let layer = self.layers[li]

    // ---- attention block ----
    rmsnorm(self.x, layer.attn_norm, self.xnorm, cfg.rms_eps)
    for i in 0..<hidden {
      self.q[i] = layer.q_w.row_dot(i, self.xnorm, 0, self.scratch) +
        layer.q_b.get_f32(i)
    }
    for i in 0..<kv_dim {
      self.k[i] = layer.k_w.row_dot(i, self.xnorm, 0, self.scratch) +
        layer.k_b.get_f32(i)
      self.v[i] = layer.v_w.row_dot(i, self.xnorm, 0, self.scratch) +
        layer.v_b.get_f32(i)
    }
    rope_apply(self.q, n_heads, head_dim, self.cos, self.sin)
    rope_apply(self.k, cfg.n_kv_heads, head_dim, self.cos, self.sin)

    // store KV
    let kc = self.k_cache[li]
    let vc = self.v_cache[li]
    let cache_off = pos * kv_dim
    for i in 0..<kv_dim {
      kc[cache_off + i] = self.k[i]
      vc[cache_off + i] = self.v[i]
    }

    // attention per head (grouped-query: q head h uses kv head h/group)
    let n_tail = pos + 1
    for hq in 0..<n_heads {
      let kvh = hq / group
      let qoff = hq * head_dim
      let koff = kvh * head_dim
      for t in 0..<n_tail {
        let kt = t * kv_dim + koff
        let mut s : Float = 0.0
        for d in 0..<head_dim {
          s += self.q[qoff + d] * kc[kt + d]
        }
        self.scores[t] = s * scale
      }
      softmax(self.scores, n_tail)
      let aoff = hq * head_dim
      for d in 0..<head_dim {
        self.att_out[aoff + d] = 0.0
      }
      for t in 0..<n_tail {
        let p = self.scores[t]
        let vt = t * kv_dim + koff
        for d in 0..<head_dim {
          self.att_out[aoff + d] += p * vc[vt + d]
        }
      }
    }

    // output projection + residual
    for i in 0..<hidden {
      self.tmp[i] = layer.o_w.row_dot(i, self.att_out, 0, self.scratch)
    }
    for i in 0..<hidden {
      self.x[i] += self.tmp[i]
    }

    // ---- feed-forward block ----
    rmsnorm(self.x, layer.ffn_norm, self.xnorm, cfg.rms_eps)
    for i in 0..<cfg.ffn {
      let g = layer.gate_w.row_dot(i, self.xnorm, 0, self.scratch)
      let u = layer.up_w.row_dot(i, self.xnorm, 0, self.scratch)
      self.ffn_buf[i] = silu(g) * u
    }
    for i in 0..<hidden {
      self.tmp[i] = layer.down_w.row_dot(i, self.ffn_buf, 0, self.scratch)
    }
    for i in 0..<hidden {
      self.x[i] += self.tmp[i]
    }
  }

  // final norm + classifier
  rmsnorm(self.x, self.output_norm, self.xnorm, cfg.rms_eps)
  if compute_logits {
    let out = self.output_f32
    let xn = self.xnorm
    let mut v = 0
    while v < cfg.vocab {
      let off = v * cfg.hidden
      let zero : Float = 0.0
      let mut s : Float = zero
      for i in 0..<hidden {
        s += out[off + i] * xn[i]
      }
      self.logits[v] = s
      v += 1
    }
  }
  self.n_pos = pos + 1
}

///|
/// Greedy sampling: return the argmax token id from the last forward.
pub fn Qwen2Model::sample_argmax(self : Qwen2Model) -> Int32 {
  let n = self.logits.length()
  let mut best : Int32 = 0
  let mut best_v : Float = self.logits[0]
  for i in 1..<n {
    if self.logits[i] > best_v {
      best_v = self.logits[i]
      best = i
    }
  }
  best
}

///|
/// Number of token positions currently held in the KV cache.
pub fn Qwen2Model::n_pos(self : Qwen2Model) -> Int32 {
  self.n_pos
}

///|
/// Drop the whole conversation: subsequent forwards restart at position 0.
/// Cached values do not need to be cleared, they are overwritten as the
/// new conversation streams in.
pub fn Qwen2Model::reset(self : Qwen2Model) -> Unit {
  self.n_pos = 0
}
