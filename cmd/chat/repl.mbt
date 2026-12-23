///|
/// Interactive chat loop driven by the Qwen chat template.
///
/// The cache strategy is pluggable: `--cache` keeps the KV cache across
/// turns (prefix reuse), the default recomputes the dialogue each turn.
priv struct Chat {
  model : @engine.Qwen2Model
  tok : @tok.Tokenizer
  history : Array[Int32] // all tokens of the dialogue so far
  max_tokens : Int32
  temp : Float
  rng : @random.Rand
  im_end : Int32
  cache : SessionCache
}

///|
let sys_prompt : String = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"

///|
async fn Chat::new(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
  use_cache : Bool,
) -> Chat {
  let im_end = match tok.token_id("<|im_end|>") {
    Some(id) => id
    None => -1
  }
  let n_ctx = model.config().n_ctx
  let cache : SessionCache = if use_cache {
    Persistent(n_ctx, max_tokens)
  } else {
    Fresh(n_ctx)
  }
  let chat : Chat = {
    model,
    tok,
    history: [],
    max_tokens,
    temp,
    rng: @random.Rand::chacha8(),
    im_end,
    cache,
  }
  chat.reset()
  chat
}

///|
/// Start a fresh conversation: clear the history and re-feed the system prompt.
fn Chat::reset(self : Chat) -> Unit raise {
  self.model.reset()
  self.history.clear()
  let sys_ids = self.tok.encode(sys_prompt)
  let last = sys_ids.length() - 1
  for i, id in sys_ids {
    self.model.forward(id, i, i == last)
  }
  for id in sys_ids {
    self.history.push(id)
  }
}

///|
/// One user turn: append the user fragment, generate the reply.
async fn Chat::turn(self : Chat, text : String) -> Unit {
  let frag = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
  let frag_ids = self.tok.encode(frag)
  for id in frag_ids {
    self.history.push(id)
  }

  self.cache.prepare(self.model, self.history, frag_ids)

  @stdio.stdout.text.write_string(
    "ai> [\{self.cache.status(self.model, frag_ids)}]\n  ",
  )

  let dec = @tok.StreamDecoder::new()
  let mut n_gen = 0
  let mut stop = false
  while not(stop) {
    if n_gen >= self.max_tokens ||
      self.model.n_pos() >= self.model.config().n_ctx {
      stop = true
      break
    }
    let next = @engine.sample_logits(self.model.logits(), self.temp, self.rng)
    if next == self.tok.eos_id() || next == self.im_end {
      stop = true
      break
    }
    @stdio.stdout.text.write_string(dec.feed(self.tok.token_bytes(next)))
    self.history.push(next)
    n_gen += 1
    let p = self.model.n_pos()
    self.model.forward(next, p, true)
  }
  let tail = dec.feed([])
  if tail != "" {
    @stdio.stdout.text.write_string(tail)
  }
  @stdio.stdout.text.write_string("\n")

  // the separator belongs to the dialogue either way
  let sep_ids = self.tok.encode("<|im_end|>\n")
  for id in sep_ids {
    self.history.push(id)
  }
  self.cache.finish(self.model, sep_ids)
}

///|
async fn run_repl(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
  use_cache : Bool,
) -> Unit {
  let chat = Chat::new(model, tok, max_tokens, temp, use_cache)
  let mode = if use_cache { "缓存复用" } else { "每轮重算" }
  @stdio.stdout.text.write_string(
    "eclipse-chat · 本地 CPU 推理已就绪\n  /exit 退出 · /reset 清空对话 · 生成上限 \{max_tokens} tokens · 温度 \{temp} · 会话模式: \{mode}\n",
  )
  let mut alive = true
  while alive {
    @stdio.stdout.text.write_string("\nyou> ")
    match @stdio.stdin.text.read_line() {
      None => alive = false
      Some(line) => {
        let text = strip_newline(line)
        if text == "/exit" {
          alive = false
        } else if text == "/reset" {
          chat.reset()
          @stdio.stdout.text.write_string("  (对话已清空)\n")
        } else if text == "" {
          ()
        } else {
          chat.turn(text)
        }
      }
    }
  }
}

///|
/// Remove trailing newline characters from a line read from stdin.
fn strip_newline(s : String) -> String {
  let n = s.length()
  if n == 0 {
    return s
  }
  let last = s[n - 1]
  if last == '\n' || last == '\r' {
    let m = n - 1
    if m > 0 && (s[m - 1] == '\r' || s[m - 1] == '\n') {
      return s[:m - 1].to_string()
    }
    return s[:m].to_string()
  }
  s
}
