///|
/// Interactive chat loop driven by the Qwen chat template.
///
/// The KV cache persists across turns: each turn only forwards the newly
/// added prompt fragment plus generated tokens, so a multi-turn
/// conversation does not recompute history (prefix reuse).
priv struct Chat {
  model : @engine.Qwen2Model
  tok : @tok.Tokenizer
  history : Array[Int32] // all tokens currently held in the KV cache
  max_tokens : Int32
  temp : Float
  rng : @random.Rand
  im_end : Int32
  n_ctx : Int32
}

///|
let sys_prompt : String = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"

///|
async fn Chat::new(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
) -> Chat {
  let im_end = match tok.token_id("<|im_end|>") {
    Some(id) => id
    None => -1
  }
  let chat : Chat = {
    model,
    tok,
    history: [],
    max_tokens,
    temp,
    rng: @random.Rand::chacha8(),
    im_end,
    n_ctx: model.config().n_ctx,
  }
  chat.reset()
  chat
}

///|
/// Feed token ids through the model, continuing from the current cache
/// position. Only the last token produces logits.
fn Chat::feed(self : Chat, ids : Array[Int32]) -> Unit raise {
  let last = ids.length() - 1
  for i, id in ids {
    let p = self.model.n_pos()
    self.model.forward(id, p, i == last)
  }
}

///|
fn Chat::track(self : Chat, ids : Array[Int32]) -> Unit {
  for id in ids {
    self.history.push(id)
  }
}

///|
/// Start a fresh conversation: rewind the cache and re-feed the system prompt.
async fn Chat::reset(self : Chat) -> Unit {
  self.model.reset()
  self.history.clear()
  let sys_ids = self.tok.encode(sys_prompt)
  self.feed(sys_ids)
  self.track(sys_ids)
}

///|
/// One user turn: append the user fragment, generate the reply.
async fn Chat::turn(self : Chat, text : String) -> Unit {
  let frag = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
  let frag_ids = self.tok.encode(frag)
  let room = self.n_ctx - self.model.n_pos()
  if room <= frag_ids.length() + self.max_tokens + 8 {
    // Simple form of sliding window: the cache cannot hold this turn, so
    // restart from the system prompt.
    @stdio.stdout.text.write_string(
      "  (上下文已满，重置对话历史)\n",
    )
    self.reset()
  }

  let before = self.model.n_pos()
  self.feed(frag_ids)
  self.track(frag_ids)

  @stdio.stdout.text.write_string(
    "ai> [新 \{frag_ids.length()} tokens · 缓存 \{before} tokens]\n  ",
  )

  let dec = @tok.StreamDecoder::new()
  let mut n_gen = 0
  let mut stop = false
  while not(stop) {
    if n_gen >= self.max_tokens || self.model.n_pos() >= self.n_ctx {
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
    self.model.forward(next, self.model.n_pos(), true)
  }
  let tail = dec.feed([])
  if tail != "" {
    @stdio.stdout.text.write_string(tail)
  }
  @stdio.stdout.text.write_string("\n")

  // keep the separator tail in the cache so the model sees the same
  // token sequence as a fresh full encoding of the whole dialogue
  let sep_ids = self.tok.encode("<|im_end|>\n")
  self.feed(sep_ids)
  self.track(sep_ids)
}

///|
async fn run_repl(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
) -> Unit {
  let chat = Chat::new(model, tok, max_tokens, temp)
  @stdio.stdout.text.write_string(
    "eclipse-chat · 本地 CPU 推理已就绪\n  /exit 退出 · /reset 清空对话 · 生成上限 \{max_tokens} tokens · 温度 \{temp}\n",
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
