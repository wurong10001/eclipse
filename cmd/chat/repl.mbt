///|
/// Interactive chat loop driven by the Qwen chat template, with a
/// pluggable cache policy (injected at compile time) and a local
/// conversation archive.
priv struct Chat {
  model : @engine.Qwen2Model
  tok : @tok.Tokenizer
  history : Array[Int32] // all tokens of the dialogue so far
  max_tokens : Int32
  temp : Float
  rng : @random.Rand
  im_end : Int32
  n_ctx : Int32
  archive : @archive.Archive
}

///|
let sys_prompt : String = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"

///|
async fn Chat::new(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
  archive_dir : String,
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
    archive: @archive.Archive::new(archive_dir),
  }
  chat.reset()
  chat
}

///|
/// Feed token ids through the model from the current cache position; only
/// the last one produces logits.
fn Chat::feed(self : Chat, ids : Array[Int32]) -> Unit raise {
  let last = ids.length() - 1
  for i, id in ids {
    let p = self.model.n_pos()
    self.model.forward(id, p, i == last)
  }
}

///|
/// Start a fresh conversation: clear the history and re-feed the system prompt.
fn Chat::reset(self : Chat) -> Unit raise {
  self.model.reset()
  self.history.clear()
  let sys_ids = self.tok.encode(sys_prompt)
  for id in sys_ids {
    self.history.push(id)
  }
  self.feed(sys_ids)
}

///|
/// Load a saved dialogue (token ids) into the cache, keeping only the tail
/// that fits the context window.
async fn Chat::load_archive(self : Chat, name : String) -> Bool {
  match self.archive.load(name) {
    None => false
    Some(ids) => {
      self.model.reset()
      self.history.clear()
      let keep_from = if ids.length() > self.n_ctx - 1 {
        @stdio.stdout.text.write_string(
          "  (档案超长，仅保留最近 \{self.n_ctx - 1} tokens)\n",
        )
        ids.length() - (self.n_ctx - 1)
      } else {
        0
      }
      for i in keep_from..<ids.length() {
        self.history.push(ids[i])
      }
      self.feed(self.history)
      true
    }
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

  @cache.prepare(
    self.model,
    self.history,
    frag_ids,
    self.n_ctx,
    self.max_tokens,
  )

  @stdio.stdout.text.write_string("ai> [\{cache_status(self, frag_ids)}]\n  ")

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

  // the separator belongs to the dialogue either way
  let sep_ids = self.tok.encode("<|im_end|>\n")
  for id in sep_ids {
    self.history.push(id)
  }
  @cache.finish(self.model, sep_ids, self.n_ctx, self.max_tokens)
}

///|
fn cache_status(self : Chat, frag_ids : Array[Int32]) -> String {
  @cache.status(self.model, frag_ids)
}

///|
async fn run_repl(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
  archive_dir : String,
) -> Unit {
  let chat = Chat::new(model, tok, max_tokens, temp, archive_dir)
  @stdio.stdout.text.write_string(
    "eclipse-chat · 本地 CPU 推理已就绪\n  /exit 退出 · /reset 清空 · /save <名> /load <名> /ls 存档\n  生成上限 \{max_tokens} tokens · 温度 \{temp}\n",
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
        } else if text == "/ls" {
          let names = chat.archive.list()
          if names.length() == 0 {
            @stdio.stdout.text.write_string("  (档案馆为空)\n")
          } else {
            @stdio.stdout.text.write_string("  " + names.join("  ") + "\n")
          }
        } else if text.length() > 6 && text[:6] == "/save " {
          let name = text[6:].to_string().trim().to_string()
          chat.archive.save(name, chat.history)
          @stdio.stdout.text.write_string(
            "  (已保存 \{name} · \{chat.history.length()} tokens)\n",
          )
        } else if text.length() > 6 && text[:6] == "/load " {
          let name = text[6:].to_string().trim().to_string()
          if chat.load_archive(name) {
            @stdio.stdout.text.write_string(
              "  (已加载 \{name} · \{chat.history.length()} tokens)\n",
            )
          } else {
            @stdio.stdout.text.write_string("  (档案 \{name} 不存在)\n")
          }
        } else if text == "" || (text.length() > 0 && text[0] == '/') {
          if text != "" {
            @stdio.stdout.text.write_string("  (未知命令)\n")
          }
        } else {
          chat.turn(text)
        }
      }
    }
  }
}

///|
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
