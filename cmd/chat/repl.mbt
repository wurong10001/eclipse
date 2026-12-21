///|
/// Interactive chat loop driven by the Qwen chat template.
async fn run_repl(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
) -> Unit {
  let sys_prompt = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
  let mut history = sys_prompt
  let rng = @random.Rand::chacha8()
  let im_end = match tok.token_id("<|im_end|>") {
    Some(id) => id
    None => -1
  }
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
          history = sys_prompt
          @stdio.stdout.text.write_string("  (对话已清空)\n")
        } else if text == "" {
          ()
        } else {
          let prompt = history +
            "<|im_start|>user\n" +
            text +
            "<|im_end|>\n<|im_start|>assistant\n"
          history = generate_reply(
            model, tok, prompt, max_tokens, temp, rng, im_end,
          )
        }
      }
    }
  }
}

///|
/// Run the prompt through the model and generate the assistant reply.
/// Returns the prompt extended with the generated text (and `<|im_end|>`).
async fn generate_reply(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  prompt : String,
  max_tokens : Int32,
  temp : Float,
  rng : @random.Rand,
  im_end : Int32,
) -> String {
  let ids = tok.encode(prompt)
  let cfg = model.config()
  let last = ids.length() - 1
  let mut pos = 0
  for i, id in ids {
    model.forward(id, pos, i == last)
    pos += 1
  }

  @stdio.stdout.text.write_string("ai> ")
  let dec = @tok.StreamDecoder::new()
  let mut reply = ""
  let mut n_gen = 0
  let mut stop = false
  while not(stop) {
    if n_gen >= max_tokens || pos >= cfg.n_ctx {
      stop = true
      break
    }
    let next = @engine.sample_logits(model.logits(), temp, rng)
    if next == tok.eos_id() || next == im_end {
      stop = true
      break
    }
    let piece = dec.feed(tok.token_bytes(next))
    @stdio.stdout.text.write_string(piece)
    reply = reply + piece
    n_gen += 1
    model.forward(next, pos, true)
    pos += 1
  }
  // flush any buffered partial UTF-8
  let tail = dec.feed([])
  if tail != "" {
    @stdio.stdout.text.write_string(tail)
    reply = reply + tail
  }
  @stdio.stdout.text.write_string("\n")
  prompt + reply + "<|im_end|>\n"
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
