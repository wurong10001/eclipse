///|
/// Session cache strategy: how the conversation history reaches the model.
///
/// One repository, one binary, two pluggable behaviors selected at startup:
/// - `Fresh` recomputes the whole dialogue every turn (local default:
///   simple, nothing retained between turns)
/// - `Persistent` keeps the KV cache across turns and only feeds newly
///   encoded tokens (server mode: prefix reuse saves compute per turn)
priv enum SessionCache {
  Fresh(Int32)
  Persistent(Int32, Int32)
}

///|
/// Prepare the model so its logits are ready for the first generated token
/// of this turn. `history` already includes `frag_ids`.
async fn SessionCache::prepare(
  self : SessionCache,
  model : @engine.Qwen2Model,
  history : Array[Int32],
  frag_ids : Array[Int32],
) -> Unit {
  match self {
    Fresh(n_ctx) => {
      // the whole dialogue must fit; keep the most recent part if not
      let cap = n_ctx - 64
      let start = if history.length() > cap {
        @stdio.stdout.text.write_string(
          "  (对话超长，仅保留最近 \{cap} tokens)\n",
        )
        history.length() - cap
      } else {
        0
      }
      model.reset()
      let last = history.length() - 1
      for i in start..<history.length() {
        model.forward(history[i], i - start, i == last)
      }
    }
    Persistent(n_ctx, max_tokens) => {
      let room = n_ctx - model.n_pos()
      if room <= frag_ids.length() + max_tokens + 8 {
        // simplest sliding window: restart the cache from scratch
        @stdio.stdout.text.write_string(
          "  (上下文已满，重置对话历史)\n",
        )
        model.reset()
      }
      let last = frag_ids.length() - 1
      for i, id in frag_ids {
        let p = model.n_pos()
        model.forward(id, p, i == last)
      }
    }
  }
}

///|
/// Called after generation completed, with the separator token ids.
fn SessionCache::finish(
  self : SessionCache,
  model : @engine.Qwen2Model,
  sep_ids : Array[Int32],
) -> Unit raise {
  match self {
    Fresh(_) => () // nothing persists; the next turn restarts from scratch
    Persistent(_) => {
      // keep the separator in the cache so the next turn sees the same
      // token sequence a fresh full encoding would produce
      let last = sep_ids.length() - 1
      for i, id in sep_ids {
        let p = model.n_pos()
        model.forward(id, p, i == last)
      }
    }
  }
}

///|
/// One-line status shown before the reply.
fn SessionCache::status(
  self : SessionCache,
  model : @engine.Qwen2Model,
  frag_ids : Array[Int32],
) -> String {
  match self {
    Fresh(_) => "重算 \{frag_ids.length()} prompt tokens"
    Persistent(_) =>
      "新 \{frag_ids.length()} tokens · 缓存 \{model.n_pos()} tokens"
  }
}
