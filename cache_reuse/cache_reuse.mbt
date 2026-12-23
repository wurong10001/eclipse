// Server cache policy: keep the KV cache across turns and feed only newly
// encoded tokens (prefix reuse), with a sliding-window reset when the
// context fills up.

///|
pub fn prepare(
  model : @engine.Qwen2Model,
  _history : Array[Int32],
  frag_ids : Array[Int32],
  n_ctx : Int32,
  max_tokens : Int32,
) -> Unit raise {
  let room = n_ctx - model.n_pos()
  if room <= frag_ids.length() + max_tokens + 8 {
    // simplest sliding window: restart the cache from scratch
    println("  (上下文已满，重置对话历史)")
    model.reset()
  }
  let last = frag_ids.length() - 1
  for i, id in frag_ids {
    let p = model.n_pos()
    model.forward(id, p, i == last)
  }
}

///|
pub fn finish(
  model : @engine.Qwen2Model,
  sep_ids : Array[Int32],
  _n_ctx : Int32,
  _max_tokens : Int32,
) -> Unit raise {
  // keep the separator in the cache so the next turn sees the same token
  // sequence a fresh full encoding would produce
  let last = sep_ids.length() - 1
  for i, id in sep_ids {
    let p = model.n_pos()
    model.forward(id, p, i == last)
  }
}

///|
pub fn status(model : @engine.Qwen2Model, frag_ids : Array[Int32]) -> String {
  "新 \{frag_ids.length()} tokens · 缓存 \{model.n_pos()} tokens"
}
