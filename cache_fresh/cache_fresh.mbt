// Default cache policy: recompute the whole dialogue every turn.
//
// Simple and stateless between turns; used by the local chat client.

///|
pub fn prepare(
  model : @engine.Qwen2Model,
  history : Array[Int32],
  frag_ids : Array[Int32],
  n_ctx : Int32,
  _max_tokens : Int32,
) -> Unit raise {
  // the whole dialogue must fit; keep the most recent part if not
  let cap = n_ctx - 64
  let start = if history.length() > cap {
    println("  (对话超长，仅保留最近 \{cap} tokens)")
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

///|
pub fn finish(
  _model : @engine.Qwen2Model,
  _sep_ids : Array[Int32],
  _n_ctx : Int32,
  _max_tokens : Int32,
) -> Unit raise {
  // nothing persists: the next turn restarts from scratch
}

///|
pub fn status(_model : @engine.Qwen2Model, frag_ids : Array[Int32]) -> String {
  "重算 \{frag_ids.length()} prompt tokens"
}
