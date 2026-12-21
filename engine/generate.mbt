// Sampling from model logits.

///|
/// Sample a token id from logits.
///
/// `temp <= 0` selects greedy argmax. Otherwise the logits are turned into
/// a softmax distribution scaled by `temp` and sampled with `rng`.
/// The `logits` array is overwritten with probabilities in place.
pub fn sample_logits(
  logits : Array[Float],
  temp : Float,
  rng : @random.Rand,
) -> Int32 {
  let n = logits.length()
  if n == 0 {
    return 0
  }
  let mut max_v : Float = logits[0]
  let mut best : Int32 = 0
  for i in 1..<n {
    if logits[i] > max_v {
      max_v = logits[i]
      best = i
    }
  }
  if temp <= 0.01 {
    return best
  }
  let one_f : Float = 1.0
  let inv_t = one_f / temp
  // build probability distribution in place
  let mut total : Float = 0.0
  for i in 0..<n {
    let e = Float::from_double(
      @math.exp(((logits[i] - max_v) * inv_t).to_double()),
    )
    logits[i] = e
    total += e
  }
  let r = rng.float() * total
  let mut acc : Float = 0.0
  for i in 0..<n {
    acc += logits[i]
    if acc >= r {
      return i
    }
  }
  n - 1
}

///|
/// Stop generation when the model emits any of these tokens.
pub fn is_stop_token(id : Int32, eos : Int32, im_end : Int32) -> Bool {
  id == eos || id == im_end
}
