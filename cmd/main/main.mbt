///|
/// Entry point for the CLI or runnable program.
/// Keep main focused; logic lives in the library package.
/// Run with `moon run cmd/main`, or build a native binary with
/// `moon build --target native`.
fn main {
  println(@lib.greeting())
}
