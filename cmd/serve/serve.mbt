///|
/// eclipse-serve: HTTP API + web console on top of the local engine.
///
/// The cache policy is injected at compile time via overrides (here:
/// cache_reuse, so the KV cache persists across requests and each request
/// only computes the newly added fragment).

///|
let sys_prompt : String = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"

///|
priv struct Session {
  model : @engine.Qwen2Model
  tok : @tok.Tokenizer
  history : Array[Int32]
  max_tokens : Int32
  temp : Float
  rng : @random.Rand
  im_end : Int32
  n_ctx : Int32
}

///|
async fn Session::new(
  model : @engine.Qwen2Model,
  tok : @tok.Tokenizer,
  max_tokens : Int32,
  temp : Float,
) -> Session {
  let s : Session = {
    model,
    tok,
    history: [],
    max_tokens,
    temp,
    rng: @random.Rand::chacha8(),
    im_end: match tok.token_id("<|im_end|>") {
      Some(id) => id
      None => -1
    },
    n_ctx: model.config().n_ctx,
  }
  s.reset()
  s
}

///|
fn Session::feed(self : Session, ids : Array[Int32]) -> Unit raise {
  let last = ids.length() - 1
  for i, id in ids {
    let p = self.model.n_pos()
    self.model.forward(id, p, i == last)
  }
}

///|
fn Session::reset(self : Session) -> Unit raise {
  self.model.reset()
  self.history.clear()
  let sys_ids = self.tok.encode(sys_prompt)
  for id in sys_ids {
    self.history.push(id)
  }
  self.feed(sys_ids)
}

///|
/// Load a saved dialogue into the session, keeping the tail that fits.
async fn Session::load_archive(
  self : Session,
  name : String,
  archive : @archive.Archive,
) -> Bool {
  match archive.load(name) {
    None => false
    Some(ids) => {
      self.model.reset()
      self.history.clear()
      let keep_from = if ids.length() > self.n_ctx - 1 {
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
/// One user turn. Returns the generated reply text.
async fn Session::turn(self : Session, text : String) -> String {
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

  let dec = @tok.StreamDecoder::new()
  let mut reply = ""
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
    reply = reply + dec.feed(self.tok.token_bytes(next))
    self.history.push(next)
    n_gen += 1
    self.model.forward(next, self.model.n_pos(), true)
  }
  reply = reply + dec.feed([])
  let sep_ids = self.tok.encode("<|im_end|>\n")
  for id in sep_ids {
    self.history.push(id)
  }
  @cache.finish(self.model, sep_ids, self.n_ctx, self.max_tokens)
  reply
}

///|
fn Session::status(self : Session) -> String {
  "缓存 \{self.model.n_pos()} / \{self.n_ctx} tokens · 历史 \{self.history.length()} tokens"
}

///|
/// Handle one HTTP connection: read the request, route it, write a reply.
async fn handle(
  conn : @socket.Tcp,
  session : Session,
  web_dir : String,
  archive : @archive.Archive,
) -> Unit {
  let header_text = match conn.read_until(b"\r\n\r\n", include_delimiter=true) {
    Some(bytes) => @utf8.decode_lossy(bytes)
    None => return
  }
  let lines = header_text.split("\r\n")
  let request_line = lines.next().unwrap_or("")
  // collect headers we care about
  let mut content_length = 0
  for line in lines {
    let l = line.trim().to_string()
    if l.length() > 15 && lower(l[:15].to_string()) == "content-length:" {
      let v = @string.parse_int(l[15:].to_string().trim()) catch { _ => 0 }
      content_length = v
    }
  }
  let body = if content_length > 0 {
    @utf8.decode_lossy(conn.read_exactly(content_length))
  } else {
    ""
  }

  // route
  let parts = request_line.split(" ")
  let method = parts.next().unwrap_or("").to_string()
  let path = parts.next().unwrap_or("").to_string()
  let (code, mime, body_out) = route(
    method, path, body, session, web_dir, archive,
  )
  let reason = match code {
    200 => "OK"
    404 => "Not Found"
    _ => "Internal Server Error"
  }
  let head = "HTTP/1.1 \{code} \{reason}\r\nContent-Type: \{mime}\r\nContent-Length: \{body_out.length()}\r\nConnection: close\r\n\r\n"
  conn.write(@utf8.encode(head + body_out))
  conn.close()
}

///|
/// Route a request; returns (status code, mime type, body).
async fn route(
  http_method : String,
  path : String,
  body : String,
  session : Session,
  web_dir : String,
  archive : @archive.Archive,
) -> (Int32, String, String) {
  if http_method == "GET" && path == "/health" {
    return (200, "application/json", "{\"status\":\"ok\"}")
  }
  if http_method == "GET" && path == "/status" {
    return (200, "application/json", json_status(session))
  }
  if http_method == "POST" && path == "/chat" {
    let j = @json.parse(body) catch {
      _ => return (400, "application/json", bad("invalid JSON"))
    }
    let m = match j.as_object() {
      Some(o) => o
      None =>
        return (400, "application/json", bad("body must be a JSON object"))
    }
    let msg = match m.get("message") {
      Some(v) => v
      None => return (400, "application/json", bad("missing message"))
    }
    let text = match msg.as_string() {
      Some(t) => t
      None => return (400, "application/json", bad("message must be a string"))
    }
    let reply = session.turn(text)
    let om : Map[String, @json.Json] = Map([])
    om.set("reply", @json.Json::string(reply))
    om.set("status", @json.Json::string(session.status()))
    return (200, "application/json", @json.Json::object(om).stringify())
  }
  if http_method == "POST" && path == "/reset" {
    session.reset()
    return (200, "application/json", "{\"ok\":true}")
  }
  if http_method == "POST" && path == "/save" {
    let j = @json.parse(body) catch {
      _ => return (400, "application/json", bad("invalid JSON"))
    }
    let m = match j.as_object() {
      Some(o) => o
      None =>
        return (400, "application/json", bad("body must be a JSON object"))
    }
    let name = match m.get("name") {
      Some(v) =>
        match v.as_string() {
          Some(t) => t
          None => return (400, "application/json", bad("name must be a string"))
        }
      None => return (400, "application/json", bad("missing name"))
    }
    archive.save(name, session.history)
    let om : Map[String, @json.Json] = Map([])
    om.set("ok", @json.Json::boolean(true))
    om.set("tokens", @json.Json::number(session.history.length().to_double()))
    return (200, "application/json", @json.Json::object(om).stringify())
  }
  if http_method == "POST" && path == "/load" {
    let j = @json.parse(body) catch {
      _ => return (400, "application/json", bad("invalid JSON"))
    }
    let m = match j.as_object() {
      Some(o) => o
      None =>
        return (400, "application/json", bad("body must be a JSON object"))
    }
    let name = match m.get("name") {
      Some(v) =>
        match v.as_string() {
          Some(t) => t
          None => return (400, "application/json", bad("name must be a string"))
        }
      None => return (400, "application/json", bad("missing name"))
    }
    match session.load_archive(name, archive) {
      true => return (200, "application/json", json_status(session))
      false => return (404, "application/json", bad("archive not found"))
    }
  }
  if http_method == "GET" && path == "/archives" {
    let names = archive.list()
    let om : Map[String, @json.Json] = Map([])
    let arr : Array[@json.Json] = []
    for n in names {
      arr.push(@json.Json::string(n))
    }
    om.set("archives", @json.Json::array(arr))
    return (200, "application/json", @json.Json::object(om).stringify())
  }
  if http_method == "GET" {
    return serve_static(web_dir, path)
  }
  (404, "application/json", bad("not found"))
}

///|
fn bad(msg : String) -> String {
  let m : Map[String, @json.Json] = Map([])
  m.set("error", @json.Json::string(msg))
  @json.Json::object(m).stringify()
}

///|
fn json_status(session : Session) -> String {
  let m : Map[String, @json.Json] = Map([])
  m.set("status", @json.Json::string(session.status()))
  @json.Json::object(m).stringify()
}

///|
fn arg_str(argv : Array[String], flag : String, default_ : String) -> String {
  let n = argv.length()
  for i in 0..<n {
    if argv[i] == flag && i + 1 < n {
      return argv[i + 1]
    }
  }
  default_
}

///|
fn arg_int(argv : Array[String], flag : String, default_ : Int32) -> Int32 {
  let n = argv.length()
  for i in 0..<n {
    if argv[i] == flag && i + 1 < n {
      let v = @string.parse_int(argv[i + 1]) catch { _ => return default_ }
      return v
    }
  }
  default_
}

///|
fn arg_float(argv : Array[String], flag : String, default_ : Float) -> Float {
  let n = argv.length()
  for i in 0..<n {
    if argv[i] == flag && i + 1 < n {
      let v = @string.parse_double(argv[i + 1]) catch { _ => return default_ }
      return Float::from_double(v)
    }
  }
  default_
}

///|
/// Serve a static file from `web_dir`; "/" maps to index.html.
async fn serve_static(
  web_dir : String,
  path : String,
) -> (Int32, String, String) {
  let rel = if path == "/" { "index.html" } else { path[1:].to_string() }
  // reject traversal attempts
  let mut dots = false
  for i in 0..<(rel.length() - 1) {
    if rel[i] == '.' && rel[i + 1] == '.' {
      dots = true
    }
  }
  if dots {
    return (404, "text/plain; charset=utf-8", "not found")
  }
  let full = web_dir + "/" + rel
  if not(@fs.exists(full)) {
    return (404, "text/plain; charset=utf-8", "not found")
  }
  let bytes = @fs.read_binary(full)
  (200, mime_of(rel), @utf8.decode_lossy(bytes))
}

///|
fn mime_of(name : String) -> String {
  let n = name.length()
  if n >= 5 && name[n - 5:] == ".html" {
    "text/html; charset=utf-8"
  } else if n >= 3 && name[n - 3:] == ".js" {
    "application/javascript; charset=utf-8"
  } else if n >= 4 && name[n - 4:] == ".css" {
    "text/css; charset=utf-8"
  } else if n >= 5 && name[n - 5:] == ".json" {
    "application/json; charset=utf-8"
  } else if n >= 4 && name[n - 4:] == ".svg" {
    "image/svg+xml"
  } else {
    "text/plain; charset=utf-8"
  }
}

///|
async fn main {
  let argv = @env.args()
  let model_path = arg_str(argv, "--model", "")
  if model_path == "" {
    eprintln(
      "usage: eclipse-serve --model <path-to-gguf> [options]\n  --port N         listen port (default 8080)\n  --max-tokens N   generation cap per turn (default 512)\n  --temperature F  sampling temperature (default 0)\n  --n-ctx N        context window for the KV cache (default 1024)\n  --web-dir DIR    static web root (default: ./web)\n  --archive-dir DIR  dialogue archive directory (default: ./archive)",
    )
  } else {
    let path = model_path
    let port = arg_int(argv, "--port", 8080)
    let f = @gguf.load(path)
    let tok = @tok.Tokenizer::from_gguf(f)
    let model = @engine.Qwen2Model::new(f, arg_int(argv, "--n-ctx", 1024))
    let session = Session::new(
      model,
      tok,
      arg_int(argv, "--max-tokens", 512),
      arg_float(argv, "--temperature", 0.0),
    )
    let archive = @archive.Archive::new(
      arg_str(argv, "--archive-dir", "archive"),
    )
    let web_dir = arg_str(argv, "--web-dir", "web")
    let addr = @socket.Addr::parse("0.0.0.0:\{port}") catch {
      _ => fail("invalid port \{port}")
    }
    let server = @socket.TcpServer::TcpServer(addr, reuse_addr=true)
    println(
      "eclipse-serve listening on http://127.0.0.1:\{port} (cache: reuse)",
    )
    while true {
      let conn = server.accept()
      handle(conn, session, web_dir, archive) catch {
        _ => () // a dropped or malformed request should not kill the server
      }
    }
  }
}
