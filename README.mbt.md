# eclipse

一个纯 [MoonBit](https://www.moonbitlang.com) 实现的 GGUF 本地 LLM 推理引擎与聊天客户端。
无 C++ 依赖、无外部推理库——从二进制解析、BPE 分词到 CPU 前向计算全部由 MoonBit 完成。

目前支持 Qwen2 / Qwen2.5 架构（含 GQA）与 `F32 / F16 / Q5_0 / Q8_0 / Q4_K / Q6_K` 量化格式。

## 功能

- **GGUF v3 解析器**：元数据、tensor 目录、量化布局表
- **Tokenizer**：GPT-2 字节级 BPE + Qwen2 预分词规则（与官方 tokenizer 输出逐 token 一致）
- **CPU 推理引擎**：RMSNorm、RoPE、GQA attention、SwiGLU FFN、KV cache，
  Q4_K / Q6_K 等 K-quants 按 llama.cpp 的 `ggml-quants.c` 公式反量化，并融合点积内核
- **eclipse-chat**：交互式多轮对话 REPL，多轮上下文、流式 UTF-8 输出、temperature 采样

## 快速开始

```bash
# 安装 MoonBit 工具链：curl -fsSL https://cli.moonbitlang.com/install/unix.sh | bash
# 下载一个 GGUF 模型（示例使用 Qwen2.5-0.5B-Instruct Q4_K_M）
modelscope download --model Qwen/Qwen2.5-0.5B-Instruct-GGUF \
  qwen2.5-0.5b-instruct-q4_k_m.gguf --local_dir ./models

cd eclipse
moon run --release cmd/chat -- --model ../models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

REPL 内：`/reset` 清空对话，`/exit` 退出。

其他命令行参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--temperature F` | `0` | 采样温度，`0` 为贪心解码 |
| `--max-tokens N` | `512` | 每轮生成 token 上限 |
| `--n-ctx N` | `1024` | KV cache 上下文长度 |
| `--tok-test` | — | 对照官方 tokenizer 做 8 组编码/解码自检 |
| `--gen-test` | — | 贪心生成冒烟测试 |
| `--archive-dir DIR` | `archive` | 对话档案馆目录（`/save /load /ls`） |
| `--quiet` | — | 跳过模型摘要 |

## 多入口与虚拟包

一个仓库、一份核心代码，两个编译入口：

| 产物 | 缓存策略 | 说明 |
|---|---|---|
| `cmd/chat` | `cache_fresh`（每轮重算） | 本地交互 REPL，含对话档案馆 |
| `cmd/serve` | `cache_reuse`（KV 跨轮复用） | HTTP API + 静态 Web 控制台 |

缓存策略以**虚拟包**（virtual package）声明在 `cache/`（只有接口），两个实现包
`cache_fresh/`、`cache_reuse/` 各自 `virtual(implement:)`；入口在 moon.pkg 里用
`overrides:` 在编译期注入——零运行时开销，两个产物互相隔离。

```bash
moon build --release cmd/chat   # 本地客户端
moon build --release cmd/serve  # 服务器
```

## 对话档案馆

聊天会把对话保存为 JSON token id 数组，可完整恢复（同样的分词边界）：

- chat REPL：`/save <名>`、`/load <名>`、`/ls`
- serve HTTP：`POST /save`、`POST /load`、`GET /archives`

## 代码结构

```
gguf/          GGUF v3 二进制解析
tokenizer/     GPT-2 BPE + Qwen2 预分词 + 流式 UTF-8 解码
engine/        CPU 推理（反量化 / 融合 dot / Qwen2 前向 / 采样）
cache/         虚拟包：缓存策略接口
cache_fresh/   每轮重算实现（本地）
cache_reuse/   KV 跨轮复用实现（服务器）
archive/       对话档案馆（JSON token ids）
cmd/chat/      本地 REPL 客户端
cmd/serve/     HTTP 服务器（REST API + 静态 web 根目录）
web/           前端控制台（index.html / app.js / style.css）
cmd/main/      最小可执行示例
```

## 测试

```bash
moon test        # 11 个测试：dtype 布局、反量化/点积交叉验证、BPE、UTF-8 解码
```

## 性能

630M 参数的 Q4_K_M 模型，在手机 aarch64 CPU 单线程 release 构建下约 1–2 秒/token。
后续可加 SIMD 点积与多线程进一步加速。

## 许可

Apache-2.0
