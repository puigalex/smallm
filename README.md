# smallm

English | [Español](README.es.md)

A terminal UI (TUI) to chat with **local** models through [Ollama](https://ollama.com)
or [llama.cpp](https://github.com/ggml-org/llama.cpp).

<!-- ![smallm TUI](assets/screenshot.png) -->

## Features

- **One TUI, two backends**: pick Ollama or llama.cpp, then a model and its
  context window.
- **Managed lifecycle**: starts `ollama serve` / `llama-server` when needed and
  shuts them down cleanly on exit (SIGTERM, so no orphaned runners hogging VRAM).
- **`.gguf` support**: scans a configurable directory for models and reads the
  native context length straight from the GGUF header.
- **Streaming chat** with a `/think` toggle, answer cancellation (`Esc` twice)
  and a `/help` overlay.
- **File tools with permissions**: supported models can list, read and write
  files after per-operation confirmation or an explicitly saved folder grant.
- **Context-full recovery**: when the conversation outgrows the model's context
  window, the backend's error is surfaced with options to clear the history or
  pick another model (or a larger context) — no generic "400" guesswork.
- **Live metrics**: an *Info* panel with system RAM, model RSS and NVIDIA VRAM,
  plus a *Specs* panel with time-to-first-token and tokens/second reported by the
  backend.
- **Memory-aware**: one model resident at a time by default; switching unloads
  the previous one.

## Requirements

- **Linux or macOS**. Windows is not supported.
- [Ollama](https://ollama.com) and/or [llama.cpp](https://github.com/ggml-org/llama.cpp)
  (the `llama-server` binary). `smallm` starts them but does **not** install them.
- NVIDIA GPU optional: VRAM is shown via `nvidia-smi` when available.
- To build from source: **Rust 1.88+**.

## Install

### One-liner (prebuilt binary, no Rust needed)

```sh
curl -fsSL https://raw.githubusercontent.com/puigalex/smallm/main/install.sh | sh
```

Installs into `~/.local/bin` (override with `INSTALL_DIR=...`). Prebuilt binaries
cover Linux (x86_64 static, aarch64) and macOS (Apple Silicon and Intel).

### From source

```sh
cargo install --locked --git https://github.com/puigalex/smallm
```

## Usage

```sh
smallm           # open the TUI
smallm models    # list detected local models
smallm config    # create/print the config file path
```

Inside the TUI, any message starting with `/` is a command:

| Command       | Action                          |
| ------------- | ------------------------------- |
| `/model`, `/m` | pick a model                    |
| `/backend`, `/b` | pick Ollama or llama.cpp      |
| `/dir`, `/d`  | browse for the models directory |
| `/pull`, `/p` | download a model (Ollama)       |
| `/tools`      | configure file tools (`on`/`off` also works) |
| `/think`, `/t` | toggle thinking                |
| `/new`        | start a fresh conversation      |
| `/panel`      | show/hide the side panel        |
| `/unload`, `/u` | unload the model from memory  |
| `/ps`         | list models loaded in Ollama    |
| `/help`, `/h` | show help                       |
| `/quit`, `/q` | quit (or `Ctrl+C`)              |

Scroll with the mouse wheel, `↑`/`↓` or `PgUp`/`PgDn`. Hold **Shift** while
dragging to select/copy text (mouse capture is enabled).

## Configuration

`smallm` uses built-in defaults when no configuration file exists. Run
`smallm config` to create a starter file without overwriting an existing one;
the command also prints its actual location. Saving persistent tool settings
can create or update the file too.

Default locations:

| Platform | Configuration | State and logs |
| -------- | ------------- | -------------- |
| Linux | `$XDG_CONFIG_HOME/smallm/config.toml`, or `~/.config/smallm/config.toml` | `$XDG_CACHE_HOME/smallm/`, or `~/.cache/smallm/` |
| macOS | `~/Library/Application Support/smallm/config.toml` | `~/Library/Caches/smallm/` |

Example configuration:

```toml
[ollama]
auto_spawn = true

[models]
keep_alive = "5m"
warmup_on_switch = true
max_loaded_models = 1

[llamacpp]
auto_spawn = true
base_port = 8080
models_dir = "~/models"
server_binary = "llama-server"

[tools]
enabled = true
max_turns = 8
result_max_chars = 8000
```

## File tools

For models with tool-calling support, `smallm` can offer `list_dir`, `read_file`
and `write_file`. Tools are enabled by default. Every operation asks for
confirmation unless it is covered by a previously saved grant. Read and write
permissions are independent: choosing **always** stores a folder grant for the
requested access only.

Use `/tools` to enable or disable individual tools, `/tools off` to disable all
tools, and `/tools on` to re-enable them. Disabling a tool hides its schema from
the model but does not revoke previously saved grants.

## Notes

- `smallm` orchestrates the servers but does not install Ollama or llama.cpp.
- To keep memory use bounded, switching backends or shutting down can unload
  models from an existing Ollama daemon, including models loaded outside `smallm`.
- On macOS, the RAM/RSS metrics (which read `/proc`) are unavailable; everything
  else works.
- On Linux, prefer the static (musl) x86_64 build for maximum compatibility
  across distributions.

## License

MIT © puigalex
