# smallm

[English](README.md) | Español

Una interfaz de terminal (TUI) para chatear con modelos **locales** mediante
[Ollama](https://ollama.com) o [llama.cpp](https://github.com/ggml-org/llama.cpp).

<!-- ![smallm TUI](assets/screenshot.png) -->

## Características

- **Una TUI, dos backends**: elige Ollama o llama.cpp, y luego el modelo y su
  ventana de contexto.
- **Ciclo de vida gestionado**: arranca `ollama serve` / `llama-server` cuando
  hace falta y los cierra limpio al salir (SIGTERM, sin runners huérfanos
  reteniendo VRAM).
- **Soporte `.gguf`**: escanea un directorio configurable y lee el contexto nativo
  directamente del header del GGUF.
- **Chat en streaming** con toggle `/think`, cancelación de respuesta (`Esc` dos
  veces) y ventana `/help`.
- **Herramientas de archivos con permisos**: los modelos compatibles pueden
  listar, leer y escribir archivos tras confirmar cada operación o conceder
  explícitamente un permiso persistente de carpeta.
- **Recuperación ante contexto lleno**: si la conversación supera la ventana de
  contexto del modelo, el error del backend se muestra con opciones para borrar
  el historial o elegir otro modelo (o un contexto mayor) — nada de «400»
  genéricos.
- **Métricas en vivo**: panel *Info* con RAM del sistema, RSS de los modelos y
  VRAM NVIDIA, y panel *Specs* con «tiempo a primer token» y tokens/segundo
  reportados por el backend.
- **Consciente de la memoria**: un solo modelo residente a la vez por defecto; al
  cambiar se descarga el anterior.

## Requisitos

- **Linux o macOS**. Windows no está soportado.
- [Ollama](https://ollama.com) y/o [llama.cpp](https://github.com/ggml-org/llama.cpp)
  (el binario `llama-server`). `smallm` los arranca pero **no** los instala.
- GPU NVIDIA opcional: la VRAM se muestra vía `nvidia-smi` si está disponible.
- Para compilar desde el código: **Rust 1.88+**.

## Instalación

### One-liner (binario precompilado, sin Rust)

```sh
curl -fsSL https://raw.githubusercontent.com/puigalex/smallm/main/install.sh | sh
```

Instala en `~/.local/bin` (se puede cambiar con `INSTALL_DIR=...`). Hay binarios
para Linux (x86_64 estático, aarch64) y macOS (Apple Silicon e Intel).

### Desde el código

```sh
cargo install --locked --git https://github.com/puigalex/smallm
```

## Uso

```sh
smallm           # abre la TUI
smallm models    # lista los modelos locales detectados
smallm config    # crea/muestra la ruta del archivo de configuración
```

Dentro de la TUI, todo mensaje que empiece por `/` es un comando:

| Comando       | Acción                          |
| ------------- | ------------------------------- |
| `/model`, `/m` | elegir modelo                  |
| `/backend`, `/b` | elegir Ollama o llama.cpp    |
| `/dir`, `/d`  | navegar a la carpeta de modelos |
| `/pull`, `/p` | descargar un modelo (Ollama)    |
| `/tools`      | configurar herramientas de archivos (también `on`/`off`) |
| `/think`, `/t` | activar/desactivar thinking    |
| `/new`        | empezar una conversación nueva  |
| `/panel`      | mostrar/ocultar panel lateral   |
| `/unload`, `/u` | descargar el modelo de memoria |
| `/ps`         | modelos cargados en Ollama      |
| `/help`, `/h` | mostrar la ayuda                |
| `/quit`, `/q` | salir (o `Ctrl+C`)              |

Scroll con la rueda del ratón, `↑`/`↓` o `RePág`/`AvPág`. Mantén **Shift**
mientras arrastras para seleccionar/copiar texto (la captura de ratón está activa).

## Configuración

`smallm` usa valores por defecto si no existe un archivo de configuración.
Ejecuta `smallm config` para crear uno inicial sin sobrescribir el existente;
el comando también muestra su ubicación real. Guardar ajustes persistentes de
herramientas también puede crear o actualizar el archivo.

Ubicaciones por defecto:

| Plataforma | Configuración | Estado y logs |
| ---------- | ------------- | ------------- |
| Linux | `$XDG_CONFIG_HOME/smallm/config.toml`, o `~/.config/smallm/config.toml` | `$XDG_CACHE_HOME/smallm/`, o `~/.cache/smallm/` |
| macOS | `~/Library/Application Support/smallm/config.toml` | `~/Library/Caches/smallm/` |

Ejemplo de configuración:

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

## Herramientas de archivos

En modelos compatibles con tool-calling, `smallm` puede ofrecer `list_dir`,
`read_file` y `write_file`. Las herramientas están activadas por defecto. Cada
operación pide confirmación salvo que esté cubierta por un permiso guardado
anteriormente. Los permisos de lectura y escritura son independientes: al elegir
**siempre** solo se guarda el acceso solicitado para esa carpeta.

Usa `/tools` para activar o desactivar herramientas individuales, `/tools off`
para desactivarlas todas y `/tools on` para reactivarlas. Desactivar una
herramienta oculta su esquema al modelo, pero no revoca permisos ya guardados.

## Notas

- `smallm` orquesta los servidores pero no instala Ollama ni llama.cpp.
- Para limitar el uso de memoria, cambiar de backend o salir puede descargar
  modelos de un daemon de Ollama existente, incluso modelos cargados fuera de
  `smallm`.
- En macOS las métricas de RAM/RSS (que leen `/proc`) no están disponibles; el
  resto funciona.
- En Linux, usa el binario estático (musl) de x86_64 para máxima compatibilidad
  entre distribuciones.

## Licencia

MIT © puigalex
