use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseEvent, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::backend::CrosstermBackend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Widget, Wrap};
use ratatui::{Frame, Terminal};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{Mutex, mpsc};

use crate::agent::{self, AgentEvent, Decision, PermissionRequest};
use crate::app::{App, BrowserEntry, InputMode, Loading};
use crate::config::{Config, DirGrant, GrantAccess};
use crate::manager::ModelManager;
use crate::markdown::{MdStyles, render_blocks};
use crate::provider::llamacpp::LlamaCppProvider;
use crate::provider::ollama::OllamaProvider;
use crate::provider::{
    ChatMessage, ChatRequest, DEFAULT_CTX, ModelInfo, Provider, ProviderKind, Role,
};
use crate::resources;
use crate::tools::{self, perms};

enum PullEvent {
    Line(String),
    Done,
    Error(String),
}

/// Resultado de una precarga de modelo en background.
enum LoadEvent {
    Loaded(String),
    Failed(String, String),
}

/// Evento de terminal que nos interesa (teclas y rueda del ratón).
enum TermEvent {
    Key(KeyEvent),
    Mouse(MouseEvent),
}

enum LoopAction {
    Continue,
    Quit,
}

pub async fn run() -> Result<()> {
    let config = Config::load()?;
    let manager = Arc::new(Mutex::new(ModelManager::new(config.clone())));
    let orphans = manager.lock().await.init().await;

    let mut app = App::new(config);
    app.refresh_models().await;
    refresh_resources(&mut app);

    if !orphans.is_empty() {
        app.status = format!("limpié {} proceso(s) huérfano(s) previos", orphans.len());
    }
    if app.has_both_backends() {
        app.mode = InputMode::PickBackend;
        app.picker_index = 0;
        if app.status.is_empty() {
            app.status =
                "detecté ollama y llama.cpp — elige (Esc para escribir comandos)".to_string();
        }
    }

    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<TermEvent>();
    std::thread::spawn(move || {
        loop {
            if !event::poll(Duration::from_millis(50)).unwrap_or(false) {
                continue;
            }
            let ev = match event::read() {
                Ok(Event::Key(k)) if k.kind == KeyEventKind::Press => TermEvent::Key(k),
                Ok(Event::Mouse(m))
                    if matches!(
                        m.kind,
                        MouseEventKind::ScrollUp | MouseEventKind::ScrollDown
                    ) =>
                {
                    TermEvent::Mouse(m)
                }
                _ => continue,
            };
            if event_tx.send(ev).is_err() {
                break;
            }
        }
    });

    let (signal_tx, mut signal_rx) = mpsc::unbounded_channel::<()>();
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let tx = signal_tx.clone();
        tokio::spawn(async move {
            let mut sigterm = signal(SignalKind::terminate()).ok();
            let mut sighup = signal(SignalKind::hangup()).ok();
            let fired = match (&mut sigterm, &mut sighup) {
                (Some(t), Some(h)) => tokio::select! {
                    _ = t.recv() => true,
                    _ = h.recv() => true,
                },
                (Some(t), None) => {
                    t.recv().await;
                    true
                }
                (None, Some(h)) => {
                    h.recv().await;
                    true
                }
                (None, None) => false,
            };
            if fired {
                let _ = tx.send(());
            }
        });
    }
    drop(signal_tx);

    let res = app_loop(
        &mut terminal,
        &mut app,
        manager.clone(),
        &mut event_rx,
        &mut signal_rx,
    )
    .await;

    manager.lock().await.shutdown().await;

    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    )?;
    terminal.show_cursor()?;

    res
}

async fn app_loop(
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    app: &mut App,
    manager: Arc<Mutex<ModelManager>>,
    event_rx: &mut mpsc::UnboundedReceiver<TermEvent>,
    signal_rx: &mut mpsc::UnboundedReceiver<()>,
) -> Result<()> {
    let (stream_tx, mut stream_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let (pull_tx, mut pull_rx) = mpsc::unbounded_channel::<PullEvent>();
    let (load_tx, mut load_rx) = mpsc::unbounded_channel::<LoadEvent>();

    loop {
        app.clear_expired_status();
        terminal.draw(|f| draw(f, app))?;

        let action = tokio::select! {
            maybe_ev = event_rx.recv() => match maybe_ev {
                Some(first) => {
                    let mut size = terminal.size()?;
                    let mut act = handle_term_event(
                        app,
                        first,
                        &mut size,
                        &manager,
                        &stream_tx,
                        &pull_tx,
                        &load_tx,
                    )
                    .await?;
                    // Drena los eventos ya encolados (p. ej. ráfagas de rueda/trackpad)
                    // antes de redibujar, para que la vista nunca quede atrasada.
                    while matches!(act, LoopAction::Continue)
                        && let Ok(next) = event_rx.try_recv()
                    {
                        act = handle_term_event(
                            app,
                            next,
                            &mut size,
                            &manager,
                            &stream_tx,
                            &pull_tx,
                            &load_tx,
                        )
                        .await?;
                    }
                    act
                }
                None => LoopAction::Quit,
            },
            maybe_ev = stream_rx.recv() => {
                if let Some(ev) = maybe_ev { handle_stream(app, ev); }
                LoopAction::Continue
            }
            maybe_ev = pull_rx.recv() => {
                if let Some(ev) = maybe_ev { handle_pull(app, ev).await; }
                LoopAction::Continue
            }
            maybe_ev = load_rx.recv() => {
                if let Some(ev) = maybe_ev { handle_load(app, ev); }
                LoopAction::Continue
            }
            _ = signal_rx.recv() => {
                app.status = "cerrando por señal...".to_string();
                LoopAction::Quit
            }
            _ = status_timer(app.status_clear_at.as_ref().map(|(t, _)| *t)) => LoopAction::Continue,
            _ = anim_timer(app.loading.is_some()) => {
                if let Some(l) = &mut app.loading {
                    l.tick = l.tick.wrapping_add(1);
                }
                LoopAction::Continue
            }
        };

        if let LoopAction::Quit = action {
            break;
        }
    }

    Ok(())
}

async fn handle_term_event(
    app: &mut App,
    ev: TermEvent,
    size: &mut ratatui::layout::Size,
    manager: &Arc<Mutex<ModelManager>>,
    stream_tx: &mpsc::UnboundedSender<AgentEvent>,
    pull_tx: &mpsc::UnboundedSender<PullEvent>,
    load_tx: &mpsc::UnboundedSender<LoadEvent>,
) -> Result<LoopAction> {
    match ev {
        TermEvent::Key(key) => handle_key(app, key, manager, stream_tx, pull_tx, load_tx).await,
        TermEvent::Mouse(m) => Ok(handle_mouse(app, m, size.width, size.height)),
    }
}

fn refresh_resources(app: &mut App) {
    app.ram_free = resources::available_ram_mb();
    app.models_ram = resources::models_ram_mb();
    app.vram = resources::gpu_vram_mb();
}

async fn handle_key(
    app: &mut App,
    key: KeyEvent,
    manager: &Arc<Mutex<ModelManager>>,
    stream_tx: &mpsc::UnboundedSender<AgentEvent>,
    pull_tx: &mpsc::UnboundedSender<PullEvent>,
    load_tx: &mpsc::UnboundedSender<LoadEvent>,
) -> Result<LoopAction> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return Ok(if key.code == KeyCode::Char('c') {
            LoopAction::Quit
        } else {
            LoopAction::Continue
        });
    }

    let code = key.code;

    // Cualquier tecla distinta de Esc descarta la confirmación de cancelar.
    if app.cancel_pending && code != KeyCode::Esc {
        app.cancel_pending = false;
        app.status.clear();
    }

    match app.mode {
        InputMode::Chat => match code {
            KeyCode::Up => {
                app.chat_scroll = app.chat_scroll.saturating_add(1).min(app.chat_max_scroll);
            }
            KeyCode::Down => app.chat_scroll = app.chat_scroll.saturating_sub(1),
            KeyCode::PageUp => {
                app.chat_scroll = app.chat_scroll.saturating_add(10).min(app.chat_max_scroll);
            }
            KeyCode::PageDown => app.chat_scroll = app.chat_scroll.saturating_sub(10),
            KeyCode::End => app.chat_scroll = 0,
            KeyCode::Esc => {
                match esc_action(app.streaming, app.cancel_pending, app.input.is_empty()) {
                    EscAction::Cancel => cancel_generation(app),
                    EscAction::Ask => {
                        app.cancel_pending = true;
                        app.status =
                            "¿Cancelar la generación? Esc de nuevo para cancelar".to_string();
                    }
                    EscAction::ClearInput => app.input.clear(),
                    EscAction::Nothing => {}
                }
            }
            KeyCode::Char(c) => {
                app.input.push(c);
                app.input_scroll = 0;
            }
            KeyCode::Backspace => {
                app.input.pop();
                app.input_scroll = 0;
            }
            KeyCode::Enter => {
                if app.streaming {
                    app.status = "espera a que termine la respuesta".to_string();
                } else {
                    let text = std::mem::take(&mut app.input);
                    app.input_scroll = 0;
                    app.chat_scroll = 0;
                    if let Some(cmd) = text.strip_prefix('/') {
                        let action = handle_slash(app, cmd, manager, pull_tx).await?;
                        if let LoopAction::Quit = action {
                            return Ok(LoopAction::Quit);
                        }
                    } else if !text.is_empty() {
                        start_chat(app, text, manager, stream_tx).await?;
                    }
                }
            }
            _ => {}
        },
        InputMode::PickBackend => {
            let n = app.runtimes.len();
            match code {
                KeyCode::Up => app.picker_index = app.picker_index.saturating_sub(1),
                KeyCode::Down => {
                    if app.picker_index + 1 < n {
                        app.picker_index += 1;
                    }
                }
                KeyCode::Enter => {
                    if let Some(k) = app.runtimes.get(app.picker_index).copied() {
                        app.backend_filter = Some(k);
                        app.status = format!("Backend: {}", k.label());
                    }
                    app.mode = InputMode::PickModel;
                    app.picker_index = 0;
                }
                KeyCode::Char('/') => {
                    app.mode = InputMode::Chat;
                    app.input.clear();
                    app.input.push('/');
                }
                KeyCode::Esc => app.mode = InputMode::Chat,
                _ => {}
            }
        }
        InputMode::PickModel => match code {
            KeyCode::Up => app.picker_index = app.picker_index.saturating_sub(1),
            KeyCode::Down => {
                let n = app.visible_models().len();
                if app.picker_index + 1 < n {
                    app.picker_index += 1;
                }
            }
            KeyCode::Enter => {
                if let Some(m) = app.visible_models().get(app.picker_index).copied().cloned() {
                    app.selected_model = Some(m.clone());
                    app.context_window = m.default_context; // default hasta aceptar el picker de contexto
                    app.open_context_picker();
                }
            }
            KeyCode::Char('/') => {
                app.mode = InputMode::Chat;
                app.input.clear();
                app.input.push('/');
            }
            KeyCode::Esc => app.mode = InputMode::Chat,
            _ => {}
        },
        InputMode::PickContext => match code {
            KeyCode::Up => app.picker_index = app.picker_index.saturating_sub(1),
            KeyCode::Down => {
                let n = app.ctx_options.len();
                if app.picker_index + 1 < n {
                    app.picker_index += 1;
                }
            }
            KeyCode::Enter => {
                accept_context(app, manager, load_tx);
                app.mode = InputMode::Chat;
            }
            KeyCode::Esc => {
                // Esc = aceptar "auto" (contexto nativo).
                app.picker_index = 0;
                accept_context(app, manager, load_tx);
                app.mode = InputMode::Chat;
            }
            KeyCode::Char('/') => {
                app.mode = InputMode::Chat;
                app.input.clear();
                app.input.push('/');
            }
            _ => {}
        },
        InputMode::PullModel => match code {
            KeyCode::Char(c) => app.input.push(c),
            KeyCode::Backspace => {
                app.input.pop();
            }
            KeyCode::Enter => {
                let name = std::mem::take(&mut app.input);
                if !name.is_empty() {
                    app.pull_output.clear();
                    app.pull_output.push(format!("Descargando {name}..."));
                    start_pull(name, pull_tx.clone());
                }
            }
            KeyCode::Esc => {
                app.mode = InputMode::Chat;
                app.input.clear();
            }
            _ => {}
        },
        InputMode::Help => {
            if matches!(
                code,
                KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') | KeyCode::Char('h')
            ) {
                app.mode = InputMode::Chat;
            }
        }
        InputMode::ToolConfirm => match code {
            KeyCode::Enter => respond_permission(app, Decision::Once),
            KeyCode::Char('a') => respond_permission(app, Decision::Always),
            KeyCode::Esc => respond_permission(app, Decision::Deny),
            _ => {}
        },
        InputMode::ToolPicker => {
            let n = tools::registry().len();
            match code {
                KeyCode::Up => app.picker_index = app.picker_index.saturating_sub(1),
                KeyCode::Down => {
                    if app.picker_index + 1 < n {
                        app.picker_index += 1;
                    }
                }
                KeyCode::Enter | KeyCode::Char(' ') => toggle_tool(app),
                KeyCode::Char('/') => {
                    app.mode = InputMode::Chat;
                    app.input.clear();
                    app.input.push('/');
                }
                KeyCode::Esc => app.mode = InputMode::Chat,
                _ => {}
            }
        }
        InputMode::ContextLimit => context_limit_key(app, code),
        InputMode::DirBrowser => {
            let n = app.browser_entries.len();
            match code {
                KeyCode::Up => {
                    if app.browser_index > 0 {
                        app.browser_index -= 1;
                    }
                }
                KeyCode::Down => {
                    if app.browser_index + 1 < n {
                        app.browser_index += 1;
                    }
                }
                KeyCode::Backspace => {
                    if let Some(p) = app.browser_path.parent() {
                        app.browser_path = p.to_path_buf();
                        app.browser_load();
                    }
                }
                KeyCode::Enter => {
                    let target = app.browser_entries.get(app.browser_index).cloned();
                    match target {
                        Some(BrowserEntry::Parent(p)) | Some(BrowserEntry::Dir { path: p, .. }) => {
                            app.browser_path = p;
                            app.browser_load();
                        }
                        Some(BrowserEntry::Gguf { path, .. }) => {
                            if let Some(parent) = path.parent() {
                                let dir = parent.to_string_lossy().to_string();
                                set_models_dir(app, dir).await;
                            }
                        }
                        None => {}
                    }
                }
                KeyCode::Char(' ') => {
                    let dir = app.browser_path.to_string_lossy().to_string();
                    set_models_dir(app, dir).await;
                }
                KeyCode::Char('h') => jump_dir(app, dirs::home_dir()),
                KeyCode::Char('d') => jump_dir(app, dirs::download_dir()),
                KeyCode::Char('m') => jump_dir(app, dirs::home_dir().map(|h| h.join("models"))),
                KeyCode::Char('l') => {
                    jump_dir(app, dirs::home_dir().map(|h| h.join("llama.cpp/models")))
                }
                KeyCode::Char('o') => {
                    jump_dir(app, dirs::home_dir().map(|h| h.join(".ollama/models")))
                }
                KeyCode::Esc => app.mode = InputMode::Chat,
                _ => {}
            }
        }
    }
    Ok(LoopAction::Continue)
}

/// Rueda del ratón: sobre el input mueve su vista; sobre el chat, la del chat.
fn handle_mouse(app: &mut App, m: MouseEvent, width: u16, height: u16) -> LoopAction {
    if app.mode != InputMode::Chat {
        return LoopAction::Continue;
    }
    // La rueda sobre el input solo lo desplaza si de verdad hay texto oculto;
    // si no, cae al chat. Antes, con el cursor sobre la caja del input, los
    // giros se perdían (el input no tenía nada que mover) y el chat se veía
    // "atorado" hasta mover el cursor.
    let input_total = input_content_rows(app, width);
    let input_visible = input_total.clamp(1, 4);
    let over_input =
        input_total > input_visible && m.row >= height.saturating_sub(input_visible + 2);

    match m.kind {
        MouseEventKind::ScrollUp => {
            if over_input {
                app.input_scroll = app.input_scroll.saturating_add(1).min(app.input_max_scroll);
            } else {
                app.chat_scroll = app.chat_scroll.saturating_add(3).min(app.chat_max_scroll);
            }
        }
        MouseEventKind::ScrollDown => {
            if over_input {
                app.input_scroll = app.input_scroll.saturating_sub(1);
            } else {
                app.chat_scroll = app.chat_scroll.saturating_sub(3);
            }
        }
        _ => {}
    }
    LoopAction::Continue
}

/// Añade `text` a `out` partiendo por `\n`; el prefijo va solo en la 1.ª línea.
fn push_multiline(out: &mut Vec<Line<'static>>, prefix: &str, text: &str, style: Style) {
    let mut parts = text.split('\n');
    if let Some(first) = parts.next() {
        out.push(Line::from(Span::styled(format!("{prefix}{first}"), style)));
    }
    for rest in parts {
        out.push(Line::from(Span::styled(rest.to_string(), style)));
    }
}

/// Filas que se saltan desde arriba para mostrar el final, con `from_bottom`
/// filas de margen inferior (0 = pegado al final).
fn scroll_top(total: u16, visible: u16, from_bottom: u16) -> u16 {
    let max = total.saturating_sub(visible);
    max - from_bottom.min(max)
}

/// Acota un scroll "desde el final" al máximo real de líneas desplazables.
/// Sin esto, subir de más deja el valor por encima del máximo y bajar exige
/// recorrer toda esa zona muerta antes de que la vista se mueva.
fn clamp_scroll(scroll: u16, total: u16, visible: u16) -> u16 {
    scroll.min(total.saturating_sub(visible))
}

/// Fondo de los mensajes del usuario: azul oscuro fijo (no depende del tema
/// del terminal, que puede mapear `Color::Blue` a un azul claro).
const USER_BG: Color = Color::Rgb(30, 58, 138);
/// Sombreado de los mensajes del usuario: azul oscuro, texto blanco en
/// negrita para que resalte sobre el fondo.
const USER_STYLE: Style = Style::new()
    .fg(Color::White)
    .bg(USER_BG)
    .add_modifier(Modifier::BOLD);
/// Sombreado de los mensajes del asistente: gris oscuro.
const ASSISTANT_STYLE: Style = Style::new().fg(Color::White).bg(Color::DarkGray);
/// Razonamiento del asistente: atenuado, sin fondo.
const THINKING_STYLE: Style = Style::new().fg(Color::DarkGray);
/// Mensajes de sistema (no suelen aparecer): atenuados, sin fondo.
const SYSTEM_STYLE: Style = Style::new().fg(Color::DarkGray);
/// Llamadas a herramientas: ámbar oscuro, distinto de usuario/asistente.
const TOOL_STYLE: Style = Style::new().fg(Color::White).bg(Color::Rgb(64, 52, 10));
/// Resultados de herramienta: gris apagado sobre fondo más oscuro.
const TOOL_RESULT_STYLE: Style = Style::new().fg(Color::Gray).bg(Color::Rgb(30, 30, 30));

/// Estilos de markdown para los mensajes del asistente.
const MD_STYLES: MdStyles = MdStyles {
    heading: Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
    bold: Style::new().add_modifier(Modifier::BOLD),
    italic: Style::new().add_modifier(Modifier::ITALIC),
    strikethrough: Style::new().add_modifier(Modifier::CROSSED_OUT),
    inline_code: Style::new().fg(Color::Yellow),
    link: Style::new()
        .fg(Color::Cyan)
        .add_modifier(Modifier::UNDERLINED),
    code_block: Style::new().bg(Color::Black),
    quote: Style::new().fg(Color::Gray),
    dim: Style::new().fg(Color::Gray),
};

/// ¿El estilo pinta fondo propio? (`Style::reset()` usa `Color::Reset`.)
fn has_bg(style: Style) -> bool {
    matches!(style.bg, Some(c) if c != Color::Reset)
}

/// Ancho en columnas de un texto suelto.
fn text_width(s: &str) -> usize {
    Line::raw(s).width()
}

/// Trozo más largo de `s` que cabe en `max_w` columnas (corte en frontera de
/// char); `s.len()` si cabe entero.
fn widest_prefix(s: &str, max_w: u16) -> usize {
    let mut width = 0usize;
    for (i, ch) in s.char_indices() {
        let w = text_width(&ch.to_string());
        if width + w > max_w as usize {
            return i;
        }
        width += w;
    }
    s.len()
}

/// Inserta saltos dentro de las palabras más anchas que `max_w` (p. ej. URLs),
/// para que el word-wrap de ratatui nunca recorte contenido al ancho del chat.
/// El resto del texto (espacios, `\n`, palabras cortas) no se toca.
pub(crate) fn hard_break_long_words(text: &str, max_w: u16) -> String {
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    let flush = |out: &mut String, word: &mut String| {
        while text_width(word) > max_w as usize {
            let cut = widest_prefix(word, max_w);
            if cut == 0 {
                break;
            }
            out.push_str(&word[..cut]);
            out.push('\n');
            word.drain(..cut);
        }
        out.push_str(word);
        word.clear();
    };
    for ch in text.chars() {
        if ch.is_whitespace() {
            flush(&mut out, &mut word);
            out.push(ch);
        } else {
            word.push(ch);
        }
    }
    flush(&mut out, &mut word);
    out
}

/// Extrae una fila del buffer como spans, uniendo celdas del mismo estilo.
/// Devuelve `(spans, ancho)`; el ancho llega hasta la última celda con fondo.
fn row_spans(buf: &Buffer, y: u16, width: u16) -> (Vec<Span<'static>>, u16) {
    let Some(last) = (0..width).rev().find(|&x| has_bg(buf[(x, y)].style())) else {
        return (Vec::new(), 0);
    };
    let mut spans: Vec<Span<'static>> = Vec::new();
    for x in 0..=last {
        let cell = &buf[(x, y)];
        // Celda de continuación de un glifo ancho: no ocupa columna propia.
        if cell.symbol() == " " && !has_bg(cell.style()) {
            continue;
        }
        let style = cell.style();
        match spans.last_mut() {
            Some(span) if span.style == style => {
                span.content.to_mut().push_str(cell.symbol());
            }
            _ => spans.push(Span::styled(cell.symbol().to_string(), style)),
        }
    }
    // `last` es la columna donde empieza el último glifo: su ancho completo
    // (2 en glifos anchos) marca el final visual de la fila.
    let last_w = text_width(buf[(last, y)].symbol()) as u16;
    (spans, last + last_w)
}

/// Parte `text` al ancho interior del chat y devuelve líneas sombreadas de
/// borde a borde (cada fila se rellena hasta `inner_w` con `style`). Camino de
/// texto plano (mensajes del usuario); el asistente usa `markdown::render_blocks`
/// + `shade_lines`.
fn shaded_lines(text: &str, style: Style, inner_w: u16) -> Vec<Line<'static>> {
    if text.is_empty() || inner_w == 0 {
        return Vec::new();
    }
    let text = hard_break_long_words(text, inner_w);
    let line = Line::from(text).style(style);
    shade_lines(vec![line], style, inner_w)
}

/// Dibuja `lines` (spans ya estilados) sobre un `Buffer` oculto para reutilizar
/// el word-wrap de ratatui (correcto con caracteres anchos y emojis) y devuelve
/// filas sombreadas de borde a borde: cada fila se rellena hasta `inner_w` con
/// `fill`. Núcleo compartido por el texto plano y el markdown.
fn shade_lines(lines: Vec<Line<'static>>, fill: Style, inner_w: u16) -> Vec<Line<'static>> {
    if lines.is_empty() || inner_w == 0 {
        return Vec::new();
    }

    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    let height = p.line_count(inner_w) as u16;
    if height == 0 {
        return Vec::new();
    }
    let mut buf = Buffer::empty(Rect::new(0, 0, inner_w, height));
    p.render(buf.area, &mut buf);

    (0..height)
        .map(|y| {
            let (mut spans, w) = row_spans(&buf, y, inner_w);
            let fill_w = inner_w.saturating_sub(w);
            if fill_w > 0 {
                spans.push(Span::styled(" ".repeat(fill_w as usize), fill));
            }
            Line::from(spans)
        })
        .collect()
}

/// Envuelve texto plano en líneas de ≤ `inner_w`, conservando los saltos
/// explícitos (`\n`) y partiendo las palabras más anchas que el chat (URLs).
/// No pinta fondo: se usa para el razonamiento (thinking) y el aviso de "sin
/// mensajes", que el `Paragraph` final del chat ya no re-envuelve.
fn wrap_plain_text(text: &str, style: Style, inner_w: u16) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    for raw in text.split('\n') {
        if raw.is_empty() {
            out.push(Line::default());
            continue;
        }
        let broken = hard_break_long_words(raw, inner_w);
        // Los `\n` que inserta `hard_break_long_words` son saltos forzados.
        for forced in broken.split('\n') {
            let mut cur = String::new();
            for word in forced.split(' ') {
                if word.is_empty() {
                    continue;
                }
                let w = text_width(word);
                if cur.is_empty() {
                    cur.push_str(word);
                } else if text_width(&cur) + 1 + w <= inner_w as usize {
                    cur.push(' ');
                    cur.push_str(word);
                } else {
                    out.push(Line::from(Span::styled(std::mem::take(&mut cur), style)));
                    cur.push_str(word);
                }
            }
            if !cur.is_empty() {
                out.push(Line::from(Span::styled(cur, style)));
            }
        }
    }
    out
}

/// Re-envuelve las líneas transparentes más anchas que `inner_w` (thinking),
/// conservando su estilo. El `Paragraph` final ya no hace wrap, así que todo lo
/// que no esté sombreado (que sí va pre-envuelto a ancho completo) debe
/// envolverse aquí para no truncarse.
fn wrap_transparent_lines(lines: &mut Vec<Line<'static>>, inner_w: u16) {
    if inner_w == 0 {
        return;
    }
    let mut out: Vec<Line<'static>> = Vec::new();
    for line in lines.drain(..) {
        if line.width() <= inner_w as usize {
            out.push(line);
            continue;
        }
        let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
        let style = line.spans.first().map(|s| s.style).unwrap_or_default();
        out.extend(wrap_plain_text(&text, style, inner_w));
    }
    *lines = out;
}

/// Resultado de herramienta para el chat: primeras 8 líneas con prefijo
/// `↳` y contador del resto (el texto completo ya vive en el historial).
fn tool_result_display(content: &str) -> String {
    const MAX: usize = 8;
    let mut lines = content.lines();
    let mut out = String::new();
    if let Some(first) = lines.next() {
        out.push_str(&format!("↳ {first}"));
    }
    let rest: Vec<&str> = lines.collect();
    for l in rest.iter().take(MAX - 1) {
        out.push_str(&format!("\n  {l}"));
    }
    if rest.len() > MAX - 1 {
        out.push_str(&format!("\n  … (+{} líneas)", rest.len() - (MAX - 1)));
    }
    out
}

/// Construye las líneas del chat. Cada mensaje va sombreado según su rol
/// (usuario azul, asistente gris) y ocupando el ancho completo del chat; entre
/// mensajes consecutivos se deja una línea en blanco. El razonamiento
/// (`thinking`) va atenuado y pegado a la respuesta de su mensaje.
fn build_chat_lines(app: &App, inner_w: u16) -> Vec<Line<'static>> {
    let mut blocks: Vec<Vec<Line<'static>>> = Vec::new();

    for m in &app.history {
        let mut block = Vec::new();
        if let Some(th) = &m.thinking
            && !th.is_empty()
        {
            push_multiline(&mut block, "  ✦ pensando: ", th, THINKING_STYLE);
            wrap_transparent_lines(&mut block, inner_w);
        }
        let style = match m.role {
            Role::User => USER_STYLE,
            Role::Assistant => ASSISTANT_STYLE,
            Role::System => SYSTEM_STYLE,
            Role::Tool => TOOL_RESULT_STYLE,
        };
        if m.role == Role::Assistant {
            if !m.content.is_empty() {
                for rb in render_blocks(&m.content, style, &MD_STYLES, inner_w) {
                    block.extend(shade_lines(rb.lines, rb.fill, inner_w));
                }
            }
            // Llamadas a herramientas del turno: bloque ámbar por llamada.
            if let Some(calls) = &m.tool_calls {
                for c in calls {
                    let args =
                        serde_json::to_string(&c.arguments).unwrap_or_else(|_| "{}".to_string());
                    block.extend(shaded_lines(
                        &format!("🔧 {}({args})", c.name),
                        TOOL_STYLE,
                        inner_w,
                    ));
                }
            }
        } else if m.role == Role::Tool {
            block.extend(shaded_lines(
                &tool_result_display(&m.content),
                TOOL_RESULT_STYLE,
                inner_w,
            ));
        } else {
            block.extend(shaded_lines(&m.content, style, inner_w));
        }
        if !block.is_empty() {
            blocks.push(block);
        }
    }

    // Respuesta (y razonamiento) en streaming.
    let mut current = Vec::new();
    if !app.current_thinking.is_empty() {
        push_multiline(
            &mut current,
            "  ✦ pensando: ",
            &app.current_thinking,
            THINKING_STYLE,
        );
        wrap_transparent_lines(&mut current, inner_w);
    }
    for rb in render_blocks(&app.current_response, ASSISTANT_STYLE, &MD_STYLES, inner_w) {
        current.extend(shade_lines(rb.lines, rb.fill, inner_w));
    }
    if !current.is_empty() {
        blocks.push(current);
    }

    let mut lines: Vec<Line<'static>> = Vec::new();
    for (i, block) in blocks.into_iter().enumerate() {
        if i > 0 {
            lines.push(Line::default());
        }
        lines.extend(block);
    }
    if lines.is_empty() {
        let mut placeholder = vec![Line::from(
            "(sin mensajes — escribe algo, o /help para ver comandos)",
        )];
        wrap_transparent_lines(&mut placeholder, inner_w);
        lines.extend(placeholder);
    }
    lines
}

/// Filas de contenido que ocupa el input para un ancho de terminal dado.
fn input_content_rows(app: &App, width: u16) -> u16 {
    let mut lines = Vec::new();
    push_multiline(&mut lines, "", &app.input, Style::default());
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .line_count(width.saturating_sub(2)) as u16
}

fn jump_dir(app: &mut App, target: Option<PathBuf>) {
    match target {
        Some(p) if p.is_dir() => {
            app.browser_path = p;
            app.browser_load();
        }
        Some(p) => app.browser_error = Some(format!("no existe: {}", p.display())),
        None => {}
    }
}

#[derive(Debug, PartialEq)]
enum SlashAction {
    Quit,
    OpenModel,
    OpenBackend,
    Pull(Option<String>),
    Dir(Option<String>),
    ToggleThink,
    TogglePanel,
    /// `/tools` abre el picker; `/tools on|off` es el interruptor global.
    Tools(Option<String>),
    Unload,
    Ps,
    /// `/new` borra la conversación (el modelo cargado se conserva).
    New,
    Help,
    Unknown(String),
}

/// Clasifica un comando (con o sin `/` inicial) en una acción.
fn classify(input: &str) -> SlashAction {
    let (cmd, arg) = split_cmd(input);
    match cmd {
        "quit" | "q" => SlashAction::Quit,
        "model" | "m" => SlashAction::OpenModel,
        "backend" | "b" => SlashAction::OpenBackend,
        "pull" | "p" => SlashAction::Pull(arg),
        "dir" | "d" => SlashAction::Dir(arg),
        "think" | "t" => SlashAction::ToggleThink,
        "panel" => SlashAction::TogglePanel,
        "tools" => SlashAction::Tools(arg),
        "unload" | "u" => SlashAction::Unload,
        "ps" => SlashAction::Ps,
        "new" => SlashAction::New,
        "help" | "h" => SlashAction::Help,
        _ => SlashAction::Unknown(cmd.to_string()),
    }
}

async fn handle_slash(
    app: &mut App,
    cmd_input: &str,
    manager: &Arc<Mutex<ModelManager>>,
    pull_tx: &mpsc::UnboundedSender<PullEvent>,
) -> Result<LoopAction> {
    match classify(cmd_input) {
        SlashAction::Quit => return Ok(LoopAction::Quit),
        SlashAction::OpenModel => open_model_picker(app),
        SlashAction::OpenBackend => {
            app.mode = InputMode::PickBackend;
            app.picker_index = 0;
        }
        SlashAction::Pull(arg) => {
            if !manager.lock().await.ollama_available {
                app.status = "ollama no está disponible".to_string();
            } else {
                match arg {
                    Some(name) => {
                        app.pull_output.clear();
                        app.pull_output.push(format!("Descargando {name}..."));
                        start_pull(name, pull_tx.clone());
                    }
                    None => {
                        app.mode = InputMode::PullModel;
                        app.input.clear();
                    }
                }
            }
        }
        SlashAction::Dir(arg) => match arg {
            Some(path) => set_models_dir(app, path).await,
            None => app.open_browser(),
        },
        SlashAction::ToggleThink => {
            app.thinking_enabled = !app.thinking_enabled;
            app.status = format!(
                "thinking {}",
                if app.thinking_enabled { "ON" } else { "OFF" }
            );
        }
        SlashAction::TogglePanel => {
            app.show_panel = !app.show_panel;
            app.status = format!("panel {}", if app.show_panel { "ON" } else { "OFF" });
        }
        SlashAction::Tools(arg) => match arg.as_deref() {
            None => {
                app.mode = InputMode::ToolPicker;
                app.picker_index = 0;
            }
            Some("on") | Some("off") => {
                let on = arg.as_deref() == Some("on");
                app.config.tools.enabled = on;
                if let Err(e) = app.config.save() {
                    app.status = format!("no se pudo guardar config: {e}");
                } else {
                    app.status = format!("herramientas {}", if on { "ON" } else { "OFF" });
                }
            }
            Some(_) => {
                app.status = "uso: /tools (picker) · /tools on|off (global)".to_string();
            }
        },
        SlashAction::Unload => {
            if let Some(m) = app.selected_model.clone() {
                manager.lock().await.unload(&m).await;
                refresh_resources(app);
                app.status = format!("descargado de memoria: {}", m.name);
            } else {
                app.status = "no hay modelo seleccionado".to_string();
            }
        }
        SlashAction::Ps => {
            let models = manager.lock().await.ps().await;
            app.status = if models.is_empty() {
                "en memoria: (nada)".to_string()
            } else {
                format!("en memoria: {}", models.join(", "))
            };
        }
        SlashAction::New => {
            app.clear_conversation();
            app.status = "nueva sesión — contexto borrado".to_string();
        }
        SlashAction::Help => {
            app.mode = InputMode::Help;
        }
        SlashAction::Unknown(cmd) => {
            app.status = format!("comando desconocido: /{cmd} — usa /help");
        }
    }
    Ok(LoopAction::Continue)
}

fn split_cmd(input: &str) -> (&str, Option<String>) {
    let input = input.trim();
    // Acepta tanto "/dir ..." como "dir ..." (normaliza la barra inicial).
    let input = input.strip_prefix('/').unwrap_or(input);
    match input.split_once(|c: char| c.is_whitespace()) {
        Some((cmd, arg)) => (cmd, Some(arg.trim().to_string())),
        None => (input, None),
    }
}

/// Teclas del modal de contexto lleno. [c] borra la conversación (el modelo
/// cargado se conserva); [m] abre el picker de modelos conservando el
/// historial — sirve también para recargar el mismo modelo con más contexto.
fn context_limit_key(app: &mut App, code: KeyCode) {
    match code {
        KeyCode::Char('c') | KeyCode::Char('C') => {
            app.clear_conversation();
            app.mode = InputMode::Chat;
            app.status = "contexto borrado — escribe tu mensaje de nuevo".to_string();
        }
        KeyCode::Char('m') | KeyCode::Char('M') => {
            app.context_error = None;
            app.mode = InputMode::Chat;
            open_model_picker(app);
        }
        KeyCode::Esc => {
            app.context_error = None;
            app.mode = InputMode::Chat;
            app.status = "contexto lleno: usa c (borrar) o /model".to_string();
        }
        _ => {}
    }
}

/// Registra el grant de un "siempre" en la config (sin persistir).
fn remember_grant(cfg: &mut crate::config::ToolsConfig, request: &PermissionRequest) {
    if let Some(dir) = &request.grant_dir {
        let access = if request.write {
            GrantAccess::Write
        } else {
            GrantAccess::Read
        };
        let path = dir.to_string_lossy().to_string();
        if let Some(g) = cfg.dir_grants.iter_mut().find(|g| g.path == path) {
            g.access = g.access.merge(access);
        } else {
            cfg.dir_grants.push(DirGrant { path, access });
        }
    } else if !cfg.auto_allow.contains(&request.tool) {
        cfg.auto_allow.push(request.tool.clone());
    }
}

/// Responde al modal de permisos. "Siempre" persiste el grant: carpeta +
/// acceso (read/write independientes) para herramientas de filesystem, o
/// nombre de herramienta para el resto (web).
fn respond_permission(app: &mut App, decision: Decision) {
    let Some((request, reply)) = app.pending_permission.take() else {
        app.mode = InputMode::Chat;
        return;
    };
    if decision == Decision::Always {
        remember_grant(&mut app.config.tools, &request);
        if let Err(e) = app.config.save() {
            app.status = format!("no se pudo guardar config: {e}");
        }
    }
    let _ = reply.send(decision);
    app.mode = InputMode::Chat;
}

/// Alterna la herramienta seleccionada en el picker de `/tools` y persiste.
/// Desactivar no revoca grants: solo oculta el esquema al modelo.
fn toggle_tool(app: &mut App) {
    let reg = tools::registry();
    let Some(t) = reg.get(app.picker_index) else {
        return;
    };
    let name = t.name.to_string();
    if let Some(pos) = app.config.tools.disabled.iter().position(|d| *d == name) {
        app.config.tools.disabled.remove(pos);
        app.status = format!("herramienta {name} ON");
    } else {
        app.config.tools.disabled.push(name.clone());
        app.status = format!("herramienta {name} OFF");
    }
    if let Err(e) = app.config.save() {
        app.status = format!("no se pudo guardar config: {e}");
    }
}

fn open_model_picker(app: &mut App) {
    if app.backend_filter.is_none() && app.has_both_backends() {
        app.mode = InputMode::PickBackend;
        app.picker_index = 0;
    } else {
        app.mode = InputMode::PickModel;
        app.picker_index = 0;
    }
}

async fn set_models_dir(app: &mut App, path: String) {
    app.config.llamacpp.models_dir = path.clone();
    if let Err(e) = app.config.save() {
        app.status = format!("no se pudo guardar config: {e}");
        return;
    }
    app.refresh_models().await;
    app.backend_filter = Some(ProviderKind::LlamaCpp);
    let count = app
        .models
        .iter()
        .filter(|m| m.kind == ProviderKind::LlamaCpp)
        .count();
    app.status = format!("models_dir = {path} — {count} modelo(s) de llama.cpp");
    app.mode = InputMode::PickModel;
    app.picker_index = 0;
}

async fn start_chat(
    app: &mut App,
    text: String,
    manager: &Arc<Mutex<ModelManager>>,
    stream_tx: &mpsc::UnboundedSender<AgentEvent>,
) -> Result<()> {
    let model = match app.selected_model.clone() {
        Some(m) => m,
        None => {
            app.status = "Selecciona un modelo primero (/model)".to_string();
            return Ok(());
        }
    };

    let ctx = app.context_window.unwrap_or(DEFAULT_CTX);
    let base_url = match model.kind {
        ProviderKind::Ollama => {
            manager.lock().await.prepare_ollama(&model.name).await;
            "http://127.0.0.1:11434".to_string()
        }
        ProviderKind::LlamaCpp => {
            let mut mgr = manager.lock().await;
            match mgr.ensure_llamacpp(&model, ctx).await {
                Ok(port) => format!("http://127.0.0.1:{port}"),
                Err(e) => {
                    app.status = format!("⚠️ No se pudo cargar el modelo: {e}");
                    return Ok(());
                }
            }
        }
    };
    // La VRAM/RAM cambia al cargar el modelo (llama.cpp espera a /health 200).
    refresh_resources(app);

    app.history.push(ChatMessage::new(Role::User, text));
    app.current_response.clear();
    app.current_thinking.clear();
    app.streaming = true;

    let messages = {
        let mut m = vec![ChatMessage::new(
            Role::System,
            "Eres un asistente útil ejecutándose de forma local en la máquina del usuario.",
        )];
        m.extend(app.history.clone());
        m
    };

    // llama.cpp no reporta capabilities: el toggle /think se aplica siempre.
    let think = if model.kind == ProviderKind::LlamaCpp || model.supports_thinking {
        Some(app.thinking_enabled)
    } else {
        None
    };

    // Tools solo si están activadas y el modelo las soporta (Ollama:
    // capability `tools`; llama.cpp: plantilla Jinja del GGUF con tools).
    let tools = if app.config.tools.enabled && model.supports_tools {
        tools::specs(&app.config.tools)
    } else {
        Vec::new()
    };

    let req = ChatRequest {
        model: model.name.clone(),
        messages,
        context_window: Some(ctx),
        keep_alive: Some(app.config.models.keep_alive.clone()),
        think,
        tools,
    };

    let provider: Box<dyn Provider> = match model.kind {
        ProviderKind::Ollama => Box::new(OllamaProvider::new(base_url)),
        ProviderKind::LlamaCpp => Box::new(LlamaCppProvider::new(base_url)),
    };

    let tx = stream_tx.clone();
    let max_turns = app.config.tools.max_turns;
    let result_max_chars = app.config.tools.result_max_chars;
    app.stream_task = Some(tokio::spawn(async move {
        agent::run(provider, req, max_turns, result_max_chars, tx).await;
    }));

    Ok(())
}

/// Resuelve la opción elegida en `PickContext` y dispara la precarga.
/// El contexto queda fijado para el modelo cargado: no se puede cambiar
/// a media conversación.
fn accept_context(
    app: &mut App,
    manager: &Arc<Mutex<ModelManager>>,
    load_tx: &mpsc::UnboundedSender<LoadEvent>,
) {
    let chosen = app.ctx_options.get(app.picker_index).and_then(|o| o.value);
    let ctx = chosen.unwrap_or_else(|| {
        app.selected_model
            .as_ref()
            .and_then(|m| m.default_context)
            .unwrap_or(DEFAULT_CTX)
    });
    app.context_window = Some(ctx);

    if let Some(m) = app.selected_model.clone() {
        if app.config.models.warmup_on_switch {
            app.status = format!("cargando {}...", m.name);
            app.loading = Some(Loading {
                name: m.name.clone(),
                tick: 0,
            });
            spawn_preload(manager.clone(), &m, ctx, load_tx.clone());
        } else {
            app.status = format!("Modelo: {}", m.name);
        }
    }
}

/// Lanza la precarga del modelo en background (no bloquea el bucle de la TUI).
fn spawn_preload(
    manager: Arc<Mutex<ModelManager>>,
    model: &ModelInfo,
    ctx: usize,
    tx: mpsc::UnboundedSender<LoadEvent>,
) {
    let model = model.clone();
    tokio::spawn(async move {
        let res = {
            let mut g = manager.lock().await;
            match model.kind {
                ProviderKind::Ollama => g.preload_ollama(&model.name, ctx).await,
                ProviderKind::LlamaCpp => g.ensure_llamacpp(&model, ctx).await.map(|_| ()),
            }
        };
        let ev = match res {
            Ok(()) => LoadEvent::Loaded(model.name),
            Err(e) => LoadEvent::Failed(model.name, e.to_string()),
        };
        let _ = tx.send(ev);
    });
}

/// Actualiza el estado tras terminar una precarga en background.
fn handle_load(app: &mut App, ev: LoadEvent) {
    // La VRAM/RAM cambia al cargar el modelo (llama.cpp espera a /health 200).
    refresh_resources(app);
    let (name, msg) = match ev {
        LoadEvent::Loaded(name) => {
            let msg = format!("Modelo: {name} (cargado)");
            (name, msg)
        }
        LoadEvent::Failed(name, e) => {
            let msg = format!("⚠️ No se pudo cargar {name}: {e}");
            (name, msg)
        }
    };
    // Solo apaga la animación si el evento es de la carga en curso: uno
    // retrasado de un modelo anterior no debe cortar la del modelo nuevo.
    if app.loading.as_ref().is_some_and(|l| l.name == name) {
        app.loading = None;
    }
    app.status = msg;
}

fn start_pull(name: String, tx: mpsc::UnboundedSender<PullEvent>) {
    tokio::spawn(async move {
        let Some(ollama) = crate::server::which("ollama") else {
            let _ = tx.send(PullEvent::Error(
                "no se encontró `ollama` en PATH ni en las ubicaciones conocidas".to_string(),
            ));
            return;
        };
        let mut cmd = tokio::process::Command::new(ollama);
        cmd.arg("pull")
            .arg(&name)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = tx.send(PullEvent::Error(e.to_string()));
                return;
            }
        };

        if let Some(stdout) = child.stdout.take() {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let msg = parse_pull_line(&line).unwrap_or(line);
                if tx.send(PullEvent::Line(msg)).is_err() {
                    break;
                }
            }
        }
        if let Some(stderr) = child.stderr.take() {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx.send(PullEvent::Line(format!("err: {line}"))).is_err() {
                    break;
                }
            }
        }

        match child.wait().await {
            Ok(s) if s.success() => {
                let _ = tx.send(PullEvent::Done);
            }
            Ok(s) => {
                let _ = tx.send(PullEvent::Error(format!("ollama pull salió con {s}")));
            }
            Err(e) => {
                let _ = tx.send(PullEvent::Error(e.to_string()));
            }
        }
    });
}

fn parse_pull_line(line: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    v.get("status")
        .and_then(|s| s.as_str())
        .map(|s| s.to_string())
}

fn error_hint(e: &str) -> &'static str {
    let low = e.to_lowercase();
    if low.contains("connect")
        || low.contains("reset")
        || low.contains("refused")
        || low.contains("closed")
        || low.contains("eof")
        || low.contains("broken pipe")
    {
        "\n\n(pista: el modelo pudo no cargar por falta de VRAM/RAM. Cierra apps que usen GPU, usa un modelo más chico o baja el contexto.)"
    } else {
        ""
    }
}

/// Acción decidida al pulsar Esc en modo Chat.
#[derive(Debug, PartialEq, Eq)]
enum EscAction {
    /// Segunda Esc: cancelar la generación en curso.
    Cancel,
    /// Primera Esc durante la generación: pedir confirmación.
    Ask,
    /// Sin generación y con input: limpiar el input.
    ClearInput,
    /// Sin generación y sin input: no hacer nada.
    Nothing,
}

fn esc_action(streaming: bool, cancel_pending: bool, input_empty: bool) -> EscAction {
    if cancel_pending {
        EscAction::Cancel
    } else if streaming {
        EscAction::Ask
    } else if !input_empty {
        EscAction::ClearInput
    } else {
        EscAction::Nothing
    }
}

/// Aborta la generación en curso y conserva el texto parcial con `(cancelado)`.
fn cancel_generation(app: &mut App) {
    if let Some(task) = app.stream_task.take() {
        task.abort();
    }
    // Si había un permiso pendiente, su oneshot cae y el agent termina.
    app.pending_permission = None;
    if app.mode == InputMode::ToolConfirm {
        app.mode = InputMode::Chat;
    }
    let partial = std::mem::take(&mut app.current_response);
    let think = std::mem::take(&mut app.current_thinking);
    let think = (!think.is_empty()).then_some(think);
    if !partial.is_empty() || think.is_some() {
        app.history.push(ChatMessage {
            thinking: think,
            ..ChatMessage::new(Role::Assistant, format!("{partial}\n\n(cancelado)"))
        });
    }
    app.streaming = false;
    app.cancel_pending = false;
    let msg = "generación cancelada".to_string();
    app.status = msg.clone();
    app.status_clear_at = Some((tokio::time::Instant::now() + Duration::from_secs(2), msg));
}

/// Duerme hasta que venza el aviso transitorio (o nunca, si no hay aviso).
async fn status_timer(clear_at: Option<tokio::time::Instant>) {
    match clear_at {
        Some(deadline) => {
            let now = tokio::time::Instant::now();
            if deadline > now {
                tokio::time::sleep(deadline - now).await;
            }
        }
        None => std::future::pending::<()>().await,
    }
}

/// Despierta el bucle cada ~100 ms mientras hay una precarga en curso
/// (para animar la barra de estado); sin carga, nunca despierta.
async fn anim_timer(active: bool) {
    if active {
        tokio::time::sleep(Duration::from_millis(100)).await;
    } else {
        std::future::pending::<()>().await;
    }
}

fn handle_stream(app: &mut App, ev: AgentEvent) {
    match ev {
        AgentEvent::Delta(d) => {
            if app.streaming {
                app.current_response.push_str(&d);
            }
        }
        AgentEvent::Thinking(t) => {
            if app.streaming {
                app.current_thinking.push_str(&t);
            }
        }
        AgentEvent::Stats(s) => {
            app.last_stats = Some(s);
        }
        AgentEvent::NewMessages(msgs) => {
            // Turno intermedio cerrado (assistant con tool_calls o resultado
            // de herramienta): el agent ya incluye el texto acumulado, así
            // que se descarta el streaming en curso para no duplicarlo.
            app.current_response.clear();
            app.current_thinking.clear();
            app.history.extend(msgs);
        }
        AgentEvent::ToolStart(summary) => {
            app.status = format!("🔧 {summary}");
        }
        AgentEvent::AskPermission { request, reply } => {
            // Auto-aprobado si un grant de carpeta cubre la ruta (o la
            // herramienta sin fs tiene permiso "siempre" por nombre).
            let covered = match &request.target {
                Some(target) => perms::covered(&app.config.tools.dir_grants, target, request.write),
                None => app.config.tools.auto_allow.contains(&request.tool),
            };
            if covered {
                let _ = reply.send(Decision::Once);
            } else {
                app.pending_permission = Some((request, reply));
                app.mode = InputMode::ToolConfirm;
            }
        }
        AgentEvent::Done => {
            let resp = std::mem::take(&mut app.current_response);
            let think = std::mem::take(&mut app.current_thinking);
            let think = (!think.is_empty()).then_some(think);
            if !resp.is_empty() || think.is_some() {
                app.history.push(ChatMessage {
                    thinking: think,
                    ..ChatMessage::new(Role::Assistant, resp)
                });
            }
            app.streaming = false;
            if app.cancel_pending {
                app.status.clear();
            }
            app.cancel_pending = false;
            app.ram_free = resources::available_ram_mb();
            app.models_ram = resources::models_ram_mb();
        }
        AgentEvent::ContextLimit(detail) => {
            // El texto parcial ya generado es contenido válido del modelo: se
            // conserva como respuesta (sin el error). El rechazo en sí NO
            // entra al historial: contaminaría el siguiente request.
            let partial = std::mem::take(&mut app.current_response);
            let think = std::mem::take(&mut app.current_thinking);
            let think = (!think.is_empty()).then_some(think);
            if !partial.is_empty() || think.is_some() {
                app.history.push(ChatMessage {
                    thinking: think,
                    ..ChatMessage::new(Role::Assistant, partial)
                });
            }
            app.context_error = Some(detail);
            app.streaming = false;
            app.cancel_pending = false;
            app.mode = InputMode::ContextLimit;
        }
        AgentEvent::Error(e) => {
            let partial = std::mem::take(&mut app.current_response);
            let think = std::mem::take(&mut app.current_thinking);
            let think = (!think.is_empty()).then_some(think);
            let content = if partial.is_empty() {
                format!("⚠️ Error: {e}{}", error_hint(&e))
            } else {
                format!("{partial}\n\n⚠️ Error: {e}{}", error_hint(&e))
            };
            app.history.push(ChatMessage {
                thinking: think,
                ..ChatMessage::new(Role::Assistant, content)
            });
            app.status = format!("Error: {e}");
            app.streaming = false;
            app.cancel_pending = false;
        }
    }
}

async fn handle_pull(app: &mut App, ev: PullEvent) {
    match ev {
        PullEvent::Line(l) => {
            if app.pull_output.len() > 200 {
                app.pull_output.remove(0);
            }
            app.pull_output.push(l);
        }
        PullEvent::Done => {
            app.mode = InputMode::Chat;
            app.status = "pull terminado".to_string();
            app.refresh_models().await;
        }
        PullEvent::Error(e) => {
            app.mode = InputMode::Chat;
            app.status = format!("Error en pull: {e}");
        }
    }
}

fn mode_label(mode: InputMode) -> &'static str {
    match mode {
        InputMode::Chat => "chat",
        InputMode::PickBackend => "elegir entorno",
        InputMode::PickModel => "elegir modelo",
        InputMode::PickContext => "elegir contexto",
        InputMode::PullModel => "pull (descargar)",
        InputMode::DirBrowser => "elegir carpeta",
        InputMode::Help => "ayuda",
        InputMode::ToolConfirm => "permiso de herramienta",
        InputMode::ToolPicker => "herramientas",
        InputMode::ContextLimit => "contexto lleno",
    }
}

fn centered_rect(px: u16, py: u16, r: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - py) / 2),
            Constraint::Percentage(py),
            Constraint::Percentage((100 - py) / 2),
        ])
        .split(r);
    let horizontal = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - px) / 2),
            Constraint::Percentage(px),
            Constraint::Percentage((100 - px) / 2),
        ])
        .split(vertical[1]);
    horizontal[1]
}

fn draw(f: &mut Frame, app: &mut App) {
    // Input: se construye antes del layout para que la caja crezca de 1 a 4 filas.
    let mut input_lines: Vec<Line> = Vec::new();
    push_multiline(&mut input_lines, "", &app.input, Style::default());
    let input_w = f.area().width.saturating_sub(2);
    let input_p = Paragraph::new(input_lines).wrap(Wrap { trim: false });
    let input_total = input_p.line_count(input_w) as u16;
    let input_visible = input_total.clamp(1, 4);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(0),
            Constraint::Length(1),
            Constraint::Length(input_visible + 2),
        ])
        .split(f.area());

    // Panel lateral derecho: Info arriba y Specs abajo (`/panel` lo oculta).
    // En terminales estrechos se oculta para no dejar el chat sin sitio.
    const PANEL_W: u16 = 30;
    let panel_visible = app.show_panel && f.area().width >= PANEL_W + 20;
    let (body, panel) = if panel_visible {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(0), Constraint::Length(PANEL_W)])
            .split(chunks[1]);
        (cols[0], Some(cols[1]))
    } else {
        (chunks[1], None)
    };

    let model = app
        .selected_model
        .as_ref()
        .map(|m| m.name.clone())
        .unwrap_or_else(|| "(ninguno)".to_string());
    let ctx = app
        .context_window
        .map(|c| c.to_string())
        .unwrap_or_else(|| "auto".to_string());
    let think = if app.thinking_enabled { "on" } else { "off" };

    let header = Block::default()
        .title(format!(
            " smallm — modelo: {model} | ctx: {ctx} | think: {think} "
        ))
        .borders(Borders::ALL);
    f.render_widget(header, chunks[0]);

    let mut info: Vec<String> = Vec::new();
    let env = app
        .selected_model
        .as_ref()
        .map(|m| m.kind.label())
        .unwrap_or("(ninguno)");
    info.push(format!("Entorno: {env}"));
    if let Some(mb) = app.ram_free {
        info.push(format!("RAM libre (sist.): {:.1} GB", mb as f64 / 1024.0));
    }
    if let Some(mb) = app.models_ram
        && mb > 0
    {
        info.push(format!("Modelos en RAM: {:.1} GB", mb as f64 / 1024.0));
    }
    match app.vram {
        Some((used, total)) => info.push(format!(
            "VRAM: {:.1} / {:.1} GB",
            used as f64 / 1024.0,
            total as f64 / 1024.0
        )),
        None => info.push("VRAM: --/--".to_string()),
    }
    info.push(format!("Modo: {}", mode_label(app.mode)));

    // Filas del panel lateral: Info arriba con alto fijo (6 líneas + bordes)
    // y Specs abajo con el resto.
    let panel_rows = panel.map(|r| {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(8), Constraint::Min(0)])
            .split(r)
    });

    let info_widget = Paragraph::new(info.join("\n"))
        .block(Block::default().title(" Info ").borders(Borders::ALL));
    if let Some(rows) = &panel_rows {
        f.render_widget(info_widget, rows[0]);
    }

    // Specs de la última generación (TTFT / tokens / TPS).
    let mut specs: Vec<String> = Vec::new();
    match app.last_stats {
        Some(s) => {
            specs.push(match s.ttft_ms {
                Some(ms) => format!("TTFT: {:.2} s", ms as f64 / 1000.0),
                None => "TTFT: --".to_string(),
            });
            specs.push(match s.eval_tokens {
                Some(n) => format!("Tokens: {n}"),
                None => "Tokens: --".to_string(),
            });
            let tps = match (s.eval_tokens, s.eval_ms) {
                (Some(n), Some(ms)) if ms > 0 => Some(n as f64 / (ms as f64 / 1000.0)),
                _ => None,
            };
            specs.push(match tps {
                Some(t) => format!("TPS: {t:.1} tok/s"),
                None => "TPS: --".to_string(),
            });
            specs.push(match s.eval_ms {
                Some(ms) => format!("Tiempo eval: {:.2} s", ms as f64 / 1000.0),
                None => "Tiempo eval: --".to_string(),
            });
        }
        None => specs.push("(sin generaciones todavía)".to_string()),
    }
    if app.streaming {
        specs.push("generando…".to_string());
    }
    let specs_widget = Paragraph::new(specs.join("\n"))
        .block(Block::default().title(" Specs ").borders(Borders::ALL));
    if let Some(rows) = &panel_rows {
        f.render_widget(specs_widget, rows[1]);
    }

    match app.mode {
        InputMode::PickBackend => {
            let items: Vec<ListItem> = app
                .runtimes
                .iter()
                .map(|k| ListItem::new(k.label().to_string()))
                .collect();
            let list = List::new(items)
                .block(
                    Block::default()
                        .title(" ¿Qué entorno quieres usar? (↑/↓, Enter) ")
                        .borders(Borders::ALL),
                )
                .highlight_symbol("> ");
            let mut state = ListState::default();
            state.select(Some(app.picker_index));
            f.render_stateful_widget(list, body, &mut state);
        }
        InputMode::PickModel => {
            let visible = app.visible_models();
            if visible.is_empty() {
                let hint = Paragraph::new(
                    "No hay modelos para este entorno.\nUsa /dir (abre el navegador de carpetas), o /backend para cambiar.",
                )
                .block(Block::default().title(" Modelos ").borders(Borders::ALL));
                f.render_widget(hint, body);
            } else {
                let items: Vec<ListItem> = visible
                    .iter()
                    .map(|m| ListItem::new(format!("[{}] {}", m.kind.label(), m.name)))
                    .collect();
                let list = List::new(items)
                    .block(
                        Block::default()
                            .title(" Modelos (↑/↓, Enter) ")
                            .borders(Borders::ALL),
                    )
                    .highlight_symbol("> ");
                let mut state = ListState::default();
                state.select(Some(app.picker_index));
                f.render_stateful_widget(list, body, &mut state);
            }
        }
        InputMode::PickContext => {
            let items: Vec<ListItem> = app
                .ctx_options
                .iter()
                .map(|o| ListItem::new(o.label.clone()))
                .collect();
            let list = List::new(items)
                .block(
                    Block::default()
                        .title(" Contexto (↑/↓, Enter; Esc = auto) ")
                        .borders(Borders::ALL),
                )
                .highlight_symbol("> ");
            let mut state = ListState::default();
            state.select(Some(app.picker_index));
            f.render_stateful_widget(list, body, &mut state);
        }
        InputMode::PullModel => {
            let mut lines = app.pull_output.clone();
            if !app.input.is_empty() {
                lines.push(format!("> {}", app.input));
            }
            let p = Paragraph::new(lines.join("\n"))
                .block(Block::default().title(" Pull ").borders(Borders::ALL));
            f.render_widget(p, body);
        }
        InputMode::ToolPicker => {
            let items: Vec<ListItem> = tools::registry()
                .iter()
                .map(|t| {
                    let on = !app.config.tools.disabled.iter().any(|d| d == t.name);
                    let mark = if on { "[x]" } else { "[ ]" };
                    let perms_label = match t.access {
                        Some(_) => {
                            let n = app
                                .config
                                .tools
                                .dir_grants
                                .iter()
                                .filter(|g| match t.access {
                                    Some(tools::Access::Read) => g.access.allows_read(),
                                    Some(tools::Access::Write) => g.access.allows_write(),
                                    None => false,
                                })
                                .count();
                            if n > 0 {
                                format!("siempre: {n} carpeta(s)")
                            } else {
                                "pregunta siempre".to_string()
                            }
                        }
                        None => {
                            if app.config.tools.auto_allow.iter().any(|a| a == t.name) {
                                "siempre".to_string()
                            } else {
                                "pregunta siempre".to_string()
                            }
                        }
                    };
                    ListItem::new(format!(
                        "{mark} {} — {} ({perms_label})",
                        t.name, t.description
                    ))
                })
                .collect();
            let global = if app.config.tools.enabled {
                "ON"
            } else {
                "OFF"
            };
            let list = List::new(items)
                .block(
                    Block::default()
                        .title(format!(
                            " Herramientas (global: {global}) — ↑/↓, Enter activa/desactiva, Esc cierra "
                        ))
                        .borders(Borders::ALL),
                )
                .highlight_symbol("> ");
            let mut state = ListState::default();
            state.select(Some(app.picker_index));
            f.render_stateful_widget(list, body, &mut state);
        }
        _ => {
            let chat = body;
            let inner_w = chat.width.saturating_sub(2);
            let inner_h = chat.height.saturating_sub(2);
            let lines = build_chat_lines(app, inner_w);

            let p = Paragraph::new(lines);
            let total = p.line_count(inner_w) as u16;
            app.chat_max_scroll = total.saturating_sub(inner_h);
            app.chat_scroll = clamp_scroll(app.chat_scroll, total, inner_h);
            let from_bottom = app.chat_scroll;
            let top = scroll_top(total, inner_h, app.chat_scroll);
            let title = if from_bottom > 0 {
                format!(" Chat (↑ +{from_bottom} líneas · Fin para bajar) ")
            } else {
                " Chat ".to_string()
            };

            let p = p
                .block(Block::default().title(title).borders(Borders::ALL))
                .scroll((top, 0));
            f.render_widget(p, chat);
        }
    }

    // Barra de estado dedicada (siempre visible, 1 fila).
    let status_widget = if let Some(loading) = &app.loading {
        Paragraph::new(loading_line(loading, chunks[2].width as usize))
    } else if app.status.is_empty() {
        Paragraph::new("listo · /help para comandos").style(Style::default().fg(Color::DarkGray))
    } else {
        Paragraph::new(app.status.clone()).style(Style::default().fg(Color::Cyan))
    };
    f.render_widget(status_widget, chunks[2]);

    let input_title = match app.mode {
        InputMode::Chat => " Input (Enter enviar · /help comandos · Ctrl+C salir) ",
        InputMode::PickBackend => " Elige entorno (↑/↓ · Enter · Esc · / comandos) ",
        InputMode::PickModel => " Elige modelo (↑/↓ · Enter · Esc · / comandos) ",
        InputMode::PickContext => " Elige contexto (↑/↓ · Enter · Esc = auto) ",
        InputMode::PullModel => " Pull: nombre del modelo y Enter (Esc cancela) ",
        InputMode::DirBrowser => " Navegador de carpetas (usa la ventana) ",
        InputMode::Help => " Ayuda — Esc para cerrar ",
        InputMode::ToolConfirm => " Permiso: Enter una vez · a siempre · Esc denegar ",
        InputMode::ToolPicker => " Herramientas (↑/↓ · Enter activa/desactiva · Esc cierra) ",
        InputMode::ContextLimit => " Contexto lleno (c borrar historial · m modelo · Esc cerrar) ",
    };
    app.input_max_scroll = input_total.saturating_sub(input_visible);
    app.input_scroll = clamp_scroll(app.input_scroll, input_total, input_visible);
    let input_top = scroll_top(input_total, input_visible, app.input_scroll);
    let input = input_p
        .block(Block::default().title(input_title).borders(Borders::ALL))
        .scroll((input_top, 0));
    f.render_widget(input, chunks[3]);

    // Ventana modal del navegador de carpetas.
    if app.mode == InputMode::DirBrowser {
        let area = centered_rect(72, 74, f.area());
        f.render_widget(Clear, area);
        let title = format!(
            " Elegir carpeta de modelos — {} ",
            app.browser_path.display()
        );
        let block = Block::default().title(title).borders(Borders::ALL);
        let inner = block.inner(area);
        f.render_widget(block, area);

        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(0), Constraint::Length(2)])
            .split(inner);

        let items: Vec<ListItem> = app
            .browser_entries
            .iter()
            .map(|e| {
                let label = match e {
                    BrowserEntry::Parent(_) => "📁 .. (subir)".to_string(),
                    BrowserEntry::Dir { name, .. } => format!("📁 {name}/"),
                    BrowserEntry::Gguf { name, .. } => format!("◉ {name}"),
                };
                ListItem::new(label)
            })
            .collect();
        let list = List::new(items).highlight_symbol("> ");
        let mut state = ListState::default();
        state.select(Some(app.browser_index));
        f.render_stateful_widget(list, parts[0], &mut state);

        let hint = if let Some(err) = &app.browser_error {
            Paragraph::new(format!("⚠️ {err}")).style(Style::default().fg(Color::Red))
        } else if app.browser_entries.is_empty() {
            Paragraph::new("(carpeta vacía)").style(Style::default().fg(Color::DarkGray))
        } else {
            Paragraph::new(
                "↑/↓ mover · Enter entrar/elegir · Space usar esta carpeta · ⌫ subir · h/d/m/l/o atajos · Esc cancelar",
            )
            .style(Style::default().fg(Color::DarkGray))
        };
        f.render_widget(hint, parts[1]);
    }

    // Ventana modal de ayuda.
    if app.mode == InputMode::Help {
        let area = centered_rect(64, 66, f.area());
        f.render_widget(Clear, area);
        let block = Block::default()
            .title(" Comandos — Esc para cerrar ")
            .borders(Borders::ALL);
        let inner = block.inner(area);
        f.render_widget(block, area);
        let lines = "\
/model     elegir modelo
/backend   ollama o llama.cpp
/dir       navegador de carpetas
/pull      descargar modelo (ollama)
/think     activar/desactivar thinking
/new       nueva conversación (borra el contexto)
/panel     mostrar/ocultar panel lateral
/tools     herramientas: picker · /tools on|off global
/unload    descargar el modelo de memoria
/ps        modelos cargados en ollama
/help      esta ayuda
/quit      salir (o Ctrl+C)

Scroll: rueda, ↑/↓, RePág/AvPág, Fin (final) · Atajos: /m /b /d /p /t /u /h /q";
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
    }

    // Ventana modal de permiso de herramienta (una vez / siempre / denegar).
    if app.mode == InputMode::ToolConfirm
        && let Some((request, _)) = &app.pending_permission
    {
        let area = centered_rect(64, 52, f.area());
        f.render_widget(Clear, area);
        let block = Block::default()
            .title(" Permiso de herramienta ")
            .borders(Borders::ALL);
        let inner = block.inner(area);
        f.render_widget(block, area);

        let mut lines = vec![
            Line::from(Span::styled(
                format!("🔧 {}", request.tool),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(request.summary.clone()),
        ];
        // Preview (p. ej. contenido a escribir): atenuado, multilínea.
        if let Some(preview) = &request.preview {
            lines.push(Line::default());
            for l in preview.lines() {
                lines.push(Line::from(Span::styled(
                    l.to_string(),
                    Style::default().fg(Color::Gray),
                )));
            }
        }
        lines.push(Line::default());
        if let Some(dir) = &request.grant_dir {
            let access = if request.write {
                "escritura"
            } else {
                "lectura"
            };
            lines.push(Line::from(format!(
                "\"siempre\" concede {access} (incl. subcarpetas) en:"
            )));
            lines.push(Line::from(Span::styled(
                format!("  {}", perms::display_path(dir)),
                Style::default().fg(Color::Cyan),
            )));
        } else {
            lines.push(Line::from(format!(
                "\"siempre\" dejará de preguntar por {}.",
                request.tool
            )));
        }
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            "[Enter] una vez · [a] siempre · [Esc] denegar",
            Style::default().fg(Color::DarkGray),
        )));
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }

    // Ventana modal de contexto lleno: recuperación sin perder el chat.
    if app.mode == InputMode::ContextLimit
        && let Some(detail) = &app.context_error
    {
        let area = centered_rect(64, 46, f.area());
        f.render_widget(Clear, area);
        let block = Block::default()
            .title(" Contexto lleno ")
            .borders(Borders::ALL);
        let inner = block.inner(area);
        f.render_widget(block, area);

        let mut lines = vec![Line::from(
            "La conversación no cabe en la ventana de contexto del modelo.",
        )];
        // Detalle original del backend (tokens pedidos / disponibles).
        lines.push(Line::default());
        for l in detail.lines() {
            lines.push(Line::from(Span::styled(
                l.to_string(),
                Style::default().fg(Color::Yellow),
            )));
        }
        lines.push(Line::default());
        let model = app
            .selected_model
            .as_ref()
            .map(|m| m.name.as_str())
            .unwrap_or("este modelo");
        lines.push(Line::from(format!(
            "Historial: {} mensaje(s) · Modelo: {model}",
            app.history.len()
        )));
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            "[c] borrar historial y seguir · [m] elegir otro modelo/contexto · [Esc] cerrar",
            Style::default().fg(Color::DarkGray),
        )));
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }
}

/// Glifos del spinner braille (ciclan con el tick).
const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// Cabeza con paso de ⅛ de columna (índice 7 = columna completa).
const HEAD: [char; 8] = ['▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];

/// Ancho mínimo/máximo de la pista (para que se vea sin comerse la línea).
const TRACK_MIN: usize = 6;
const TRACK_MAX: usize = 28;

/// Octavos de columna que avanza la cabeza por tick (~4,5 s por barrido
/// con la pista máxima). 5 y 8 son coprimos, así que se usan las 8 fases
/// (`▏▎▍▌▋▊▉█`) sin repetir el ciclo de glifos.
const HEAD_STEP: usize = 5;

/// Un frame de la pista: `(glifo, intensidad)` por columna.
/// Intensidad: 0 = pista, 1 = estela tenue, 2 = estela viva, 3 = cabeza.
fn loading_frame(tick: u64, track_len: usize) -> Vec<(char, u8)> {
    let track_len = track_len.max(1);
    // La cabeza se desliza en octavos de columna, no salta de celda a celda.
    let head_pos = (tick as usize * HEAD_STEP) % (track_len * 8);
    let head_col = head_pos / 8;
    let head_sub = head_pos % 8;
    (0..track_len)
        .map(|i| {
            if i == head_col {
                (HEAD[head_sub], 3)
            } else if i + 1 == head_col {
                ('▓', 2)
            } else if i + 2 == head_col {
                ('▒', 1)
            } else {
                ('░', 0)
            }
        })
        .collect()
}

/// Línea animada de la barra de estado:
/// `cargando <modelo> ⠹ [░░▓█░░░░]` (cometa que barre y reinicia).
fn loading_line(loading: &Loading, area_width: usize) -> Line<'static> {
    let tick = loading.tick;
    let spinner = SPINNER[tick as usize % SPINNER.len()];
    let name_len = loading.name.chars().count();
    // "cargando " + nombre + " " + spinner + " [" + "]" = 14 + nombre.
    let fixed = 14 + name_len;
    let track_len = area_width.saturating_sub(fixed).clamp(TRACK_MIN, TRACK_MAX);
    let frame = loading_frame(tick, track_len);
    let head_col = frame
        .iter()
        .position(|(_, kind)| *kind == 3)
        .unwrap_or_default();
    let trail_start = head_col.saturating_sub(2);

    let track_style = Style::default().fg(Color::DarkGray);
    let mut spans = vec![
        Span::styled("cargando ", Style::default().fg(Color::Cyan)),
        Span::styled(
            loading.name.clone(),
            Style::default()
                .fg(Color::LightCyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(spinner.to_string(), Style::default().fg(Color::Cyan)),
        Span::raw(" ["),
    ];

    if trail_start > 0 {
        spans.push(Span::styled("░".repeat(trail_start), track_style));
    }
    for (glyph, kind) in &frame[trail_start..=head_col] {
        let style = match kind {
            1 => Style::default().fg(Color::Cyan),
            2 => Style::default().fg(Color::LightCyan),
            _ => Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        };
        spans.push(Span::styled(glyph.to_string(), style));
    }
    let rest = track_len - (head_col + 1);
    if rest > 0 {
        spans.push(Span::styled("░".repeat(rest), track_style));
    }
    spans.push(Span::raw("]"));

    Line::from(spans)
}

#[cfg(test)]
mod tests {
    use super::{
        ASSISTANT_STYLE, AgentEvent, EscAction, SlashAction, USER_BG, USER_STYLE, build_chat_lines,
        clamp_scroll, classify, context_limit_key, esc_action, handle_stream, has_bg,
        loading_frame, loading_line, push_multiline, scroll_top, shaded_lines, split_cmd,
    };
    use crate::app::{App, InputMode, Loading};
    use crate::config::Config;
    use crate::provider::{ChatMessage, Role};
    use crossterm::event::KeyCode;
    use ratatui::buffer::Buffer;
    use ratatui::layout::Rect;
    use ratatui::style::{Color, Modifier, Style};
    use ratatui::text::Line;
    use ratatui::widgets::{Paragraph, Widget};

    fn text_of(line: &Line) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    fn all_bg(lines: &[Line], bg: Color) -> bool {
        lines
            .iter()
            .all(|l| l.spans.iter().all(|s| s.style.bg == Some(bg)))
    }

    #[test]
    fn esc_actions_by_state() {
        // Segunda Esc durante la confirmación: cancelar.
        assert_eq!(esc_action(true, true, true), EscAction::Cancel);
        // Primera Esc durante la generación: pedir confirmación.
        assert_eq!(esc_action(true, false, true), EscAction::Ask);
        assert_eq!(esc_action(true, false, false), EscAction::Ask);
        // Sin generación y con input: limpiar el input.
        assert_eq!(esc_action(false, false, false), EscAction::ClearInput);
        // Sin generación y sin input: no hacer nada (nunca cierra).
        assert_eq!(esc_action(false, false, true), EscAction::Nothing);
    }

    #[test]
    fn split_cmd_normalizes_slash() {
        assert_eq!(split_cmd("/dir"), ("dir", None));
        assert_eq!(split_cmd("/dir /x/y"), ("dir", Some("/x/y".to_string())));
        assert_eq!(split_cmd("/help"), ("help", None));
        assert_eq!(split_cmd("dir"), ("dir", None));
        assert_eq!(split_cmd("  /model  "), ("model", None));
    }

    #[test]
    fn classify_commands() {
        assert_eq!(classify("/dir"), SlashAction::Dir(None));
        assert_eq!(
            classify("/dir /x"),
            SlashAction::Dir(Some("/x".to_string()))
        );
        assert_eq!(classify("dir"), SlashAction::Dir(None));
        assert_eq!(
            classify("/d /var/models"),
            SlashAction::Dir(Some("/var/models".to_string()))
        );
        assert_eq!(classify("/help"), SlashAction::Help);
        assert_eq!(classify("/panel"), SlashAction::TogglePanel);
        assert_eq!(classify("panel"), SlashAction::TogglePanel);
        assert_eq!(classify("quit"), SlashAction::Quit);
        assert_eq!(classify("/new"), SlashAction::New);
        assert_eq!(classify("new"), SlashAction::New);
        assert_eq!(classify("/quux"), SlashAction::Unknown("quux".to_string()));
    }

    #[test]
    fn multiline_splits_lines() {
        let mut lines = Vec::new();
        push_multiline(&mut lines, "A: ", "uno\ndos\ntres", Style::default());
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].spans[0].content.as_ref(), "A: uno");
        assert_eq!(lines[1].spans[0].content.as_ref(), "dos");
        assert_eq!(lines[2].spans[0].content.as_ref(), "tres");
    }

    #[test]
    fn scroll_top_clamps_to_bottom() {
        // Pegado al final siempre muestra la última fila.
        assert_eq!(scroll_top(100, 10, 0), 90);
        // Subir 5 filas deja margen inferior de 5.
        assert_eq!(scroll_top(100, 10, 5), 85);
        // Pedir más de lo posible se queda en el principio.
        assert_eq!(scroll_top(100, 10, 999), 0);
        // Contenido más corto que la vista: sin scroll.
        assert_eq!(scroll_top(5, 10, 0), 0);
    }

    #[test]
    fn clamp_scroll_removes_dead_zone() {
        // Subir de más se acota al máximo real...
        assert_eq!(clamp_scroll(999, 100, 10), 90);
        // ...así que un solo paso hacia abajo ya mueve la vista.
        assert_eq!(scroll_top(100, 10, clamp_scroll(999, 100, 10)), 0);
        assert_eq!(scroll_top(100, 10, clamp_scroll(999, 100, 10) - 3), 3);
        // Contenido más corto que la vista: siempre 0.
        assert_eq!(clamp_scroll(5, 3, 10), 0);
    }

    #[test]
    fn draw_clamps_chat_scroll_after_excessive_scroll_up() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut app = App::new(Config::default());
        for i in 0..120 {
            app.history
                .push(ChatMessage::new(Role::Assistant, format!("mensaje {i}")));
        }

        // Como si la rueda hubiera subido en exceso (zona muerta original).
        app.chat_scroll = 5000;

        let mut terminal = Terminal::new(TestBackend::new(80, 30)).unwrap();
        terminal.draw(|f| super::draw(f, &mut app)).unwrap();

        // `draw` debe haber acotado el valor al máximo real y guardado `chat_max_scroll`.
        assert!(
            app.chat_scroll < 5000,
            "draw no acotó chat_scroll (quedó en {})",
            app.chat_scroll
        );
        assert_eq!(app.chat_scroll, app.chat_max_scroll);
        assert!(app.chat_scroll > 0);

        // Ráfaga de ScrollUp seguida de un único ScrollDown sin redibujar en medio:
        // gracias a `chat_max_scroll`, subir de más no rebasa el tope y el primer
        // ScrollDown mueve inmediatamente la vista 3 líneas hacia abajo.
        let up = crossterm::event::MouseEvent {
            kind: crossterm::event::MouseEventKind::ScrollUp,
            column: 10,
            row: 10,
            modifiers: crossterm::event::KeyModifiers::NONE,
        };
        let down = crossterm::event::MouseEvent {
            kind: crossterm::event::MouseEventKind::ScrollDown,
            ..up
        };
        for _ in 0..50 {
            super::handle_mouse(&mut app, up, 80, 30);
        }
        assert_eq!(app.chat_scroll, app.chat_max_scroll);
        super::handle_mouse(&mut app, down, 80, 30);
        assert_eq!(app.chat_scroll, app.chat_max_scroll - 3);
    }

    #[test]
    fn loading_frame_sweeps_and_wraps() {
        // Tick 0: cabeza al inicio con la fase más fina y el resto pista.
        let f = loading_frame(0, 6);
        assert_eq!(f.len(), 6);
        assert_eq!(f[0], ('▏', 3));
        assert!(f[1..].iter().all(|(ch, kind)| *ch == '░' && *kind == 0));

        // Tick 6: cabeza en la columna 3 con estela ▓▒ y pista delante.
        let f = loading_frame(6, 6);
        assert_eq!(f[3], ('▉', 3));
        assert_eq!(f[2], ('▓', 2));
        assert_eq!(f[1], ('▒', 1));
        assert_eq!(f[0], ('░', 0));

        // La cabeza avanza en octavos: tick 3 llega a bloque completo en la col. 1.
        assert_eq!(loading_frame(3, 6)[1], ('█', 3));
        assert_eq!(loading_frame(2, 6)[1], ('▍', 3));

        // Tras `track_len * 8` ticks vuelve al inicio (iterativo de inicio a fin).
        assert_eq!(loading_frame(6 * 8, 6), loading_frame(0, 6));
    }

    #[test]
    fn loading_line_has_moving_spinner_and_track() {
        let at = |tick| {
            loading_line(
                &Loading {
                    name: "qwen".to_string(),
                    tick,
                },
                80,
            )
        };
        // Spans: "cargando ", nombre, " ", spinner, " [", pista…, "]".
        let a = at(0);
        let b = at(1);
        assert_ne!(a.spans[3].content, b.spans[3].content);
        // El spinner completa el ciclo cada 10 ticks.
        assert_eq!(at(10).spans[3].content, a.spans[3].content);
        // La pista usa el ancho disponible y la última columna siempre es "]".
        assert_eq!(*a.spans.last().unwrap().content, *"]");
        // El nombre va en su span con el texto intacto.
        assert_eq!(*a.spans[1].content, *"qwen");
    }

    #[test]
    fn user_message_is_blue_and_full_width() {
        let lines = shaded_lines("hola", USER_STYLE, 40);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].width(), 40);
        assert_eq!(text_of(&lines[0]).trim_end(), "hola");
        assert!(all_bg(&lines, USER_BG));
        // Contraste: blanco en negrita sobre azul oscuro.
        let style = lines[0].spans[0].style;
        assert_eq!(style.fg, Some(Color::White));
        assert!(style.add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn assistant_message_is_gray_and_full_width() {
        let lines = shaded_lines("respuesta", ASSISTANT_STYLE, 30);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].width(), 30);
        assert_eq!(text_of(&lines[0]).trim_end(), "respuesta");
        assert!(all_bg(&lines, Color::DarkGray));
    }

    #[test]
    fn long_text_wraps_shaded() {
        let inner = 50u16;
        let text = "uno dos tres cuatro cinco seis siete ocho nueve diez once doce";
        let lines = shaded_lines(text, USER_STYLE, inner);
        assert!(lines.len() > 1);
        assert!(lines.iter().all(|l| l.width() == inner as usize));
        assert!(all_bg(&lines, USER_BG));
        // Sin pérdida de contenido.
        let joined = lines
            .iter()
            .map(|l| text_of(l).trim_end().to_string())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(joined, text);
    }

    #[test]
    fn long_word_is_hard_broken_not_truncated() {
        let inner = 40u16;
        let url = format!("https://example.com/{}", "a".repeat(120));
        let lines = shaded_lines(&url, USER_STYLE, inner);
        assert!(lines.len() > 1);
        assert!(lines.iter().all(|l| l.width() == inner as usize));
        let joined: String = lines
            .iter()
            .map(|l| text_of(l).trim_end().to_string())
            .collect();
        assert_eq!(joined, url);
    }

    #[test]
    fn wide_chars_wrap_without_loss() {
        let inner = 20u16;
        let text = "漢字漢字漢字漢字漢字漢字";
        let lines = shaded_lines(text, USER_STYLE, inner);
        assert!(lines.len() > 1);
        assert!(lines.iter().all(|l| l.width() == inner as usize));
        let joined: String = lines
            .iter()
            .map(|l| text_of(l).trim_end().to_string())
            .collect();
        assert_eq!(joined, text);
    }

    #[test]
    fn blank_line_between_messages() {
        let mut app = App::new(Config::default());
        app.history.push(ChatMessage::new(Role::User, "pregunta"));
        app.history
            .push(ChatMessage::new(Role::Assistant, "respuesta"));
        let lines = build_chat_lines(&app, 40);
        // usuario, línea en blanco, asistente
        assert_eq!(lines.len(), 3);
        assert!(text_of(&lines[0]).starts_with("pregunta"));
        assert!(lines[1].spans.is_empty());
        assert!(text_of(&lines[2]).starts_with("respuesta"));
        assert!(all_bg(&lines[0..1], USER_BG));
        assert!(all_bg(&lines[2..3], Color::DarkGray));
    }

    #[test]
    fn thinking_is_dim_and_attached_to_reply() {
        let mut app = App::new(Config::default());
        app.history.push(ChatMessage {
            thinking: Some("pienso".to_string()),
            ..ChatMessage::new(Role::Assistant, "respuesta")
        });
        let lines = build_chat_lines(&app, 40);
        // [pensando, respuesta] sin línea en blanco intermedia.
        assert_eq!(lines.len(), 2);
        assert!(text_of(&lines[0]).contains("pensando: pienso"));
        assert!(lines[0].spans.iter().all(|s| s.style.bg.is_none()));
        assert!(text_of(&lines[1]).starts_with("respuesta"));
        assert!(all_bg(&lines[1..2], Color::DarkGray));
    }

    #[test]
    fn assistant_markdown_renders_inline_styles() {
        let mut app = App::new(Config::default());
        app.history
            .push(ChatMessage::new(Role::Assistant, "**negrita** y `codigo`"));
        let lines = build_chat_lines(&app, 40);
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        // El marcado se elimina y se conserva el sombreado a ancho completo.
        assert_eq!(text_of(line).trim_end(), "negrita y codigo");
        assert!(all_bg(&lines, Color::DarkGray));
        let bold = line
            .spans
            .iter()
            .find(|s| s.content.as_ref() == "negrita")
            .unwrap();
        assert!(bold.style.add_modifier.contains(Modifier::BOLD));
        let code = line
            .spans
            .iter()
            .find(|s| s.content.as_ref() == "codigo")
            .unwrap();
        assert_eq!(code.style.fg, Some(Color::Yellow));
    }

    #[test]
    fn assistant_code_block_shades_black_full_width() {
        let mut app = App::new(Config::default());
        app.history
            .push(ChatMessage::new(Role::Assistant, "```\nfoo\n```"));
        let lines = build_chat_lines(&app, 40);
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        assert_eq!(text_of(line).trim_end(), "foo");
        assert_eq!(line.width(), 40);
        assert!(line.spans.iter().all(|s| s.style.bg == Some(Color::Black)));
    }

    #[test]
    fn placeholder_when_empty() {
        let app = App::new(Config::default());
        let lines = build_chat_lines(&app, 40);
        assert!(text_of(&lines[0]).contains("sin mensajes"));
        // Aviso sin fondo y sin pasarse del ancho (puede envolver).
        for l in &lines {
            assert!(l.spans.iter().all(|s| s.style.bg.is_none()));
            assert!(l.width() <= 40);
        }
    }

    #[test]
    fn paragraph_break_is_a_single_shaded_row() {
        // Regresión: el salto de párrafo (fila de solo espacios) se duplicaba en
        // una fila transparente al re-envolver en el Paragraph final.
        let mut app = App::new(Config::default());
        app.history.push(ChatMessage::new(
            Role::Assistant,
            "primer párrafo\n\nsegundo párrafo",
        ));
        let inner = 40u16;
        let lines = build_chat_lines(&app, inner);

        // Render final SIN wrap (igual que el chat tras el arreglo).
        let p = Paragraph::new(lines);
        let total = p.line_count(inner) as u16;
        assert_eq!(total, 3); // párrafo, separación, párrafo (sin fila fantasma)

        let mut buf = Buffer::empty(Rect::new(0, 0, inner, total));
        p.render(buf.area, &mut buf);
        for y in 0..total {
            for x in 0..inner {
                assert!(
                    has_bg(buf[(x, y)].style()),
                    "celda ({x},{y}) sin fondo en fila sombreada"
                );
            }
        }
    }

    #[test]
    fn thinking_wraps_within_chat_width() {
        let mut app = App::new(Config::default());
        app.history.push(ChatMessage {
            thinking: Some(
                "razonamiento largo que debe envolverse en varias líneas del chat sin \
                 pasarse del ancho disponible"
                    .to_string(),
            ),
            ..ChatMessage::new(Role::Assistant, "respuesta")
        });
        let inner = 24u16;
        let lines = build_chat_lines(&app, inner);
        // Ninguna línea (ni la de thinking, sin fondo) supera el ancho del chat.
        for l in &lines {
            assert!(
                l.width() <= inner as usize,
                "línea más ancha que el chat ({inner}): {:?}",
                text_of(l)
            );
        }
    }

    /// Texto del buffer de test, fila a fila.
    fn buffer_text(buf: &Buffer) -> String {
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    /// Dibuja la TUI completa en un backend de test y devuelve su texto.
    fn draw_text(app: &mut App, w: u16, h: u16) -> String {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal.draw(|f| super::draw(f, app)).unwrap();
        buffer_text(terminal.backend().buffer())
    }

    #[test]
    fn panel_is_on_the_right_with_info_above_specs() {
        let mut app = App::new(Config::default());
        let text = draw_text(&mut app, 100, 40);
        let rows: Vec<&str> = text.lines().collect();
        let info_row = rows
            .iter()
            .position(|r| r.contains(" Info "))
            .expect("falta el panel Info");
        let specs_row = rows
            .iter()
            .position(|r| r.contains(" Specs "))
            .expect("falta el panel Specs");
        // Info arriba y Specs abajo.
        assert!(info_row < specs_row, "Info debe estar encima de Specs");
        // Ambos en la mitad derecha (panel de 30 columnas en 100).
        for row in [info_row, specs_row] {
            let col = rows[row]
                .find("Info")
                .or_else(|| rows[row].find("Specs"))
                .unwrap();
            assert!(col >= 70, "el panel debe ir a la derecha (col {col})");
        }
    }

    #[test]
    fn panel_toggles_with_show_panel() {
        let mut app = App::new(Config::default());
        assert!(draw_text(&mut app, 100, 40).contains(" Specs "));
        app.show_panel = false;
        let text = draw_text(&mut app, 100, 40);
        assert!(
            !text.contains(" Info "),
            "Info sigue visible con el panel oculto"
        );
        assert!(
            !text.contains(" Specs "),
            "Specs sigue visible con el panel oculto"
        );
    }

    #[test]
    fn classify_tools_command() {
        use super::SlashAction;
        assert_eq!(classify("/tools"), SlashAction::Tools(None));
        assert_eq!(classify("tools"), SlashAction::Tools(None));
        assert_eq!(
            classify("/tools on"),
            SlashAction::Tools(Some("on".to_string()))
        );
        assert_eq!(
            classify("/tools off"),
            SlashAction::Tools(Some("off".to_string()))
        );
    }

    #[test]
    fn tool_result_display_truncates_with_counter() {
        use super::tool_result_display;
        let short = tool_result_display("una\n DOS");
        assert_eq!(short, "↳ una\n   DOS");
        let long: String = (0..20).map(|i| format!("l{i}\n")).collect();
        let out = tool_result_display(&long);
        assert!(out.starts_with("↳ l0"));
        assert!(out.contains("… (+12 líneas)"));
        assert!(!out.contains("l19"));
    }

    #[test]
    fn chat_renders_tool_calls_and_results_shaded() {
        use crate::provider::ToolCall;
        let mut app = App::new(Config::default());
        app.history.push(ChatMessage {
            tool_calls: Some(vec![ToolCall {
                id: "call_0".to_string(),
                name: "list_dir".to_string(),
                arguments: serde_json::json!({"path": "~/models"}),
            }]),
            ..ChatMessage::new(Role::Assistant, "")
        });
        app.history.push(ChatMessage {
            tool_call_id: Some("call_0".to_string()),
            tool_name: Some("list_dir".to_string()),
            ..ChatMessage::new(Role::Tool, "contenido de ~/models")
        });
        let lines = build_chat_lines(&app, 60);
        let call = &lines[0];
        assert!(text_of(call).contains("🔧 list_dir("));
        assert!(text_of(call).contains("~/models"));
        assert!(call.width() == 60);
        assert!(all_bg(std::slice::from_ref(call), Color::Rgb(64, 52, 10)));
        // Línea en blanco entre bloques + resultado con prefijo ↳.
        assert!(lines[1].spans.is_empty());
        assert!(text_of(&lines[2]).starts_with("↳ contenido"));
        assert!(all_bg(&lines[2..3], Color::Rgb(30, 30, 30)));
    }

    #[test]
    fn ask_permission_auto_approves_with_grant() {
        use super::{Decision, handle_stream};
        use crate::agent::{AgentEvent, PermissionRequest};
        use crate::config::{DirGrant, GrantAccess};

        let dir = std::env::temp_dir().join(format!("smallm-tui-perm-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("a.txt");
        std::fs::write(&file, "x").unwrap();

        let mut app = App::new(Config::default());
        app.config.tools.dir_grants.push(DirGrant {
            path: dir.to_string_lossy().to_string(),
            access: GrantAccess::Read,
        });
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        handle_stream(
            &mut app,
            AgentEvent::AskPermission {
                request: PermissionRequest {
                    tool: "read_file".to_string(),
                    summary: "{}".to_string(),
                    target: Some(file.clone()),
                    write: false,
                    grant_dir: Some(dir.clone()),
                    preview: None,
                },
                reply: tx,
            },
        );
        // Cubierto por el grant: respuesta automática, sin modal.
        assert_eq!(rx.try_recv().unwrap(), Decision::Once);
        assert_eq!(app.mode, super::InputMode::Chat);
        assert!(app.pending_permission.is_none());

        // Sin grant de escritura: modal pendiente.
        let (tx2, _rx2) = tokio::sync::oneshot::channel();
        handle_stream(
            &mut app,
            AgentEvent::AskPermission {
                request: PermissionRequest {
                    tool: "write_file".to_string(),
                    summary: "{}".to_string(),
                    target: Some(file),
                    write: true,
                    grant_dir: Some(dir.clone()),
                    preview: None,
                },
                reply: tx2,
            },
        );
        assert_eq!(app.mode, super::InputMode::ToolConfirm);
        assert!(app.pending_permission.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tool_confirm_modal_shows_write_preview() {
        use crate::agent::PermissionRequest;
        use std::path::PathBuf;

        let mut app = App::new(Config::default());
        let (tx, _rx) = tokio::sync::oneshot::channel();
        app.pending_permission = Some((
            PermissionRequest {
                tool: "write_file".to_string(),
                summary: "/tmp/x.txt (11 bytes)".to_string(),
                target: Some(PathBuf::from("/tmp/x.txt")),
                write: true,
                grant_dir: Some(PathBuf::from("/tmp")),
                preview: Some("11 bytes · 2 líneas\n  hola\n  mundo".to_string()),
            },
            tx,
        ));
        app.mode = super::InputMode::ToolConfirm;
        let text = draw_text(&mut app, 100, 40);
        assert!(text.contains("Permiso de herramienta"));
        assert!(text.contains("write_file"));
        assert!(text.contains("escritura"));
        assert!(text.contains("hola"));
        assert!(text.contains("mundo"));
        assert!(text.contains("[Enter] una vez"));
    }

    #[test]
    fn remember_grant_merges_read_write_per_dir() {
        use super::remember_grant;
        use crate::agent::PermissionRequest;
        use crate::config::{GrantAccess, ToolsConfig};
        use std::path::PathBuf;

        let mut cfg = ToolsConfig::default();
        let dir = PathBuf::from("/tmp/proj");
        let read = PermissionRequest {
            tool: "read_file".to_string(),
            summary: String::new(),
            target: Some(dir.join("a.txt")),
            write: false,
            grant_dir: Some(dir.clone()),
            preview: None,
        };
        remember_grant(&mut cfg, &read);
        assert_eq!(cfg.dir_grants.len(), 1);
        assert_eq!(cfg.dir_grants[0].access, GrantAccess::Read);

        // Escritura en la misma carpeta: merge a readwrite, sin duplicar.
        let write = PermissionRequest {
            tool: "write_file".to_string(),
            summary: String::new(),
            target: Some(dir.join("b.txt")),
            write: true,
            grant_dir: Some(dir.clone()),
            preview: None,
        };
        remember_grant(&mut cfg, &write);
        assert_eq!(cfg.dir_grants.len(), 1);
        assert_eq!(cfg.dir_grants[0].access, GrantAccess::ReadWrite);

        // Herramienta sin carpeta (web): auto_allow por nombre.
        let web = PermissionRequest {
            tool: "web_search".to_string(),
            summary: String::new(),
            target: None,
            write: false,
            grant_dir: None,
            preview: None,
        };
        remember_grant(&mut cfg, &web);
        remember_grant(&mut cfg, &web);
        assert_eq!(cfg.auto_allow, vec!["web_search"]);
    }

    /// `ContextLimit` abre el modal y NO añade el error al historial; el
    /// texto parcial del modelo (si lo hubo) se conserva como respuesta.
    #[test]
    fn context_limit_event_opens_modal_without_polluting_history() {
        let mut app = App::new(Config::default());
        app.history.push(ChatMessage::new(Role::User, "investiga"));
        app.streaming = true;
        app.current_response.push_str("voy a leer");

        handle_stream(
            &mut app,
            AgentEvent::ContextLimit(
                "request (19655 tokens) exceeds the available context size (16384 tokens)"
                    .to_string(),
            ),
        );

        assert_eq!(app.mode, InputMode::ContextLimit);
        assert!(!app.streaming);
        assert!(app.context_error.is_some());
        // Historial: el usuario + la respuesta parcial conservada; sin el error.
        assert_eq!(app.history.len(), 2);
        assert_eq!(app.history[1].role, Role::Assistant);
        assert_eq!(app.history[1].content, "voy a leer");
    }

    #[test]
    fn context_limit_modal_c_and_m_keys() {
        // [c] borra el historial y conserva el modelo cargado.
        let mut app = App::new(Config::default());
        app.selected_model = Some(crate::provider::ModelInfo {
            name: "qwen".to_string(),
            kind: crate::provider::ProviderKind::LlamaCpp,
            default_context: Some(16384),
            size_bytes: None,
            file_path: None,
            supports_thinking: false,
            supports_tools: false,
        });
        app.history.push(ChatMessage::new(Role::User, "x"));
        app.current_response.push_str("parcial");
        app.context_error = Some("detalle".to_string());
        app.mode = InputMode::ContextLimit;
        context_limit_key(&mut app, KeyCode::Char('c'));
        assert_eq!(app.mode, InputMode::Chat);
        assert!(app.history.is_empty());
        assert!(app.current_response.is_empty());
        assert!(app.context_error.is_none());
        assert!(app.selected_model.is_some()); // el modelo no se toca

        // [m] conserva el historial y abre el picker de modelos.
        app.history.push(ChatMessage::new(Role::User, "nuevo"));
        app.mode = InputMode::ContextLimit;
        app.context_error = Some("detalle".to_string());
        context_limit_key(&mut app, KeyCode::Char('m'));
        assert_eq!(app.mode, InputMode::PickModel);
        assert_eq!(app.history.len(), 1); // intacto
        assert!(app.context_error.is_none());
    }

    #[test]
    fn context_limit_modal_esc_closes_without_changes() {
        let mut app = App::new(Config::default());
        app.history.push(ChatMessage::new(Role::User, "x"));
        app.context_error = Some("detalle".to_string());
        app.mode = InputMode::ContextLimit;
        context_limit_key(&mut app, KeyCode::Esc);
        assert_eq!(app.mode, InputMode::Chat);
        assert_eq!(app.history.len(), 1);
        assert!(app.context_error.is_none());
    }
}
