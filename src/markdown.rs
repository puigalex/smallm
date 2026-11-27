//! Renderizado de un subconjunto de Markdown a líneas de ratatui.
//!
//! El texto generado por el asistente suele venir con marcado (`**negrita**`,
//! listas, bloques de código, encabezados…). Este módulo lo parsea con
//! `pulldown-cmark` (solo el flujo de eventos, sin salida HTML) y lo convierte
//! en bloques de líneas con spans ya estilados. El word-wrap y el sombreado a
//! ancho completo lo hace `tui::shade_lines`, reutilizando el mismo truco del
//! `Buffer` oculto que ya usa el texto plano: por eso cada `RenderedBlock`
//! lleva un `fill` (el estilo de relleno del fondo del bloque).

use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::tui::hard_break_long_words;

/// Estilos *relativos* de markdown, aplicados con `Style::patch` sobre el
/// estilo base del mensaje (que aporta el fondo). Solo fijan lo que cambia.
#[derive(Debug, Clone, Copy)]
pub struct MdStyles {
    pub heading: Style,
    pub bold: Style,
    pub italic: Style,
    pub strikethrough: Style,
    pub inline_code: Style,
    pub link: Style,
    /// Fondo del bloque de código (reemplaza el fondo del mensaje).
    pub code_block: Style,
    pub quote: Style,
    pub dim: Style,
}

impl Default for MdStyles {
    fn default() -> Self {
        Self {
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
        }
    }
}

/// Bloque sombreado: todas sus filas comparten el mismo relleno de fondo.
#[derive(Debug, Clone)]
pub struct RenderedBlock {
    pub lines: Vec<Line<'static>>,
    pub fill: Style,
}

/// Estado de una lista (posiblemente anidada).
struct ListInfo {
    ordered: bool,
    next: u64,
}

struct Renderer {
    base: Style,
    styles: MdStyles,
    inner_w: u16,

    blocks: Vec<RenderedBlock>,

    /// Bloque de texto normal en construcción.
    norm: Vec<Line<'static>>,
    /// Línea actual (spans ya estilados).
    line: Vec<Span<'static>>,

    /// Bloque de código en construcción.
    in_code: bool,
    code_fill: Style,
    code_text: String,

    /// Pila de estilos inline abiertos (em/strong/code/link…).
    stack: Vec<Style>,

    /// Estructura de bloque.
    quote_depth: usize,
    list_stack: Vec<ListInfo>,
    item_number: Option<u64>,
    item_first_line: bool,
    heading: Option<HeadingLevel>,

    /// Tabla en construcción.
    in_cell: bool,
    cell_text: String,
    table_cells: Vec<String>,
}

impl Renderer {
    fn current_style(&self) -> Style {
        let mut s = self.base;
        if self.heading.is_some() {
            s = s.patch(self.styles.heading);
        }
        for p in &self.stack {
            s = s.patch(*p);
        }
        s
    }

    /// Prefijo de línea: barras de cita + indentación/viñetas de las listas.
    fn ensure_line(&mut self) {
        if !self.line.is_empty() {
            return;
        }
        for _ in 0..self.quote_depth {
            self.line
                .push(Span::styled("│ ", self.base.patch(self.styles.quote)));
        }
        let levels = self.list_stack.len();
        for (i, li) in self.list_stack.iter().enumerate() {
            let is_last = i + 1 == levels;
            let mark = if self.item_first_line && is_last {
                if li.ordered {
                    format!("{}. ", self.item_number.unwrap_or(li.next))
                } else {
                    "• ".to_string()
                }
            } else {
                "  ".to_string()
            };
            self.line.push(Span::styled(mark, self.base));
        }
        self.item_first_line = false;
    }

    fn push_str(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.ensure_line();
        let style = self.current_style();
        self.line.push(Span::styled(s.to_string(), style));
    }

    /// Parte `s` (con las URLs largas ya rotas) y lo añade a la línea actual,
    /// abriendo líneas nuevas según haga falta.
    fn push_text(&mut self, s: &str) {
        let broken = hard_break_long_words(s, self.inner_w);
        for (i, part) in broken.split('\n').enumerate() {
            if i > 0 {
                self.flush_line();
            }
            self.push_str(part);
        }
    }

    fn flush_line(&mut self) {
        let line = std::mem::take(&mut self.line);
        self.norm.push(Line::from(line));
    }

    /// Cierra el bloque actual y deja una línea en blanco de separación
    /// (solo si ya hay contenido y la última línea no está vacía).
    fn flush_paragraph(&mut self) {
        if !self.line.is_empty() {
            self.flush_line();
        }
        if let Some(last) = self.norm.last()
            && !last.spans.is_empty()
        {
            self.norm.push(Line::default());
        }
    }

    fn flush_norm_block(&mut self) {
        if !self.norm.is_empty() {
            let lines = std::mem::take(&mut self.norm);
            self.blocks.push(RenderedBlock {
                lines,
                fill: self.base,
            });
        }
    }

    fn start_code(&mut self) {
        self.flush_paragraph();
        self.flush_norm_block();
        self.in_code = true;
        self.code_fill = self.base.patch(self.styles.code_block);
        self.code_text.clear();
    }

    fn end_code(&mut self) {
        self.in_code = false;
        let mut lines: Vec<&str> = self.code_text.split('\n').collect();
        if lines.last() == Some(&"") {
            lines.pop();
        }
        let rendered: Vec<Line<'static>> = lines
            .into_iter()
            .map(|l| Line::from(Span::styled(l.to_string(), self.code_fill)))
            .collect();
        if !rendered.is_empty() {
            self.blocks.push(RenderedBlock {
                lines: rendered,
                fill: self.code_fill,
            });
        }
        self.code_text.clear();
        // Separación tras el bloque de código.
        self.norm.push(Line::default());
    }

    fn push_rule(&mut self) {
        let bar = "─".repeat(self.inner_w.max(1) as usize);
        self.line
            .push(Span::styled(bar, self.base.patch(self.styles.dim)));
        self.flush_line();
    }

    fn flush_table_row(&mut self) {
        let row = self.table_cells.join(" │ ");
        self.flush_line();
        self.norm.push(Line::from(Span::styled(row, self.base)));
        self.table_cells.clear();
    }

    fn on_start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => self.flush_paragraph(),
            Tag::Heading { level, .. } => {
                self.flush_paragraph();
                self.heading = Some(level);
            }
            Tag::BlockQuote(_) => {
                self.flush_paragraph();
                self.quote_depth += 1;
            }
            Tag::CodeBlock(_) => self.start_code(),
            Tag::List(start) => {
                // Una lista anidada dentro de un ítem no introduce línea en
                // blanco; el ítem ya la ha abierto (ver `Tag::Item`).
                if self.list_stack.is_empty() {
                    self.flush_paragraph();
                }
                self.list_stack.push(ListInfo {
                    ordered: start.is_some(),
                    next: start.unwrap_or(1),
                });
            }
            Tag::Item => {
                // Cada ítem empieza en línea nueva (también los anidados).
                if !self.line.is_empty() {
                    self.flush_line();
                }
                self.item_first_line = true;
                self.item_number = None;
                if let Some(top) = self.list_stack.last_mut()
                    && top.ordered
                {
                    self.item_number = Some(top.next);
                    top.next += 1;
                }
            }
            Tag::Emphasis => self.stack.push(self.styles.italic),
            Tag::Strong => self.stack.push(self.styles.bold),
            Tag::Strikethrough => self.stack.push(self.styles.strikethrough),
            Tag::Superscript | Tag::Subscript => self.stack.push(self.styles.dim),
            // El enlace solo estiliza el texto; la URL no se muestra.
            Tag::Link { .. } => self.stack.push(self.styles.link),
            // Imagen: se muestra el texto alternativo atenuado, sin URL.
            Tag::Image { .. } => self.stack.push(self.styles.dim),
            Tag::Table(_) => {
                self.flush_paragraph();
                self.table_cells.clear();
            }
            Tag::TableCell => {
                self.in_cell = true;
                self.cell_text.clear();
            }
            // HTML, metadatos, definiciones y demás: contenido ignorado.
            _ => {}
        }
    }

    fn on_end(&mut self, end: TagEnd) {
        match end {
            TagEnd::Paragraph => self.flush_paragraph(),
            TagEnd::Heading(_) => {
                self.heading = None;
                self.flush_paragraph();
            }
            TagEnd::BlockQuote(_) => {
                self.flush_paragraph();
                self.quote_depth = self.quote_depth.saturating_sub(1);
            }
            TagEnd::CodeBlock => self.end_code(),
            TagEnd::List(_) => {
                self.list_stack.pop();
            }
            TagEnd::Item => {
                if !self.line.is_empty() {
                    self.flush_line();
                }
            }
            TagEnd::Emphasis
            | TagEnd::Strong
            | TagEnd::Strikethrough
            | TagEnd::Superscript
            | TagEnd::Subscript
            | TagEnd::Link
            | TagEnd::Image => {
                self.stack.pop();
            }
            TagEnd::TableHead | TagEnd::TableRow => self.flush_table_row(),
            TagEnd::TableCell => {
                self.table_cells.push(std::mem::take(&mut self.cell_text));
                self.in_cell = false;
            }
            _ => {}
        }
    }

    fn run(&mut self, text: &str) {
        let mut opts = Options::empty();
        opts.insert(Options::ENABLE_TABLES);
        opts.insert(Options::ENABLE_STRIKETHROUGH);
        opts.insert(Options::ENABLE_TASKLISTS);

        for event in Parser::new_ext(text, opts) {
            match event {
                Event::Start(tag) => self.on_start(tag),
                Event::End(end) => self.on_end(end),
                Event::Text(t) => {
                    if self.in_code {
                        self.code_text.push_str(&t);
                    } else if self.in_cell {
                        self.cell_text.push_str(&t);
                    } else {
                        self.push_text(&t);
                    }
                }
                Event::Code(t) => {
                    // Código inline: literal, estilizado aparte (sin romper URLs).
                    if self.in_cell {
                        self.cell_text.push_str(&t);
                    } else {
                        self.stack.push(self.styles.inline_code);
                        self.push_text(&t);
                        self.stack.pop();
                    }
                }
                Event::SoftBreak => {
                    if self.in_cell {
                        self.cell_text.push(' ');
                    } else {
                        self.push_str(" ");
                    }
                }
                Event::HardBreak => {
                    if self.in_cell {
                        self.cell_text.push(' ');
                    } else {
                        self.flush_line();
                    }
                }
                Event::Rule => {
                    self.flush_paragraph();
                    self.push_rule();
                    self.flush_paragraph();
                }
                Event::TaskListMarker(checked) => {
                    self.push_str(if checked { "☑ " } else { "☐ " });
                }
                _ => {}
            }
        }
    }

    fn finish(&mut self) {
        if self.in_code {
            self.end_code();
        }
        if !self.line.is_empty() {
            self.flush_line();
        }
        // Quita las líneas vacías sobrantes del final.
        while self.norm.last().is_some_and(|l| l.spans.is_empty()) {
            self.norm.pop();
        }
        self.flush_norm_block();
    }
}

/// Convierte `text` (markdown) en bloques de líneas estiladas listas para
/// `tui::shade_lines`. `base` es el estilo del mensaje (aporta el fondo);
/// `inner_w` el ancho interior del chat (para partir URLs largas).
pub fn render_blocks(
    text: &str,
    base: Style,
    styles: &MdStyles,
    inner_w: u16,
) -> Vec<RenderedBlock> {
    if text.is_empty() || inner_w == 0 {
        return Vec::new();
    }
    let mut r = Renderer {
        base,
        styles: *styles,
        inner_w,
        blocks: Vec::new(),
        norm: Vec::new(),
        line: Vec::new(),
        in_code: false,
        code_fill: Style::default(),
        code_text: String::new(),
        stack: Vec::new(),
        quote_depth: 0,
        list_stack: Vec::new(),
        item_number: None,
        item_first_line: false,
        heading: None,
        in_cell: false,
        cell_text: String::new(),
        table_cells: Vec::new(),
    };
    r.run(text);
    r.finish();
    r.blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: Style = Style::new().fg(Color::White).bg(Color::DarkGray);

    fn render(text: &str, inner_w: u16) -> Vec<RenderedBlock> {
        render_blocks(text, BASE, &MdStyles::default(), inner_w)
    }

    fn text_of(line: &Line) -> String {
        line.spans.iter().map(|s| s.content.as_ref()).collect()
    }

    /// Une el texto de todos los bloques en una sola cadena (línea a línea).
    fn flat_text(blocks: &[RenderedBlock]) -> String {
        let mut out = String::new();
        for b in blocks {
            for l in &b.lines {
                out.push_str(&text_of(l));
                out.push('\n');
            }
        }
        out
    }

    #[test]
    fn bold_italic_and_strike_have_modifiers() {
        let blocks = render("**negrita** *cursiva* ~~tachado~~", 80);
        let line = &blocks[0].lines[0];
        let styles: Vec<Style> = line.spans.iter().map(|s| s.style).collect();
        assert!(
            styles
                .iter()
                .any(|s| s.add_modifier.contains(Modifier::BOLD))
        );
        assert!(
            styles
                .iter()
                .any(|s| s.add_modifier.contains(Modifier::ITALIC))
        );
        assert!(
            styles
                .iter()
                .any(|s| s.add_modifier.contains(Modifier::CROSSED_OUT))
        );
        // El marcado se elimina.
        assert_eq!(text_of(line), "negrita cursiva tachado");
        // Y todo conserva el fondo del mensaje.
        assert!(
            line.spans
                .iter()
                .all(|s| s.style.bg == Some(Color::DarkGray))
        );
    }

    #[test]
    fn heading_drops_hash_and_applies_heading_style() {
        let blocks = render("# Título", 80);
        let line = &blocks[0].lines[0];
        assert_eq!(text_of(line), "Título");
        assert_eq!(line.spans[0].style.fg, Some(Color::Cyan));
        assert!(line.spans[0].style.add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn inline_code_is_yellow() {
        let blocks = render("usa `crate::foo` aquí", 80);
        let line = &blocks[0].lines[0];
        let code = line
            .spans
            .iter()
            .find(|s| s.content.as_ref() == "crate::foo")
            .unwrap();
        assert_eq!(code.style.fg, Some(Color::Yellow));
    }

    #[test]
    fn code_block_uses_own_fill_and_keeps_content() {
        let blocks = render("antes\n\n```\nlet a = 1;\nlet b = 2;\n```\ndespués", 80);
        // [texto, código, texto]
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[1].fill.bg, Some(Color::Black));
        assert_eq!(text_of(&blocks[1].lines[0]), "let a = 1;");
        assert_eq!(text_of(&blocks[1].lines[1]), "let b = 2;");
        // Los fences no aparecen.
        assert!(!flat_text(&blocks).contains("```"));
        assert!(flat_text(&blocks).contains("let a = 1;"));
    }

    #[test]
    fn unordered_and_ordered_lists() {
        let blocks = render("- uno\n- dos", 80);
        assert_eq!(text_of(&blocks[0].lines[0]), "• uno");
        assert_eq!(text_of(&blocks[0].lines[1]), "• dos");

        let blocks = render("1. primero\n2. segundo", 80);
        assert_eq!(text_of(&blocks[0].lines[0]), "1. primero");
        assert_eq!(text_of(&blocks[0].lines[1]), "2. segundo");
    }

    #[test]
    fn blockquote_has_bar_prefix() {
        let blocks = render("> una cita", 80);
        let line = &blocks[0].lines[0];
        assert_eq!(text_of(line), "│ una cita");
    }

    #[test]
    fn link_shows_text_only() {
        let blocks = render("ver [docs](https://example.com/x)", 80);
        let line = &blocks[0].lines[0];
        assert_eq!(text_of(line), "ver docs");
        assert!(!flat_text(&blocks).contains("example.com"));
        let link = line
            .spans
            .iter()
            .find(|s| s.content.as_ref() == "docs")
            .unwrap();
        assert_eq!(link.style.fg, Some(Color::Cyan));
        assert!(link.style.add_modifier.contains(Modifier::UNDERLINED));
    }

    #[test]
    fn unclosed_emphasis_degrades_without_panic() {
        // `**abierto` sin cerrar: pulldown lo deja como texto literal.
        let blocks = render("texto **sin cerrar", 80);
        let joined = flat_text(&blocks);
        assert!(joined.contains("sin cerrar"));
    }

    #[test]
    fn long_url_is_hard_broken() {
        let url = format!("https://example.com/{}", "a".repeat(120));
        let blocks = render(&url, 40);
        let joined = flat_text(&blocks);
        // Sin pérdida de contenido (los `\n` de rotura se eliminan al unir).
        assert_eq!(joined.replace('\n', ""), url);
    }

    #[test]
    fn horizontal_rule_is_a_bar() {
        let blocks = render("arriba\n\n---\n\nabajo", 20);
        let flat = flat_text(&blocks);
        assert!(flat.contains("────"));
    }

    #[test]
    fn table_joins_cells() {
        let blocks = render("| a | b |\n|---|---|\n| 1 | 2 |", 80);
        let flat = flat_text(&blocks);
        assert!(flat.contains("a │ b"));
        assert!(flat.contains("1 │ 2"));
    }
}
