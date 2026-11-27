mod agent;
mod app;
mod config;
mod gguf;
mod manager;
mod markdown;
mod provider;
mod resources;
mod server;
mod state;
mod tools;
mod tui;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "smallm",
    version,
    about = "TUI para modelos locales (Ollama / llama.cpp)"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Lista los modelos locales detectados
    Models,
    /// Corre benchmarks locales de los modelos
    Bench,
    /// Muestra la ruta de configuración (y la crea con valores por defecto si no existe)
    Config,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();
    match cli.command {
        Some(Command::Models) => cmd_models().await,
        Some(Command::Bench) => cmd_bench(),
        Some(Command::Config) => cmd_config(),
        None => tui::run().await,
    }
}

async fn cmd_models() -> anyhow::Result<()> {
    let config = config::Config::load()?;
    let mut app = app::App::new(config);
    app.refresh_models().await;

    if app.models.is_empty() {
        println!("No se detectaron modelos locales.");
        println!("- Ollama: `ollama serve` y luego `ollama pull <modelo>`.");
        println!(
            "- llama.cpp: coloca tus .gguf en {}",
            config::expand_tilde(&app.config.llamacpp.models_dir).display()
        );
        return Ok(());
    }

    for m in &app.models {
        let size = m
            .size_bytes
            .map(|s| format!("{:.1} MB", s as f64 / 1_048_576.0))
            .unwrap_or_else(|| "?".to_string());
        let mut caps = Vec::new();
        if m.supports_tools {
            caps.push("tools");
        }
        if m.supports_thinking {
            caps.push("thinking");
        }
        let caps = if caps.is_empty() {
            String::new()
        } else {
            format!(" [{}]", caps.join(","))
        };
        println!("[{}] {} ({}){}", m.kind.label(), m.name, size, caps);
    }
    Ok(())
}

fn cmd_bench() -> anyhow::Result<()> {
    println!("Benchmarks: Fase 5 (TTFT, tokens/seg, memoria, tool-calling).");
    Ok(())
}

fn cmd_config() -> anyhow::Result<()> {
    let path = config::Config::path();
    if !path.exists() {
        config::Config::default().save()?;
        println!(
            "Config creada con valores por defecto en: {}",
            path.display()
        );
    } else {
        println!("Config existente en: {}", path.display());
    }
    Ok(())
}
