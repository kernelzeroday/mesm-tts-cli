mod g2p;
mod inputs;
mod lexicon;
mod pdn;

use clap::{Parser, Subcommand};
use inputs::{load_chapters, select_chapter};
use std::path::{Path, PathBuf};
use std::process::Command;

static V3_PDN: &[u8] = include_bytes!("assets/v3.pdn");
static V4_PDN: &[u8] = include_bytes!("assets/v4.pdn");
static WASM_BYTES: &[u8] = include_bytes!("assets/pdn_r.wasm");
static PLX2_BYTES: &[u8] = include_bytes!("assets/us.plx2");
static TOKENIZER_JSON: &str = include_str!("assets/tokenizer.json");

#[derive(Parser)]
#[command(name = "mesm-tts", version, about = "Tiny Kokoro-distilled TTS (mesm-tts v3/v4, Heart). Models embedded. Text/EPUB -> MP3 or play via mpv.")]
struct Cli {
    /// Voice model: v3 sounds slightly more natural, v4 is smaller and faster.
    #[arg(long, value_enum, default_value = "v4", global = true)]
    model: Model,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Speak text directly.
    Text {
        text: String,
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "mp3")]
        format: Format,
        #[arg(long)]
        play: bool,
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
    },
    /// Convert a .txt/.md/.epub file. For EPUB, whole book or one chapter.
    File {
        path: PathBuf,
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "mp3")]
        format: Format,
        #[arg(long)]
        play: bool,
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        #[arg(long, value_name = "N|NAME")]
        chapter: Option<String>,
    },
    /// Play a file/chapter via mpv without writing an output file.
    Play {
        path: PathBuf,
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        #[arg(long, value_name = "N|NAME")]
        chapter: Option<String>,
    },
    /// List chapters in an EPUB.
    List { path: PathBuf },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Model {
    V3,
    V4,
}

impl Model {
    fn pdn(self) -> &'static [u8] {
        match self {
            Model::V3 => V3_PDN,
            Model::V4 => V4_PDN,
        }
    }
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Format {
    Mp3,
    Wav,
}

fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.split_whitespace().collect::<Vec<_>>().join(" ").chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if ".!?…".contains(c) {
            let mut j = i + 1;
            while j < chars.len() && "\"”’')]}".contains(chars[j]) {
                j += 1;
            }
            if j < chars.len() && chars[j].is_whitespace() {
                let mut k = j;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                if k < chars.len() {
                    let nc = chars[k];
                    if nc.is_uppercase() || nc.is_ascii_digit() || "\"“(".contains(nc) {
                        let sentence: String = chars[start..j].iter().collect();
                        if !sentence.trim().is_empty() {
                            out.push(sentence.trim().to_string());
                        }
                        start = k;
                        i = k;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    if start < chars.len() {
        let sentence: String = chars[start..].iter().collect();
        if !sentence.trim().is_empty() {
            out.push(sentence.trim().to_string());
        }
    }
    out
}

fn split_phonemes(ps: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = ps.to_string();
    while rest.chars().count() > limit {
        let head: String = rest.chars().take(limit).collect();
        let k = [", ", "; ", ": ", "— ", "… "]
            .iter()
            .map(|p| head.rfind(p).unwrap_or(0))
            .max()
            .unwrap_or(0);
        let cut_chars = if k > limit / 3 {
            k + 1
        } else {
            head.rfind(' ').unwrap_or(0)
        };
        let cut_chars = if cut_chars == 0 { limit } else { cut_chars };
        let cut = rest
            .char_indices()
            .nth(cut_chars)
            .map(|(b, _)| b)
            .unwrap_or(rest.len());
        out.push(rest[..cut].trim().to_string());
        rest = rest[cut..].trim_start().to_string();
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

fn synth_text(
    text: &str,
    model: Model,
    speed: f32,
) -> anyhow::Result<Vec<f32>> {
    let lex = lexicon::Plx2Lex::parse(PLX2_BYTES)?;
    let g2p = g2p::G2P::new(&lex, TOKENIZER_JSON)?;
    let mut engine = pdn::Pdn::new(model.pdn(), WASM_BYTES)?;
    let mut parts: Vec<Vec<f32>> = Vec::new();
    for sentence in split_sentences(text) {
        let ps = g2p.g2p(&sentence);
        if ps.is_empty() {
            continue;
        }
        for piece in split_phonemes(&ps, 500) {
            let ids = g2p.tokenize_phonemes(&piece);
            if ids.len() > 2 {
                parts.push(engine.synth(&ids, speed)?);
            }
        }
    }
    if parts.is_empty() {
        anyhow::bail!("no speechable text");
    }
    // join + level (gain_db 2.4, soft knee above 0.9, as mesm-tts say.mjs)
    let mut y: Vec<f32> = parts.concat();
    let g = 10f32.powf(2.4 / 20.0);
    for v in &mut y {
        let s = *v * g;
        let a = s.abs();
        *v = if a <= 0.9 {
            s
        } else {
            s.signum() * (0.9 + 0.1 * ((a - 0.9) / 0.1).tanh())
        };
    }
    Ok(y)
}

fn write_wav(path: &Path, y: &[f32]) -> anyhow::Result<()> {
    let mut pcm = Vec::with_capacity(y.len() * 2);
    for &v in y {
        pcm.extend_from_slice(
            &((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes(),
        );
    }
    let mut w = std::fs::File::create(path)?;
    use std::io::Write;
    w.write_all(b"RIFF")?;
    w.write_all(&(36 + pcm.len() as u32).to_le_bytes())?;
    w.write_all(b"WAVEfmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?;
    w.write_all(&24000u32.to_le_bytes())?;
    w.write_all(&(24000u32 * 2).to_le_bytes())?;
    w.write_all(&2u16.to_le_bytes())?;
    w.write_all(&16u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&(pcm.len() as u32).to_le_bytes())?;
    w.write_all(&pcm)?;
    Ok(())
}

fn write_mp3(path: &Path, y: &[f32]) -> anyhow::Result<()> {
    let bytes = rump3::encode_all(y, 24000, 1, rump3::EncoderOptions::default())
        .map_err(|e| anyhow::anyhow!("mp3 encode: {e}"))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

fn synth_to_file(text: &str, model: Model, speed: f32, path: &Path, format: Format) -> anyhow::Result<()> {
    let y = synth_text(text, model, speed)?;
    match format {
        Format::Wav => write_wav(path, &y),
        Format::Mp3 => write_mp3(path, &y),
    }
}

fn play_file(path: &Path) -> anyhow::Result<()> {
    let status = Command::new("mpv").arg(path).status()?;
    if !status.success() {
        anyhow::bail!("mpv exited with {status}");
    }
    Ok(())
}

fn default_output(path: &Path, format: Format) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("speech");
    PathBuf::from(format!(
        "{stem}.{}",
        match format {
            Format::Mp3 => "mp3",
            Format::Wav => "wav",
        }
    ))
}

fn resolve_text_for_file(path: &Path, chapter: Option<&str>) -> anyhow::Result<String> {
    let chapters = load_chapters(path)?;
    match chapter {
        Some(_) => Ok(select_chapter(&chapters, chapter)?.text.clone()),
        None => {
            // whole book: skip front matter already filtered; join all chapters
            Ok(chapters.iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join("\n"))
        }
    }
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let model = cli.model;
    match cli.cmd {
        Cmd::Text { text, output, format, play, speed } => {
            if play {
                let tmp = std::env::temp_dir().join(format!(
                    "mesm-tts-{}.{}",
                    std::process::id(),
                    match format {
                        Format::Mp3 => "mp3",
                        Format::Wav => "wav",
                    }
                ));
                synth_to_file(&text, model, speed, &tmp, format)?;
                let r = play_file(&tmp);
                let _ = std::fs::remove_file(&tmp);
                r?;
            } else {
                let out = output.unwrap_or_else(|| PathBuf::from("speech.mp3"));
                synth_to_file(&text, model, speed, &out, format)?;
                println!("{}", out.display());
            }
            Ok(())
        }
        Cmd::File { path, output, format, play, speed, chapter } => {
            let text = resolve_text_for_file(&path, chapter.as_deref())?;
            if play {
                let tmp = std::env::temp_dir().join(format!(
                    "mesm-tts-{}.{}",
                    std::process::id(),
                    match format {
                        Format::Mp3 => "mp3",
                        Format::Wav => "wav",
                    }
                ));
                synth_to_file(&text, model, speed, &tmp, format)?;
                let r = play_file(&tmp);
                let _ = std::fs::remove_file(&tmp);
                r?;
            } else {
                let out = output.unwrap_or_else(|| default_output(&path, format));
                synth_to_file(&text, model, speed, &out, format)?;
                println!("{}", out.display());
            }
            Ok(())
        }
        Cmd::Play { path, speed, chapter } => {
            let text = resolve_text_for_file(&path, chapter.as_deref())?;
            let tmp = std::env::temp_dir().join(format!("mesm-tts-{}.mp3", std::process::id()));
            synth_to_file(&text, model, speed, &tmp, Format::Mp3)?;
            let r = play_file(&tmp);
            let _ = std::fs::remove_file(&tmp);
            r
        }
        Cmd::List { path } => {
            let chapters = load_chapters(&path)?;
            for (i, c) in chapters.iter().enumerate() {
                println!(
                    "{}  {}  ({} words)",
                    i + 1,
                    c.title,
                    c.text.split_whitespace().count()
                );
            }
            Ok(())
        }
    }
}
