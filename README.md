# mesm-tts

Tiny Kokoro-distilled TTS with the model embedded in the binary.

- Model: [mesm-tts v4](https://huggingface.co/mesmertech/mesm-tts) `heart` voice — 565 KB `.pdn` model + 209 KB WASM engine, both baked into the executable via `include_bytes!`. No Python, Node, or external model files needed.
- Runtime: Rust + Wasmtime for the `pdn` WASM engine, pure-Rust MP3 encoding (`rump3`), and a Rust port of the misaki-lite/PLX2 G2P frontend.
- Playback: `mpv` (only external dependency, and only for `play`).

## Usage

```sh
mesm-tts text "Hello there." -o hello.mp3
mesm-tts text "Hello there." --play

# Whole EPUB / text / markdown -> MP3
mesm-tts file book.epub -o book.mp3
mesm-tts file notes.md -o notes.mp3

# One chapter only (1-based index, or title / "chapter N")
mesm-tts file book.epub --chapter prologue -o prologue.mp3
mesm-tts file book.epub --chapter "chapter 1" -o chap1.mp3
mesm-tts file book.epub --chapter 3 -o chap3.mp3

# Play without writing a file
mesm-tts play book.epub --chapter 2
mesm-tts play notes.txt

# List chapters
mesm-tts list book.epub
```

Options: `--format mp3|wav` (default `mp3`), `--speed <float>` (default `1.0`).

## Build

```sh
cargo build --release
cp target/release/mesm-tts ~/.local/bin/
```

License: Apache-2.0. Model weights: Apache-2.0 (mesmertech/mesm-tts).
