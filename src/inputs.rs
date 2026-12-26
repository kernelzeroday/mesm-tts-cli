// Input formats: .txt, .md, .epub (zip + container/opf/ncx). Chapters are spine items, preferring TOC (ncx) order.
use anyhow::Context;
use std::io::Read;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Chapter {
    pub title: String,
    pub text: String,
}

pub fn load_chapters(path: &Path) -> anyhow::Result<Vec<Chapter>> {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("epub") => load_epub(path),
        Some("txt") | Some("text") => {
            let text = std::fs::read_to_string(path)?;
            Ok(vec![Chapter {
                title: "text".into(),
                text,
            }])
        }
        Some("md") | Some("markdown") => {
            let raw = std::fs::read_to_string(path)?;
            Ok(vec![Chapter {
                title: "markdown".into(),
                text: strip_markdown(&raw),
            }])
        }
        _ => anyhow::bail!("unsupported format: {} (use .epub, .txt or .md)", path.display()),
    }
}

fn strip_markdown(raw: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut l = line;
        // strip heading markers and blockquotes
        while l.starts_with('#') || l.starts_with('>') {
            l = l.trim_start_matches(['#', '>']).trim_start();
        }
        // links/images -> text
        let mut s = String::new();
        let mut chars = l.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '!' && chars.peek() == Some(&'[') {
                // skip image
                while let Some(c2) = chars.next() {
                    if c2 == ']' {
                        break;
                    }
                }
            } else if c == '[' {
                let mut inner = String::new();
                while let Some(c2) = chars.next() {
                    if c2 == ']' {
                        break;
                    }
                    inner.push(c2);
                }
                s.push_str(&inner);
            } else if c == '(' {
                while let Some(c2) = chars.next() {
                    if c2 == ')' {
                        break;
                    }
                }
            } else if c == '`' || c == '*' || c == '_' {
                continue;
            } else {
                s.push(c);
            }
        }
        out.push_str(&s);
        out.push('\n');
    }
    out
}

fn strip_html(html: &str) -> String {
    let mut s = html.to_string();
    s = regex::Regex::new(r"(?is)<script[^>]*>.*?</script>").unwrap().replace_all(&s, " ").into_owned();
    s = regex::Regex::new(r"(?is)<style[^>]*>.*?</style>").unwrap().replace_all(&s, " ").into_owned();
    s = regex::Regex::new(r"(?i)</(p|div|h[1-6]|li|br)[^>]*>").unwrap().replace_all(&s, "\n").into_owned();
    s = regex::Regex::new(r"(?i)<br[^>]*>").unwrap().replace_all(&s, "\n").into_owned();
    s = regex::Regex::new(r"<[^>]+>").unwrap().replace_all(&s, " ").into_owned();
    let decoded = html_escape_decode(&s);
    let mut lines: Vec<String> = decoded
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    // drop book title repeated as first line handled by caller; keep all here
    lines.retain(|l| l != "Underworld");
    lines.join("\n")
}

fn html_escape_decode(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
}

fn first_heading(html: &str) -> Option<String> {
    let caps = regex::Regex::new(r"(?is)<h[1-6][^>]*>(.*?)</h[1-6]>").unwrap();
    caps.captures(html).map(|c| {
        regex::Regex::new(r"<[^>]+>").unwrap().replace_all(&c[1], " ").split_whitespace().collect::<Vec<_>>().join(" ")
    })
}

fn load_epub(path: &Path) -> anyhow::Result<Vec<Chapter>> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)?;
    // container.xml -> opf path
    let mut opf_path = "OEBPS/content.opf".to_string();
    if let Ok(mut container) = archive.by_name("META-INF/container.xml") {
        let mut xml = String::new();
        container.read_to_string(&mut xml)?;
        if let Some(cap) = regex::Regex::new(r#"full-path="([^"]+)""#).unwrap().captures(&xml) {
            opf_path = cap[1].to_string();
        }
    }
    let mut opf_xml = String::new();
    {
        let mut opf = archive.by_name(&opf_path).with_context(|| format!("opf {opf_path} not found"))?;
        opf.read_to_string(&mut opf_xml)?;
    }
    let base = Path::new(&opf_path)
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let join = |href: &str| -> String {
        if href.starts_with('/') {
            href.trim_start_matches('/').to_string()
        } else if base.is_empty() {
            href.to_string()
        } else {
            format!("{base}/{href}")
        }
    };
    // manifest id -> href
    let mut manifest: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for cap in regex::Regex::new(r#"<item\b[^>]*\bid="([^"]+)"[^>]*\bhref="([^"]+)""#).unwrap().captures_iter(&opf_xml) {
        manifest.insert(cap[1].to_string(), cap[2].to_string());
    }
    for cap in regex::Regex::new(r#"<item\b[^>]*\bhref="([^"]+)"[^>]*\bid="([^"]+)""#).unwrap().captures_iter(&opf_xml) {
        manifest.entry(cap[2].to_string()).or_insert_with(|| cap[1].to_string());
    }
    // TOC (ncx) preferred, else spine
    let mut hrefs: Vec<String> = Vec::new();
    let mut ncx_href: Option<String> = None;
    for cap in regex::Regex::new(r#"<item\b[^>]*\bmedia-type="application/x-dtbncx+xml"[^>]*\bhref="([^"]+)""#).unwrap().captures_iter(&opf_xml) {
        ncx_href = Some(cap[1].to_string());
    }
    if let Some(ncx) = ncx_href {
        if let Ok(mut f) = archive.by_name(&join(&ncx)) {
            let mut xml = String::new();
            if f.read_to_string(&mut xml).is_ok() {
                for cap in regex::Regex::new(r#"<content\b[^>]*\bsrc="([^"]+)""#).unwrap().captures_iter(&xml) {
                    hrefs.push(cap[1].to_string());
                }
            }
        }
    }
    if hrefs.is_empty() {
        for cap in regex::Regex::new(r#"<itemref\b[^>]*\bidref="([^"]+)""#).unwrap().captures_iter(&opf_xml) {
            if let Some(h) = manifest.get(&cap[1]) {
                hrefs.push(h.clone());
            }
        }
    }
    if hrefs.is_empty() {
        anyhow::bail!("epub has no spine or NCX");
    }
    let mut chapters = Vec::new();
    for href in hrefs {
        let clean = href.split('#').next().unwrap_or(&href).to_string();
        let path = join(&clean);
        let mut entry = match archive.by_name(&path) {
            Ok(e) => e,
            Err(_) => continue,
        };
        let mut html = String::new();
        if entry.read_to_string(&mut html).is_err() {
            continue;
        }
        let title = first_heading(&html).unwrap_or_else(|| {
            Path::new(&clean)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("chapter")
                .to_string()
        });
        let text = strip_html(&html);
        // drop the heading itself if it appears as a standalone first line
        let mut lines: Vec<&str> = text.lines().collect();
        if lines.first().map(|l| l.trim() == title.trim()).unwrap_or(false) {
            lines.remove(0);
        }
        let text = lines.join("\n");
        let words = text.split_whitespace().count();
        if words < 30 {
            continue; // cover, title page, copyright, etc.
        }
        chapters.push(Chapter { title, text });
    }
    if chapters.is_empty() {
        anyhow::bail!("no chapters found in epub");
    }
    // Keep only real chapters (Prologue/Epilogue/Chapter N/number-word titles);
    // drop cover, copyright, contents, author bios, ads, etc.
    const NUM_WORDS: &[&str] = &[
        "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
        "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN", "SEVENTEEN",
        "EIGHTEEN", "NINETEEN", "TWENTY", "TWENTY-ONE", "TWENTY-TWO", "TWENTY-THREE",
        "TWENTY-FOUR", "TWENTY-FIVE", "TWENTY-SIX", "TWENTY-SEVEN", "TWENTY-EIGHT",
        "TWENTY-NINE", "THIRTY",
    ];
    let filtered: Vec<Chapter> = chapters
        .iter()
        .filter(|c| {
            let t = c.title.trim().to_uppercase();
            t == "PROLOGUE"
                || t == "EPILOGUE"
                || NUM_WORDS.contains(&t.as_str())
                || t.parse::<usize>().is_ok()
                || t.starts_with("CHAPTER ")
                || t.starts_with("PART ")
        })
        .cloned()
        .collect();
    if filtered.is_empty() {
        Ok(chapters)
    } else {
        Ok(filtered)
    }
}

pub fn select_chapter<'a>(
    chapters: &'a [Chapter],
    sel: Option<&str>,
) -> anyhow::Result<&'a Chapter> {
    match sel {
        None => anyhow::bail!("no chapter selected"),
        Some(s) => {
            if let Ok(n) = s.parse::<usize>() {
                if n == 0 || n > chapters.len() {
                    anyhow::bail!("chapter {n} out of range (1..={})", chapters.len());
                }
                Ok(&chapters[n - 1])
            } else {
                // "chapter 1" -> number-word title ("ONE"), or plain number-word match
                if let Some(num) = s.trim().strip_prefix("chapter ").and_then(|n| n.trim().parse::<usize>().ok()) {
                    const NUM_WORDS: &[&str] = &[
                        "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT",
                        "NINE", "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN",
                        "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN", "TWENTY", "TWENTY-ONE",
                        "TWENTY-TWO", "TWENTY-THREE", "TWENTY-FOUR", "TWENTY-FIVE", "TWENTY-SIX",
                        "TWENTY-SEVEN", "TWENTY-EIGHT", "TWENTY-NINE", "THIRTY",
                    ];
                    let want = NUM_WORDS.get(num).copied().unwrap_or("");
                    if let Some(c) = chapters.iter().find(|c| c.title.eq_ignore_ascii_case(want) || c.title == num.to_string()) {
                        return Ok(c);
                    }
                }
                let needle = s.to_lowercase();
                chapters
                    .iter()
                    .find(|c| c.title.to_lowercase().contains(&needle))
                    .ok_or_else(|| anyhow::anyhow!("no chapter matching '{s}'"))
            }
        }
    }
}
