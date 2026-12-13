//! Offline, self-contained view of the same captured evidence and layout
//! used for replay. No audio or lyric content is sent to another process.
use super::{diagnose, pcm16, Capture, Lyrics, Part, WAV2VEC2_960H};
use serde_json::{json, Value};
use std::path::Path;

fn parts(items: &[Part]) -> Vec<Value> {
    items
        .iter()
        .map(|p| json!([p.start, p.end, p.text]))
        .collect()
}

fn words(lyrics: &Lyrics) -> Vec<Value> {
    let mut shown = diagnose::labels(lyrics).into_iter();
    lyrics.words().map(|(at,w)|{
        let display=if w.is_timed(){shown.next().flatten()}else{None};
        let line=&lyrics.lines[at.line];
        json!({"word":w.text,"raw":w.raw,"start":w.start,"end":w.end,"confidence":w.confidence,
            "display":display,"supplied":w.source_start,"line":if at.word==0 {line.synced.map(|s|s.start)}else{None}})
    }).collect()
}

fn page(data: Value) -> String {
    // Keep imported text inert even if it contains an HTML end tag.
    include_str!("inspect.html").replace("__REPLAY__", &data.to_string().replace('<', "\\u003c"))
}

pub(super) fn write(
    c: &Capture,
    lyrics: &Lyrics,
    to: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if to.exists() || to.extension().is_none_or(|x| x != "html") {
        return Err("choose a new .html file for private audio and lyrics".into());
    }
    let vocab = WAV2VEC2_960H;
    let track = jodel_lyrics::singing::Track::analyse(&c.voice, &c.pitch);
    let pitch = track.0.iter().map(|f| f.pitch).collect::<Vec<_>>();
    let peaks: Vec<_> = c
        .emissions
        .logp
        .chunks_exact(c.emissions.tokens)
        .enumerate()
        .filter_map(|(i, row)| {
            let (id, score) = row
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != vocab.blank as usize && *k != vocab.separator as usize)
                .max_by(|a, b| a.1.total_cmp(b.1))?;
            let p = score.exp();
            (p >= 0.02).then(|| json!([c.emissions.clock().time(i), vocab.tokens[id], p]))
        })
        .collect();
    let data = json!({"maker":jodel_lyrics::VERSION,"audio":pcm16(&c.voice),"pitch":pitch,"peaks":peaks,
        "parts":parts(&c.transcript.parts),"glimpses":parts(&c.observed()),"words":words(lyrics)});
    durable::write_atomic(to, page(data).as_bytes())?;
    Ok(())
}

#[test]
fn imported_markup_cannot_terminate_the_data_element() {
    let source = "</script><img src=x>";
    let html = page(json!([source]));
    assert!(!html.contains(source));
    assert!(html.contains("\\u003c/script>"));
}
