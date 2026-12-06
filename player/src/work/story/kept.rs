//! A song's plan as kept: a piece of the song ([`crate::store::pieces`],
//! `story-plan`), its file `story.<hash>.txt` named by its manifest.
//!
//! It is made from the song's title and artist and its sung lines' text
//! (never their times: [`sung_lines`]) by the language model and the
//! prompts ([`super::params`]). It stands while those stand. Lyrics
//! settled anew with other lines keep it where they are roughly the same
//! song's ([`crate::core::story::same`]): its scenes carried onto the new
//! lines, kept again, no model asked. Another song's lyrics purge it, its
//! pictures and their parts with it, and it is planned again.
//!
//! A plan kept before manifests (`story.txt`) is taken over as it is where
//! it still stands by the rule it was kept by (what it was asked, hashed),
//! once ([`take_over`]).

use std::io;
use std::path::Path;

use crate::core::story::{same, Song};
use crate::store::cache::{self, STORY_PLAN as SCHEMA};
use crate::store::mover;
use crate::store::pieces::registry::{LYRICS_TEXT, STORY_PLAN, SUNG_LINES, TITLE_ARTIST};
use crate::store::pieces::{
    self, check, commit, view, Digest, Manifest, Piece, State, ViewBytes, Why,
};

use super::Kept;

/// The story's plan's piece.
pub fn piece() -> &'static Piece {
    pieces::find(&pieces::PIECES, STORY_PLAN).expect("the story's plan is a piece")
}

/// The song's sung lines' text, in order: what a plan is made from and
/// kept with.
pub fn lines(song: &Song) -> Vec<String> {
    song.lines.iter().map(|l| l.text.clone()).collect()
}

/// The view of the song's title and artist.
pub fn title_artist(song: &Song) -> ViewBytes {
    ViewBytes::new(&TITLE_ARTIST)
        .text("title", &song.title)
        .text("artist", &song.artist)
}

/// The view of the song's sung lines: their text and order, no times.
pub fn sung_lines(song: &Song) -> ViewBytes {
    ViewBytes::new(&SUNG_LINES).texts("lines", &lines(song))
}

/// The fingerprints of the plan's inputs for `song`, in the piece's order:
/// its title and artist, its sung lines, the language model.
pub fn digests(song: &Song) -> Vec<Option<Digest>> {
    vec![
        Some(title_artist(song).digest()),
        Some(sung_lines(song).digest()),
        Digest::sha256(crate::work::story_models::LANGUAGE_SHA256),
    ]
}

/// What starts the line of the lines a plan was made from.
const LINES: &str = "lines";
/// The line before its plan.
const PLAN: &str = "plan";
/// What starts the line of why there is none.
const NONE: &str = "none";

/// A plan's file: its header, the `lines` it was made from (their count,
/// then a line each, `- <text>`), then `plan` and the plan as JSON, or
/// `none` and why.
pub fn to_text(lines: &[String], kept: &Kept) -> String {
    let mut body = format!("{LINES} {}\n", lines.len());
    for line in lines {
        body += &format!("- {}\n", view::escape(line));
    }
    body += &match kept {
        Kept::Plan(plan) => format!("{PLAN}\n{}\n", plan.to_json()),
        Kept::NoStory(why) => format!("{NONE} {}\n", why.replace('\n', " ")),
    };
    SCHEMA.wrap(&body)
}

/// The lines a plan's file `text` was made from, and what it keeps; none
/// for another schema's or version's.
pub fn from_text(text: &str) -> Option<(Vec<String>, Kept)> {
    let body = SCHEMA.body(text)?;
    let (first, mut rest) = body.split_once('\n')?;
    let count: usize = first.strip_prefix(&format!("{LINES} "))?.parse().ok()?;
    let mut lines = Vec::with_capacity(count);
    for _ in 0..count {
        let (line, after) = rest.split_once('\n')?;
        lines.push(view::unescape(line.strip_prefix("- ")?)?);
        rest = after;
    }
    if let Some(json) = rest.strip_prefix(&format!("{PLAN}\n")) {
        let plan = crate::core::story::Plan::from_json(json).ok()?;
        return Some((lines, Kept::Plan(Box::new(plan))));
    }
    let why = rest.strip_prefix(&format!("{NONE} "))?;
    Some((lines, Kept::NoStory(why.trim_end_matches('\n').to_owned())))
}

/// The plan of the song's folder `folder` committed for `song` with its
/// inputs' views `digests`: as it is where it stands; carried onto the
/// lines now where only they changed and are the same song's (kept again);
/// none where it is to be planned (another song's lines purge it first).
pub fn read(folder: &Path, song: &Song, digests: &[Option<Digest>], name: &str) -> Option<Kept> {
    let manifest = commit::read(folder, STORY_PLAN).or_else(|| take_over(folder, song, digests))?;
    let (then, kept) = output(folder, &manifest)?;
    let lines_only = [Why::Input(LYRICS_TEXT.0.to_owned(), SUNG_LINES.label())];
    match check::judge(piece(), Some(&manifest), digests) {
        State::Current => Some(kept),
        State::Stale(why) if why == lines_only => {
            let now = lines(song);
            if !same::same_song(&then, &now) {
                crate::trace::note(format_args!(
                    "story: {name}: its lyrics are another song's now ({:.2} alike): \
                     its story and pictures purged, planned again",
                    same::likeness(&then, &now)
                ));
                purge(folder);
                return None;
            }
            let kept = match kept {
                Kept::Plan(plan) => Kept::Plan(Box::new(same::carry(&plan, &then, &now)?)),
                none => none,
            };
            match keep(folder, song, digests, &kept, None) {
                Ok(()) => crate::trace::note(format_args!(
                    "story: {name}: its plan carried onto its lyrics settled anew"
                )),
                Err(e) => crate::trace::note(format_args!("story: {name}: not kept: {e}")),
            }
            Some(kept)
        }
        _ => None,
    }
}

/// The lines and plan of `manifest`'s output, in `folder`.
fn output(folder: &Path, manifest: &Manifest) -> Option<(Vec<String>, Kept)> {
    let file = folder.join(&manifest.outputs.first()?.name);
    from_text(&String::from_utf8(mover::read(&file).ok()?).ok()?)
}

/// Commits `kept`, made for `song` from `digests`, as the song's plan in
/// `folder` (taken over as `adopted` says, if it was); the plan kept
/// before manifests goes once it is.
pub fn keep(
    folder: &Path,
    song: &Song,
    digests: &[Option<Digest>],
    kept: &Kept,
    adopted: Option<&str>,
) -> io::Result<()> {
    let mut staging = commit::begin(folder, piece(), digests);
    staging.write("story", "txt", to_text(&lines(song), kept).as_bytes())?;
    if let Some(how) = adopted {
        staging.adopted(how);
    }
    staging.commit()?;
    let _ = mover::remove(&folder.join(crate::store::song::STORY));
    Ok(())
}

/// The story of the song's folder `folder` forgotten: its plan, and its
/// pictures, their parts and their description (the pictures' seeds stay).
pub fn purge(folder: &Path) {
    let _ = commit::remove(folder, STORY_PLAN);
    let _ = mover::remove(&folder.join(crate::store::song::STORY));
    let scenes = folder.join(crate::store::song::SCENES);
    for name in mover::names(&scenes) {
        let drawn = [".png", ".parts"].iter().any(|x| name.ends_with(x));
        if drawn || name == crate::work::scenes::FILE {
            let _ = mover::remove(&scenes.join(name));
        }
    }
}

/// What a plan kept before manifests (`story.txt`, made by [`super::VERSION`]
/// 9 and named by what it was asked) holds, where it was asked `asked`.
pub fn legacy_from_text(text: &str, asked: &str) -> Option<Kept> {
    let schema = cache::Schema::cache(SCHEMA.name, 9);
    let body = schema.body(text)?;
    let (made, rest) = body.split_once('\n')?;
    let (was, rest) = rest.split_once('\n')?;
    if made != "made story 9" || was != format!("asked {asked}") {
        return None;
    }
    if let Some(json) = rest.strip_prefix("plan\n") {
        let plan = crate::core::story::Plan::from_json(json).ok()?;
        return Some(Kept::Plan(Box::new(plan)));
    }
    let why = rest.strip_prefix("none ")?;
    Some(Kept::NoStory(why.trim_end_matches('\n').to_owned()))
}

/// What a plan kept before manifests was named by for `song`: the hash of
/// step 1's words, step 2's before the scenes, the tries, the temperature,
/// the most scenes and the rooms (the rule it was kept by).
pub fn legacy_asked(song: &Song) -> String {
    use crate::core::story::{ask, MOST_SCENES};
    cache::name(&format!(
        "{} {} {MOST_SCENES} {} {}\n{}\n{}",
        super::TRIES,
        super::TEMPERATURE,
        super::MOST_THOUGHT,
        super::MOST_ANSWER,
        ask::split(song),
        ask::BOARD,
    ))
}

/// The plan of the song's folder `folder` kept before manifests
/// (`story.txt`) taken over, where it stands for `song` by the rule it was
/// kept by: committed as it is, with its lines now; its manifest. None
/// where there is none, or it does not stand (it is planned again).
pub fn take_over(folder: &Path, song: &Song, digests: &[Option<Digest>]) -> Option<Manifest> {
    let file = folder.join(crate::store::song::STORY);
    let text = String::from_utf8(mover::read(&file).ok()?).ok()?;
    let kept = legacy_from_text(&text, &legacy_asked(song))?;
    keep(
        folder,
        song,
        digests,
        &kept,
        Some("story.txt, made story 9"),
    )
    .ok()?;
    crate::trace::note(format_args!(
        "story: {}: its plan taken over",
        folder.display()
    ));
    commit::read(folder, STORY_PLAN)
}
