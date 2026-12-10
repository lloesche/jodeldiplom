//! A song's plan as kept: a piece of the song ([`crate::store::pieces`],
//! `story-plan`), its file `story.<hash>.txt` named by its manifest.
//!
//! It is made from the song's title and artist and its sung lines' text
//! (never their times: [`crate::store::pieces::views::sung_lines`]) by the
//! language model and the prompts ([`super::params`]). It stands while
//! those stand. Lyrics settled anew with other lines keep it unless they
//! are plainly another song's ([`crate::core::story::same`]): its scenes
//! carried onto the new lines, kept again, no model asked. Another song's
//! lyrics purge it, its pictures and their parts with it, and it is planned
//! again.
//!
//! Reading is apart from doing: [`judge`] only reads and says what is to
//! be done ([`Judged`]); [`apply`] does it (the story's worker alone). A
//! file that cannot be read now is an error, never a reason to plan again.
//!
//! A plan kept before manifests (`story.txt`) is taken over as it is where
//! it still stands by the rule it was kept by (what it was asked, hashed);
//! one left beside a manifest goes.

use std::io;
use std::path::Path;

use crate::core::story::{same, Song};
use crate::store::cache::{self, STORY_PLAN as SCHEMA};
use crate::store::mover;
use crate::store::pieces::registry::{
    LYRICS_TEXT, PICTURES, SCENE_LAYERS, SCENE_SPANS, STORY_PLAN,
};
use crate::store::pieces::views::{lines, SongWorld, SUNG_LINES};
use crate::store::pieces::{self, check, commit, view, Digest, Manifest, Source, State, Why};
use crate::work::scenes::splats::Maker;

use super::Kept;

/// The fingerprints of the plan's inputs for `song` in its folder
/// `folder`, in the piece's order ([`check::digests`]).
pub fn digests(folder: &Path, song: &Song) -> io::Result<Vec<Option<Digest>>> {
    check::digests(
        crate::store::pieces::registry::piece(STORY_PLAN),
        &SongWorld::of(folder).song(song),
    )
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

/// Where a song's plan stands, read and not yet acted on ([`apply`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Judged {
    /// It stands: kept as it is.
    Current(Kept),
    /// Its lyrics' lines changed and are still the song's: to be kept again
    /// carried onto them (how alike they are, said).
    Carry {
        /// The plan carried.
        kept: Kept,
        /// How alike the lines are ([`same::likeness`]).
        likeness: f64,
    },
    /// Its lyrics are another song's now: the story to be purged.
    Purge {
        /// How alike the lines are.
        likeness: f64,
    },
    /// A plan kept without a manifest that stands: to be taken over (how it
    /// was kept, said).
    TakeOver {
        /// The plan.
        kept: Kept,
        /// How it was kept.
        how: &'static str,
    },
    /// To be planned; where no plan was kept at all, the pictures on disk
    /// that go once it is drawn again.
    Plan {
        /// Those pictures.
        orphans: usize,
    },
}

/// Where the plan of `song` in its folder `folder` stands, only read. An
/// error where a file could not be read now, or an input of the plan is not
/// to be had now (waiting: never planned again for that).
pub fn judge(folder: &Path, song: &Song) -> io::Result<Judged> {
    let digests = digests(folder, song)?;
    let Some(manifest) = commit::read(folder, STORY_PLAN)? else {
        return without_manifest(folder, song);
    };
    let Some((then, kept)) = output(folder, &manifest)? else {
        return Ok(Judged::Plan { orphans: 0 });
    };
    let lines_only = [Why::Input(Source::Piece(LYRICS_TEXT), SUNG_LINES)];
    Ok(
        match check::judge(
            crate::store::pieces::registry::piece(STORY_PLAN),
            Some(&manifest),
            &digests,
        ) {
            State::Current => Judged::Current(kept),
            State::Stale(why) if why == lines_only => {
                let now = lines(song);
                let likeness = same::likeness(&then, &now);
                if !same::same_song(&then, &now) {
                    Judged::Purge { likeness }
                } else {
                    let kept = match kept {
                        Kept::Plan(plan) => match same::carry(&plan, &then, &now) {
                            Some(carried) => Kept::Plan(Box::new(carried)),
                            None => return Ok(Judged::Plan { orphans: 0 }),
                        },
                        none => none,
                    };
                    Judged::Carry { kept, likeness }
                }
            }
            State::Waiting(input) => {
                return Err(io::Error::other(format!(
                    "its {input} is not to be had now"
                )))
            }
            State::Stale(_) | State::Missing => Judged::Plan { orphans: 0 },
        },
    )
}

/// Where a plan with no manifest stands: a `story.txt` that stands by the
/// rule it was kept by is taken over; else it is planned, the pictures on
/// disk counted.
fn without_manifest(folder: &Path, song: &Song) -> io::Result<Judged> {
    // Its manifest damaged: the plan it named (the newest plan file) taken
    // over where it is still the song's, never planned again for that.
    if matches!(commit::found(folder, STORY_PLAN), commit::Found::Damaged) {
        if let Some(judged) = named_by_the_damaged(folder, song)? {
            return Ok(judged);
        }
    }
    match mover::read(&folder.join(crate::store::song::STORY)) {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            if let Some(kept) = legacy_from_text(&text, &legacy_asked(song)) {
                let how = "story.txt, made story 9";
                return Ok(Judged::TakeOver { kept, how });
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let scenes = folder.join(crate::store::song::SCENES);
    let orphans = (mover::names(&scenes).iter())
        .filter(|n| n.ends_with(".png"))
        .count();
    Ok(Judged::Plan { orphans })
}

/// The newest plan file in `folder` (what a damaged manifest named, most
/// likely), to be taken over where its lines are the song's (carried onto
/// them where only the same song's); none where there is none, or it is
/// another song's.
fn named_by_the_damaged(folder: &Path, song: &Song) -> io::Result<Option<Judged>> {
    let pieces::Outputs::Files([output]) =
        crate::store::pieces::registry::piece(STORY_PLAN).outputs
    else {
        unreachable!("the story's plan is one file");
    };
    let Some(name) = crate::store::pieces::single::newest(folder, output)? else {
        return Ok(None);
    };
    let Some(bytes) = crate::store::pieces::single::file(folder, &name)? else {
        return Ok(None);
    };
    let Some((then, kept)) = String::from_utf8(bytes).ok().and_then(|t| from_text(&t)) else {
        return Ok(None);
    };
    let how = "the plan its damaged manifest named";
    let now = lines(song);
    if then == now {
        return Ok(Some(Judged::TakeOver { kept, how }));
    }
    if !same::same_song(&then, &now) {
        return Ok(None);
    }
    Ok(match kept {
        Kept::Plan(plan) => same::carry(&plan, &then, &now).map(|carried| Judged::TakeOver {
            kept: Kept::Plan(Box::new(carried)),
            how,
        }),
        none => Some(Judged::TakeOver { kept: none, how }),
    })
}

/// Does what `judged` says for the plan of `song` in its folder `folder`
/// (the song's `name` for the trace): what is kept for it now; none where
/// it is to be planned.
pub fn apply(folder: &Path, song: &Song, judged: Judged, name: &str) -> io::Result<Option<Kept>> {
    match judged {
        Judged::Current(kept) => {
            // A plan kept before manifests, left beside one: it goes, so
            // nothing ever takes it over again.
            let _ = mover::remove(&folder.join(crate::store::song::STORY));
            Ok(Some(kept))
        }
        Judged::Carry { kept, likeness } => {
            keep(folder, song, &kept, None)?;
            let doubt = if likeness < same::DOUBTFUL {
                " (few of its words as before: kept all the same)"
            } else {
                ""
            };
            crate::trace::note(format_args!(
                "story: {name}: its plan carried onto its lyrics settled anew, \
                 {likeness:.2} alike{doubt}"
            ));
            Ok(Some(kept))
        }
        Judged::TakeOver { kept, how } => {
            keep(folder, song, &kept, Some(how))?;
            crate::trace::note(format_args!("story: {name}: its plan taken over"));
            Ok(Some(kept))
        }
        Judged::Purge { likeness } => {
            let scenes = folder.join(crate::store::song::SCENES);
            let pictures = (mover::names(&scenes).iter())
                .filter(|n| n.ends_with(".png"))
                .count();
            crate::trace::note(format_args!(
                "story: {name}: its lyrics are another song's now ({likeness:.2} alike): \
                 its story and its {pictures} pictures purged, planned again"
            ));
            purge(folder)?;
            Ok(None)
        }
        Judged::Plan { orphans } => {
            if orphans > 0 {
                crate::trace::note(format_args!(
                    "story: {name}: no plan kept: its {orphans} pictures go once it is \
                     planned and drawn again"
                ));
            }
            Ok(None)
        }
    }
}

/// The lines and plan of `manifest`'s output, in `folder`: none where it
/// is not one this player reads; an error where it could not be read now.
fn output(folder: &Path, manifest: &Manifest) -> io::Result<Option<(Vec<String>, Kept)>> {
    let Some(first) = manifest.outputs.first() else {
        return Ok(None);
    };
    let bytes = match mover::read(&folder.join(&first.name)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        bytes => bytes?,
    };
    Ok(String::from_utf8(bytes).ok().and_then(|t| from_text(&t)))
}

/// The lines the plan kept in `folder` was made from (or carried onto), as
/// its file holds them: what its scenes' first lines are numbered in. None
/// where no plan is committed; an error where it cannot be read now.
pub fn plan_lines(folder: &Path) -> io::Result<Option<Vec<String>>> {
    let Some(manifest) = commit::read(folder, STORY_PLAN)? else {
        return Ok(None);
    };
    Ok(output(folder, &manifest)?.map(|(lines, _)| lines))
}

/// The plan committed in `folder` and the lines it was made from (or
/// carried onto), as its file holds them, only read (nothing judged: the
/// Story tab shows it as kept). None where no plan is committed; an error
/// where it cannot be read now.
pub fn read_kept(folder: &Path) -> io::Result<Option<(Vec<String>, Kept)>> {
    let Some(manifest) = commit::read(folder, STORY_PLAN)? else {
        return Ok(None);
    };
    output(folder, &manifest)
}

/// Commits `kept`, made for `song`, as the song's plan in `folder` (taken
/// over as `adopted` says, if it was); the plan kept before manifests goes
/// once it is.
pub fn keep(folder: &Path, song: &Song, kept: &Kept, adopted: Option<&str>) -> io::Result<()> {
    let piece = crate::store::pieces::registry::piece(STORY_PLAN);
    let mut staging = commit::begin(folder, piece, &digests(folder, song)?);
    let pieces::Outputs::Files([output]) = piece.outputs else {
        unreachable!("the story's plan is one file");
    };
    staging.write(output, to_text(&lines(song), kept).as_bytes())?;
    if let Some(how) = adopted {
        staging.adopted(how);
    }
    staging.commit()?;
    let _ = mover::remove(&folder.join(crate::store::song::STORY));
    Ok(())
}

/// The story of the song's folder `folder` forgotten: its plan, and its
/// pictures, their parts, their Gaussians (every maker's, their files and
/// their manifests together) and their description (the pictures' seeds
/// stay).
pub fn purge(folder: &Path) -> io::Result<()> {
    let makers = &Maker::ALL;
    // Downstream first: no manifest is left naming what is gone.
    let gaussians = makers.iter().map(|m| m.piece());
    for id in gaussians.chain([SCENE_LAYERS, SCENE_SPANS, PICTURES, STORY_PLAN]) {
        commit::remove(folder, id)?;
    }
    let _ = mover::remove(&folder.join(crate::store::song::STORY));
    let scenes = folder.join(crate::store::song::SCENES);
    let endings: Vec<String> = (["png", "parts"].into_iter())
        .chain(makers.iter().map(|m| m.extension()))
        .map(|x| format!(".{x}"))
        // Each maker's Gaussians' limits too.
        .chain(makers.iter().map(|m| format!(".{}-limits", m.extension())))
        .collect();
    for name in mover::names(&scenes) {
        let drawn = endings.iter().any(|x| name.ends_with(x.as_str()));
        if drawn || name == crate::work::scenes::FILE {
            let _ = mover::remove(&scenes.join(name));
        }
    }
    Ok(())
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
