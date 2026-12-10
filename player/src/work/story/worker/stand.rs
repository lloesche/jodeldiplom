//! Where a song's story stands as the worker looks at it ([`stands_of`]),
//! the plan's job for it ([`job_of`]), and its story's pictures as the
//! queue's icons show them ([`said_of`]).

use super::*;
use crate::core::GaussiansTold;
use crate::work::story::kept::Judged;

/// Where `song`'s story stands, looking at what is kept in the places
/// `ask` has alone: to plan, to draw, to take apart, to make into a camera
/// model's Gaussians, to measure their limits; or how it ends (`Err`): made
/// (every one of those kept), none for good (no lyrics, no timed sung
/// lines, or every try of a step failed), or not now (its lyrics, its file,
/// its plan or its scenes not read now: never planned again for that; or a
/// model its 3D owes not there now). The one place
/// a plan judged is acted on ([`StoryJob::kept`]).
pub(super) fn stands_of(song: &StorySong, ask: &Ask) -> Result<Stands, StoryFact> {
    let places = ask.places;
    let lyrics = (places.lyrics)(&song.path).map_err(StoryFact::NotNow)?;
    let lyrics = lyrics.ok_or(StoryFact::NoStory)?;
    let job = job_of(&song.path, &lyrics, places)?;
    let plan = match job.kept().map_err(StoryFact::NotNow)? {
        Some(Kept::Plan(plan)) => *plan,
        Some(Kept::NoStory(_)) => return Err(StoryFact::NoStory),
        None => return Ok(Stands::Plan(job)),
    };
    let then = plan_lines(&job).map_err(StoryFact::NotNow)?;
    let drawing = Drawing::new(song.path.clone(), (job.song(), &plan, &then), job.folder())
        .map_err(|e| StoryFact::NotNow(format!("its pictures' seeds could not be read: {e}")))?;
    // What was drawn for it before manifests, taken over (nothing drawn
    // again for that).
    drawing.adopt().map_err(StoryFact::NotNow)?;
    if !drawing.drawn() {
        if drawing.to_encode() > 0 {
            return Ok(Stands::Encode(drawing));
        }
        // Every picture there, described for other spans (its words timed
        // anew): described again, no model asked.
        drawing.keep().map_err(StoryFact::NotNow)?;
    }
    let scenes = drawing.scenes().map_err(StoryFact::NotNow)?;
    // Made once its parts, every camera model's Gaussians and their limits
    // are kept; what is owed of them alone made (nothing drawn or taken
    // apart again for it), not now where it cannot be made now.
    match scenes::taken_apart(&scenes, &places.scenes) {
        Ok(true) => match super::cut::owed(ask, scenes, None) {
            Ok(Some(stand)) => Ok(stand),
            Ok(None) => Err(StoryFact::Made),
            Err(why) => Err(StoryFact::NotNow(why)),
        },
        Ok(false) | Err(_) => Ok(Stands::Cut(scenes)),
    }
}

/// The plan's job for the song at `path` with `lyrics`, kept in `places`;
/// none for good for a song with no timed sung lines, not now for one
/// that cannot be read now.
fn job_of(path: &Path, lyrics: &Lyrics, places: &Places) -> Result<StoryJob, StoryFact> {
    let info = jodel_playback::source::probe(path)
        .map_err(|e| StoryFact::NotNow(format!("its file could not be read: {e}")))?;
    let song = Song::of(&info, lyrics);
    if song.lines.is_empty() {
        return Err(StoryFact::NoStory);
    }
    // Its folder, found once for the job (read for its key where it is not
    // known yet).
    let folder = (places.songs.folder(path))
        .ok_or_else(|| StoryFact::NotNow("its file could not be read".into()))?;
    Ok(StoryJob::new(path.to_owned(), song, folder))
}

/// The lines `job`'s plan was made from (or carried onto), as kept; those
/// of its song now where none is kept yet; why not where they cannot be
/// read now.
pub(super) fn plan_lines(job: &StoryJob) -> Result<Vec<String>, String> {
    let kept = crate::work::story::kept::plan_lines(job.folder())
        .map_err(|e| format!("its plan could not be read: {e}"))?;
    Ok(kept.unwrap_or_else(|| crate::store::pieces::views::lines(job.song())))
}

/// The most characters a scene's words take in [`said_of`].
const SCENE_CHARS: usize = 110;
/// The most characters [`said_of`] says in all.
const SAID_CHARS: usize = 900;

/// `song`'s story's pictures as the queue's icons show them, read once (nothing
/// done: only a plan that stands is shown): its scenes' words as its plan
/// has them (each cut short, all of them too), and its pictures made
/// [`STORY_THUMB_WIDTH`] across; and its scenes in 3D so far
/// ([`scenes::gaussians_told`]), previewed by the latest kept
/// ([`scenes::kept_preview`]: made in an earlier run, none in memory);
/// none where they are not read.
pub(super) fn said_of(song: &StorySong, ask: &Ask) -> Option<(StoryTold, GaussiansTold)> {
    let places = ask.places;
    let lyrics = (places.lyrics)(&song.path).ok()??;
    let job = job_of(&song.path, &lyrics, places).ok()?;
    let Ok(Judged::Current(Kept::Plan(plan))) = job.judge() else {
        return None;
    };
    let mut said = String::new();
    for (k, scene) in plan.scenes.iter().enumerate() {
        let line = format!("{}. {}", k + 1, cut_short(scene.prompt.trim(), SCENE_CHARS));
        if said.chars().count() + line.chars().count() > SAID_CHARS {
            said.push('…');
            break;
        }
        if !said.is_empty() {
            said.push('\n');
        }
        said.push_str(&line);
    }
    let then = plan_lines(&job).ok()?;
    let drawing = Drawing::new(song.path.clone(), (job.song(), &plan, &then), job.folder()).ok()?;
    let scenes = drawing.scenes().ok()?;
    let thumbs = (scenes.scenes.iter())
        .filter_map(|s| {
            let bytes = std::fs::read(crate::store::mover::locate(&s.picture)).ok()?;
            let picture = image::load_from_memory(&bytes).ok()?;
            let (w, h) = (picture.width().max(1), picture.height());
            let high = (u64::from(STORY_THUMB_WIDTH) * u64::from(h) / u64::from(w)).max(1);
            Some(Arc::new(
                picture
                    .thumbnail_exact(STORY_THUMB_WIDTH, high as u32)
                    .to_rgba8(),
            ))
        })
        .collect();
    let gaussians = GaussiansTold {
        latest: scenes::kept_preview(&scenes, ask.preview),
        ..scenes::gaussians_told(&scenes)
    };
    Some((StoryTold { said, thumbs }, gaussians))
}

/// `text` cut to `most` characters, an ellipsis at its end where it was.
fn cut_short(text: &str, most: usize) -> String {
    match text.char_indices().nth(most) {
        Some((at, _)) => format!("{}…", text[..at].trim_end()),
        None => text.to_owned(),
    }
}
