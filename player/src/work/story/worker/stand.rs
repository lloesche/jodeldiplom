//! Where a song's story stands: done or not, the worker's and the
//! checker's one rule ([`stand`]); to the worker, which step it is at
//! ([`stands_of`]); the plan's job for it ([`job_of`]); and its story's
//! pictures as the queue's icons show them ([`said_of`]).

use std::io;

use super::*;
use crate::core::GaussiansTold;
use crate::work::story::kept::Judged;

/// Where a song's story stands in its folder ([`stand`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stand {
    /// Made: its plan, its pictures, its scenes taken apart, every camera
    /// model's Gaussians and their limits kept.
    Made {
        /// How many pictures it has.
        pictures: u16,
    },
    /// None for good: no timed sung lines, or a plan whose tries all
    /// failed kept.
    NoStory,
    /// Something of it still to make (or to carry onto its lyrics now).
    Owed,
}

/// Where the story of `song` (none: it has no lyrics) stands in its folder
/// `folder`, read only: the one rule of a story finished, the worker's
/// (which acts only on a story owed: [`stands_of`]) and the checker's
/// alike, each building `song` the one way ([`Song::of`] of
/// [`crate::store::song::info`]). An error where what is kept cannot be
/// read now.
pub fn stand(folder: &Path, song: Option<&Song>) -> io::Result<Stand> {
    let Some(song) = song.filter(|s| !s.lines.is_empty()) else {
        return Ok(Stand::NoStory);
    };
    let plan = match crate::work::story::kept::judge(folder, song)? {
        Judged::Current(Kept::Plan(plan)) => *plan,
        Judged::Current(Kept::NoStory(_)) => return Ok(Stand::NoStory),
        Judged::Carry { .. }
        | Judged::TakeOver { .. }
        | Judged::Purge { .. }
        | Judged::Plan { .. } => return Ok(Stand::Owed),
    };
    let then = crate::work::story::kept::plan_lines(folder)?
        .unwrap_or_else(|| crate::store::pieces::views::lines(song));
    let drawing = Drawing::new(PathBuf::new(), (song, &plan, &then), folder)?;
    if !drawing.drawn_checked()? {
        return Ok(Stand::Owed);
    }
    let Some(scenes) = Scenes::read(&folder.join(crate::store::song::SCENES)) else {
        return Ok(Stand::Owed);
    };
    if scenes.scenes.len() != plan.scenes.len() || scenes::check_owed(&scenes)?.is_some() {
        return Ok(Stand::Owed);
    }
    let pictures = u16::try_from(scenes.scenes.len()).unwrap_or(u16::MAX);
    Ok(Stand::Made { pictures })
}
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
    match stand(job.folder(), Some(job.song())) {
        Ok(Stand::Made { .. }) => return Err(StoryFact::Made),
        Ok(Stand::NoStory) => return Err(StoryFact::NoStory),
        Ok(Stand::Owed) => {}
        Err(e) => {
            return Err(StoryFact::NotNow(format!(
                "its story could not be read: {e}"
            )))
        }
    }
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
    // are kept (what [`stand`] reads too).
    match scenes::check_owed(&scenes) {
        Ok(None) => Err(StoryFact::Made),
        Ok(Some(scenes::ScenesOwed::Cut)) | Err(_) => Ok(Stands::Cut(scenes)),
        Ok(Some(scenes::ScenesOwed::Gaussians(maker))) => {
            ask.models.makes(maker).map_err(StoryFact::NotNow)?;
            Ok(Stands::Gaussians(maker, scenes))
        }
        Ok(Some(scenes::ScenesOwed::Limits)) => {
            ask.models.measures().map_err(StoryFact::NotNow)?;
            Ok(Stands::Limits(scenes))
        }
    }
}

/// The plan's job for the song at `path` with `lyrics`, kept in `places`;
/// none for good for a song with no timed sung lines, not now for one
/// that cannot be read now.
fn job_of(path: &Path, lyrics: &Lyrics, places: &Places) -> Result<StoryJob, StoryFact> {
    let unread = || StoryFact::NotNow("its file could not be read".into());
    // Its folder, found once for the job (read for its key where it is not
    // known yet); its title, artist and length as the checker reads them.
    let folder = places.songs.folder(path).ok_or_else(unread)?;
    let info = crate::store::song::info(&folder, path).ok_or_else(unread)?;
    let song = Song::of(&info, path, lyrics);
    if song.lines.is_empty() {
        return Err(StoryFact::NoStory);
    }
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

/// Builds the queue's visual story tooltip payload (`StoryTold` summary +
/// thumbnails and `GaussiansTold` + cached `SCENE_PREVIEW` PNG) from a kept
/// `plan` and `scenes` in `folder`. Shared between [`said_of`] and
/// [`crate::work::status::DisplayPayloadLoader`] so formatting and thumbnail
/// sizing never drift.
pub fn story_payload(folder: &Path, plan: &Plan, scenes: &Scenes) -> (StoryTold, GaussiansTold) {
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
        latest: scenes::load_splat_preview(folder, Some(scenes))
            .ok()
            .flatten(),
        ..scenes::gaussians_told(scenes)
    };
    (StoryTold { said, thumbs }, gaussians)
}

/// `song`'s story's pictures as the queue's icons show them, read once (nothing
/// done: only a plan that stands is shown): its scenes' words as its plan
/// has them (each cut short, all of them too), and its pictures made
/// [`STORY_THUMB_WIDTH`] across; and its scenes in 3D so far
/// ([`scenes::gaussians_told`]), previewed by the cached `SCENE_PREVIEW` PNG
/// ([`scenes::load_splat_preview`]); none where they are not read.
pub(super) fn said_of(song: &StorySong, ask: &Ask) -> Option<(StoryTold, GaussiansTold)> {
    let places = ask.places;
    let lyrics = (places.lyrics)(&song.path).ok()??;
    let job = job_of(&song.path, &lyrics, places).ok()?;
    let Ok(Judged::Current(Kept::Plan(plan))) = job.judge() else {
        return None;
    };
    let then = plan_lines(&job).ok()?;
    let drawing = Drawing::new(song.path.clone(), (job.song(), &plan, &then), job.folder()).ok()?;
    let scenes = drawing.scenes().ok()?;
    Some(story_payload(job.folder(), &plan, &scenes))
}

/// `text` cut to `most` characters, an ellipsis at its end where it was.
fn cut_short(text: &str, most: usize) -> String {
    match text.char_indices().nth(most) {
        Some((at, _)) => format!("{}…", text[..at].trim_end()),
        None => text.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::story::tests::song as sample_song;
    use crate::core::story::{Plan, Scene as PlanScene};
    use crate::core::story_limits::Limits;
    use crate::work::picture::NearMap;
    use crate::work::scenes::splats::{Maker, Splats};
    use crate::work::scenes::{limits, picture_hash, Derived};

    fn sample_plan() -> Plan {
        Plan {
            scenes: vec![
                PlanScene {
                    first_line: 0,
                    prompt: "A warm lantern in the mist".into(),
                },
                PlanScene {
                    first_line: 2,
                    prompt: "A quiet harbour at dusk".into(),
                },
            ],
        }
    }

    fn one_splat(hash: &str) -> Splats {
        Splats {
            picture: hash.into(),
            focal_x: 0.96,
            focal_y: 1.68,
            surface: 1,
            grid: (4, 4),
            means: vec![[0.0, 0.0, 2.0]],
            opacity: vec![1.0],
            scales: vec![[0.01; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]],
            colours: vec![[1, 2, 3]],
        }
    }

    fn sample_limits() -> Limits {
        Limits {
            least: [-4.0, -2.0, -0.05, -0.03, -0.2],
            most: [4.0, 2.0, 0.05, 0.03, 0.2],
            dolly: 0.0,
            rest: 0.01,
            from: 0.02,
        }
    }

    #[test]
    fn a_song_without_lyrics_or_with_its_tries_failed_has_no_story() {
        let dir = jodel_testkit::TempDir::new("story-check-nostory");
        let folder = crate::store::song::SongKey(10).folder(&dir.join("songs"));
        durable::create_dir_all(&folder).unwrap();
        assert_eq!(stand(&folder, None).unwrap(), Stand::NoStory);
        let s = sample_song();
        let untimed = Song {
            lines: Vec::new(),
            ..s.clone()
        };
        assert_eq!(stand(&folder, Some(&untimed)).unwrap(), Stand::NoStory);
        assert_eq!(stand(&folder, Some(&s)).unwrap(), Stand::Owed);
        let failed = Kept::NoStory("tries failed".into());
        crate::work::story::kept::keep(&folder, &s, &failed, None).unwrap();
        assert_eq!(stand(&folder, Some(&s)).unwrap(), Stand::NoStory);
    }
    #[test]
    fn a_story_is_made_only_past_its_last_step() {
        let dir = jodel_testkit::TempDir::new("story-check-six-steps");
        let folder = crate::store::song::SongKey(11).folder(&dir.join("songs"));
        durable::create_dir_all(&folder).unwrap();
        let s = sample_song();
        let plan = sample_plan();
        let owed = || stand(&folder, Some(&s)).unwrap() == Stand::Owed;

        // Step 0: nothing kept -> None.
        assert!(owed());

        // Step 1: STORY_PLAN only -> None.
        crate::work::story::kept::keep(&folder, &s, &Kept::Plan(Box::new(plan.clone())), None)
            .unwrap();
        assert!(owed());

        // Step 2: write fake picture files (intentionally NOT valid PNGs to
        // prove a stand decodes no picture), commit PICTURES + SCENE_SPANS.
        let then = crate::store::pieces::views::lines(&s);
        let drawing = Drawing::new(PathBuf::new(), (&s, &plan, &then), &folder).unwrap();
        let scenes_dir = folder.join(crate::store::song::SCENES);
        durable::create_dir_all(&scenes_dir).unwrap();
        let key = crate::work::scenes::seed_key_now(&folder).unwrap();
        for (index, scene) in plan.scenes.iter().enumerate() {
            let seed = crate::work::story::draw::seed(&key, index);
            let prompt = crate::core::story::picture(&scene.prompt);
            let (w, h) = crate::core::story::SCENE;
            let made = format!(
                "{}\n{seed}\n{w}x{h}\n{prompt}",
                crate::work::story::draw::VERSION
            );
            let name = format!("scene-{index:02}-{}.png", crate::store::cache::name(&made));
            durable::write_atomic(
                &scenes_dir.join(name),
                format!("raw-bytes-{index}").as_bytes(),
            )
            .unwrap();
        }
        drawing.keep().unwrap();
        assert!(owed(), "missing .parts");

        let scenes = drawing.scenes().unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));

        // Step 3: write .parts -> still missing 3D Gaussians.
        for scene in &scenes.scenes {
            let hash = picture_hash(&std::fs::read(&scene.picture).unwrap());
            let parts = Derived {
                picture: hash,
                near: NearMap {
                    width: 2,
                    height: 2,
                    near: vec![1000; 4],
                },
                heads: Vec::new(),
                palette: Vec::new(),
            };
            store.keep(&scene.picture, &parts).unwrap();
        }
        assert!(owed(), "missing 3D");

        // Step 4: partial 3D (only SHARP, missing InfiniSplat) -> None.
        for scene in &scenes.scenes {
            let hash = picture_hash(&std::fs::read(&scene.picture).unwrap());
            Maker::Sharp
                .keep(&scene.picture, &one_splat(&hash))
                .unwrap();
        }
        assert!(owed(), "partial 3D (missing InfiniSplat)");

        // Step 5: both SHARP and InfiniSplat, but missing limits -> None.
        for scene in &scenes.scenes {
            let hash = picture_hash(&std::fs::read(&scene.picture).unwrap());
            Maker::InfiniSplat
                .keep(&scene.picture, &one_splat(&hash))
                .unwrap();
        }
        assert!(owed(), "missing 3D limits");

        // Step 6: write limits for every maker & scene -> Made!
        for scene in &scenes.scenes {
            let hash = picture_hash(&std::fs::read(&scene.picture).unwrap());
            for maker in Maker::ALL {
                limits::keep(maker, &scene.picture, &hash, &sample_limits()).unwrap();
            }
        }
        let made = Stand::Made { pictures: 2 };
        assert_eq!(stand(&folder, Some(&s)).unwrap(), made);
        assert!(!scenes::preview_standing(&folder).unwrap());

        // Commit SCENE_SHARP + SCENE_INFINISPLAT manifests, then SCENE_PREVIEW
        // via commit_preview; verify standing + lockstep invalidation when
        // splats change.
        let pic_paths: Vec<PathBuf> = scenes.scenes.iter().map(|sc| sc.picture.clone()).collect();
        assert!(scenes::kept::commit_gaussians(Maker::Sharp, &folder, &pic_paths).unwrap());
        assert!(scenes::kept::commit_gaussians(Maker::InfiniSplat, &folder, &pic_paths).unwrap());

        let preview_img = image::RgbaImage::from_pixel(4, 3, image::Rgba([10, 20, 30, 255]));
        assert!(scenes::commit_preview(&folder, &preview_img).unwrap());
        assert_eq!(stand(&folder, Some(&s)).unwrap(), made);
        assert!(scenes::preview_standing(&folder).unwrap());

        // Reading cached preview returns the exact pixels with zero GPU work.
        let loaded = scenes::load_splat_preview(&folder, Some(&scenes))
            .unwrap()
            .expect("cached preview");
        assert_eq!(loaded.maker, Maker::Sharp);
        assert_eq!(loaded.index, 1);
        assert_eq!(loaded.of, 2);
        assert_eq!(*loaded.picture, preview_img);

        // Changing a splat and re-committing SCENE_SHARP automatically
        // invalidates SCENE_PREVIEW via its manifest input digest!
        let mut alt_splat = one_splat(&picture_hash(
            &std::fs::read(&scenes.scenes[0].picture).unwrap(),
        ));
        alt_splat.focal_x = 1.25;
        Maker::Sharp
            .keep(&scenes.scenes[0].picture, &alt_splat)
            .unwrap();
        assert!(scenes::kept::commit_gaussians(Maker::Sharp, &folder, &pic_paths).unwrap());
        assert_eq!(stand(&folder, Some(&s)).unwrap(), made);
        assert!(
            !scenes::preview_standing(&folder).unwrap(),
            "changed splat must invalidate SCENE_PREVIEW automatically"
        );
        assert!(scenes::load_splat_preview(&folder, Some(&scenes))
            .unwrap()
            .is_none());
    }
}
