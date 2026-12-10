//! How far karaoke's camera may move in a scene's Gaussians, each way of
//! each of its moves ([`Limits`]): measured once as the song is prepared,
//! from the picture's own camera ([`DOLLY`]), right after a maker's
//! Gaussians of the scene are made (or, for those made before, in a turn
//! of their own that loads no model), on the story worker's own device
//! (`crate::gui::backdrop::splats::quality`, through [`Measure`]); kept
//! beside the picture, a file a maker (`<picture>.sharp-limits`,
//! `<picture>.infinisplat-limits`: [`file`]).
//!
//! What a file holds stands for the Gaussians of one maker's version made
//! of one picture, measured by one measure: [`MEASURE`], what made the
//! Gaussians ([`Maker::version`]) and the picture's hash are in it, each
//! compared as it is read ([`read`]). A measure changed raises [`MEASURE`]:
//! every scene is measured again, its Gaussians and picture left as they
//! are (only this file is written). Gaussians made again (by another
//! version, or of a picture drawn again) are measured again with them.

use std::path::{Path, PathBuf};

use super::job::hash_of;
use super::splats::{Maker, Splats};
use super::{SceneStore, Scenes};
use crate::core::story_limits::Limits;
use crate::store::cache::SCENE_LIMITS;
use crate::store::mover;

/// What measures the limits: the quality's measure of a frame and the
/// sweep that steps the camera out each way
/// (`crate::gui::backdrop::splats::quality`,
/// [`crate::core::story_limits::sweep`]), from the move in [`DOLLY`].
/// Raised whenever any of them changes what it finds: every scene's limits
/// are measured again, nothing else is made again.
pub const MEASURE: &str = "quality-2";

/// The move in karaoke's limits are measured at ([`Limits::dolly`]): none,
/// the picture's own camera's, each move stepped from there on its own.
/// Part of the measure ([`MEASURE`]).
pub const DOLLY: f32 = 0.0;

/// A scene to measure: whose Gaussians, them (as kept), the scene's
/// subjects (the picture's shares, the largest first).
pub struct Measuring<'a> {
    /// Whose.
    pub maker: Maker,
    /// The Gaussians, as kept.
    pub splats: &'a Splats,
    /// The scene's subjects.
    pub subjects: &'a [[f32; 2]],
}

/// What measures a scene's limits on the GPU (the story worker's device);
/// why not where it cannot.
pub type Measure = std::sync::Arc<dyn Fn(&Measuring<'_>) -> Result<Limits, String> + Send + Sync>;

/// `l` in a line as the screen says it, each move's least then most: its
/// turn and tip (degrees), across and down or up (shares of the picture),
/// out or in (a share of the way to the middle depth).
pub fn said(l: &Limits) -> String {
    use crate::core::story_limits::Axis;
    let (turn, tip, across, upright, inward) = (
        l.of(Axis::Turn),
        l.of(Axis::Tip),
        l.of(Axis::Across),
        l.of(Axis::Upright),
        l.of(Axis::In),
    );
    format!(
        "turn {:+.1}°/{:+.1}°  tip {:+.1}°/{:+.1}°  across {:+.3}/{:+.3}  down/up {:+.3}/{:+.3}  out/in {:+.2}/{:+.2}",
        turn.0, turn.1, tip.0, tip.1, across.0, across.1, upright.0, upright.1, inward.0, inward.1
    )
}

/// The limits' file of `maker`'s Gaussians of the picture `picture`:
/// beside it.
pub fn file(maker: Maker, picture: &Path) -> PathBuf {
    picture.with_extension(format!("{}-limits", maker.extension()))
}

/// What a limits' file holds: what measured them, what made the Gaussians,
/// the picture's hash, the limits.
#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    /// What measured them ([`MEASURE`]).
    pub measure: String,
    /// What made the Gaussians ([`Maker::version`]).
    pub made: String,
    /// The picture's hash.
    pub picture: String,
    /// The limits.
    pub limits: Limits,
}

/// `kept` as its file holds it ([`SCENE_LIMITS`]): each number as it reads
/// back exactly.
pub fn to_text(kept: &Kept) -> String {
    let numbers = |v: &[f32]| (v.iter().map(f32::to_string)).collect::<Vec<_>>().join(" ");
    let l = &kept.limits;
    SCENE_LIMITS.wrap(&format!(
        "measure {}\nmade {}\npicture {}\nleast {}\nmost {}\ndolly {}\nrest {}\nfrom {}\n",
        kept.measure,
        kept.made,
        kept.picture,
        numbers(&l.least),
        numbers(&l.most),
        l.dolly,
        l.rest,
        l.from
    ))
}

/// What [`to_text`]'s `text` holds; none where it is not of this schema,
/// a line is missing, a number is not finite, or a limit is not on its
/// side of the picture's own camera (the least none above it, the most
/// none below).
pub fn from_text(text: &str) -> Option<Kept> {
    let body = SCENE_LIMITS.body(text)?;
    let field = |name: &str| {
        body.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
    };
    let five = |name: &str| -> Option<[f32; 5]> {
        let v: Vec<f32> = (field(name)?.split(' '))
            .map(|w| w.parse().ok())
            .collect::<Option<_>>()?;
        v.try_into().ok()
    };
    let one = |name: &str| -> Option<f32> { field(name)?.parse().ok() };
    let limits = Limits {
        least: five("least")?,
        most: five("most")?,
        dolly: one("dolly")?,
        rest: one("rest")?,
        from: one("from")?,
    };
    let finite = (limits.least.iter().chain(&limits.most))
        .chain([&limits.dolly, &limits.rest, &limits.from])
        .all(|v| v.is_finite());
    let sided = limits.least.iter().all(|&v| v <= 0.0) && limits.most.iter().all(|&v| v >= 0.0);
    (finite && sided).then(|| Kept {
        measure: field("measure").unwrap_or_default().to_owned(),
        made: field("made").unwrap_or_default().to_owned(),
        picture: field("picture").unwrap_or_default().to_owned(),
        limits,
    })
}

/// The limits kept of `maker`'s Gaussians of the picture `picture` of
/// `hash`, where they were measured by this player's measure ([`MEASURE`])
/// of the Gaussians it makes now ([`Maker::version`]) of that picture; an
/// error where their file is there but cannot be read now.
pub fn read(maker: Maker, picture: &Path, hash: &str) -> std::io::Result<Option<Limits>> {
    let text = match std::fs::read_to_string(mover::locate(&file(maker, picture))) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => return Ok(None),
        Err(e) => return Err(e),
    };
    let ours = |k: &Kept| k.measure == MEASURE && k.made == maker.version() && k.picture == hash;
    Ok(from_text(&text).filter(ours).map(|k| k.limits))
}

/// [`read`], none where it cannot be read now.
pub fn kept(maker: Maker, picture: &Path, hash: &str) -> Option<Limits> {
    read(maker, picture, hash).ok().flatten()
}

/// Keeps `limits`, measured by [`MEASURE`] of `maker`'s Gaussians (as it
/// makes them now) of the picture `picture` of `hash`, beside it.
pub fn keep(maker: Maker, picture: &Path, hash: &str, limits: &Limits) -> Result<(), String> {
    let path = mover::current(&file(maker, picture));
    let kept = Kept {
        measure: MEASURE.to_owned(),
        made: maker.version().to_owned(),
        picture: hash.to_owned(),
        limits: *limits,
    };
    durable::write_atomic(&path, to_text(&kept).as_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The scenes of `scenes` (their place) whose Gaussians of `maker` are
/// kept as this player makes them but not their limits ([`read`]); each
/// picture's bytes read for its hash, each Gaussians' file only for its
/// head.
pub fn owed(maker: Maker, scenes: &Scenes) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for (index, scene) in scenes.scenes.iter().enumerate() {
        let hash = hash_of(scene)?;
        let made = matches!(maker.made(&scene.picture, &hash), Ok(true));
        if made && kept(maker, &scene.picture, &hash).is_none() {
            out.push(index);
        }
    }
    Ok(out)
}

/// Whether some of `scenes`' Gaussians, of any maker, are owed their
/// limits ([`owed`]).
pub fn any_owed(scenes: &Scenes) -> bool {
    (Maker::ALL.into_iter()).any(|m| owed(m, scenes).is_ok_and(|o| !o.is_empty()))
}

/// The subjects of the scene whose picture is `picture` of `hash`, as its
/// parts kept in `store` have them (none: not taken apart).
pub fn subjects_of(store: &SceneStore, picture: &Path, hash: &str) -> Option<Vec<[f32; 2]>> {
    store
        .load(picture, hash)
        .map(|parts| super::subjects(&parts))
}

/// A scene's limits measured ([`measure_owed`]): whose, which scene, the
/// limits, how long measuring took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    /// Whose Gaussians.
    pub maker: Maker,
    /// Which scene.
    pub index: usize,
    /// The limits.
    pub limits: Limits,
    /// How long it took.
    pub took: std::time::Duration,
}

/// The limits owed of `maker`'s Gaussians of `scenes` ([`owed`]) measured
/// by `measure` and kept, while `still` says they are wanted (asked before
/// each scene: what is kept stays); each told to `told`. The Gaussians are
/// read as kept, never made; the first that cannot be measured ends it
/// (why returned: the rest wait for the next round).
pub fn measure_owed(
    (maker, scenes, store): (Maker, &Scenes, &SceneStore),
    measure: &dyn Fn(&Measuring<'_>) -> Result<Limits, String>,
    still: &dyn Fn() -> bool,
    told: &mut dyn FnMut(Measured),
) -> Result<(), String> {
    for index in owed(maker, scenes)? {
        if !still() {
            return Ok(());
        }
        let picture = &scenes.scenes[index].picture;
        let hash = hash_of(&scenes.scenes[index])?;
        let Some(splats) = maker.kept(picture, &hash) else {
            continue;
        };
        let subjects = subjects_of(store, picture, &hash).unwrap_or_else(|| vec![[0.5; 2]]);
        let started = std::time::Instant::now();
        let limits = measure(&Measuring {
            maker,
            splats: &splats,
            subjects: &subjects,
        })?;
        keep(maker, picture, &hash, &limits)?;
        told(Measured {
            maker,
            index,
            limits,
            took: started.elapsed(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Limits of a scene that may move some way each way, measured moved
    /// in a little.
    fn sample() -> Limits {
        Limits {
            least: [-4.25, -2.5, -0.062_5, -0.031_25, -0.25],
            most: [6.5, 3.75, 0.1, 0.05, 0.312_5],
            dolly: 0.125,
            rest: 0.012_345_678,
            from: 0.025,
        }
    }

    /// A file of `made`'s Gaussians of the picture of `hash` as the
    /// schema's version 1 kept it, by the measure before (`quality-1`): no
    /// move in, nor the bad share there.
    fn first_version(made: &str, hash: &str) -> String {
        crate::store::cache::Schema::cache(SCENE_LIMITS.name, 1).wrap(&format!(
            "measure quality-1\nmade {made}\npicture {hash}\nleast -4.25 -2.5 -0.0625 -0.03125 -0.25\nmost 6.5 3.75 0.1 0.05 0.3125\nrest 0.012345678\n"
        ))
    }

    /// One Gaussian of the picture of `hash`.
    fn one(hash: &str) -> Splats {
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

    /// Kept beside their picture, each maker's in a file of its own, they
    /// come back exactly as measured; only for the picture, the Gaussians'
    /// maker as it makes them and the measure they were measured by.
    #[test]
    fn limits_survive_the_cache_round_trip() {
        let dir = jodel_testkit::TempDir::new("scene-limits");
        let picture = dir.join("07.png");
        assert_eq!(file(Maker::Sharp, &picture), dir.join("07.sharp-limits"));
        assert_eq!(
            file(Maker::InfiniSplat, &picture),
            dir.join("07.infinisplat-limits")
        );
        let limits = sample();
        keep(Maker::Sharp, &picture, "abc", &limits).unwrap();
        assert_eq!(kept(Maker::Sharp, &picture, "abc"), Some(limits));
        assert_eq!(kept(Maker::Sharp, &picture, "another"), None);
        assert_eq!(kept(Maker::InfiniSplat, &picture, "abc"), None);
        // Another measure's (the one before), or of the Gaussians another
        // version made: not read.
        for (measure, made) in [
            ("quality-1", Maker::Sharp.version()),
            (MEASURE, "sharp-older splats-1"),
        ] {
            let other = Kept {
                measure: measure.into(),
                made: made.into(),
                picture: "abc".into(),
                limits,
            };
            let text = to_text(&other);
            assert_eq!(from_text(&text), Some(other));
            durable::write_atomic(&file(Maker::Sharp, &picture), text.as_bytes()).unwrap();
            assert_eq!(
                kept(Maker::Sharp, &picture, "abc"),
                None,
                "{measure} {made}"
            );
        }
        // As the schema's version 1 kept them: not read.
        let first = first_version(Maker::Sharp.version(), "abc");
        assert!(from_text(&first).is_none());
        durable::write_atomic(&file(Maker::Sharp, &picture), first.as_bytes()).unwrap();
        assert_eq!(kept(Maker::Sharp, &picture, "abc"), None);
        // Damaged, a line missing, or a limit on the wrong side: not read.
        let text = to_text(&Kept {
            measure: MEASURE.into(),
            made: Maker::Sharp.version().into(),
            picture: "abc".into(),
            limits,
        });
        assert!(from_text(&text.replace("least -4.25", "least x")).is_none());
        assert!(from_text(&text.replace("dolly 0.125\n", "")).is_none());
        assert!(from_text(&text.replace("from 0.025", "from x")).is_none());
        assert!(from_text(&text.replace("most 6.5", "most -6.5")).is_none());
        let newer = format!("{} {}", SCENE_LIMITS.name, SCENE_LIMITS.version + 1);
        let ours = format!("{} {}", SCENE_LIMITS.name, SCENE_LIMITS.version);
        assert!(from_text(&text.replace(&ours, &newer)).is_none());
    }

    /// A scene is owed its limits once its Gaussians are kept, until they
    /// are measured; measuring reads the Gaussians as kept (never makes
    /// them) and keeps the limits; a measure changed (their files kept by
    /// the one before, in this schema or its version 1) owes them all
    /// again, the Gaussians' file left as it was.
    #[test]
    fn a_measure_changed_measures_again_and_leaves_the_gaussians() {
        let dir = jodel_testkit::TempDir::new("scene-limits-owed");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        let paths = super::super::drawn(&store, &song);
        let scenes = store.scenes_of(&song).unwrap();
        let maker = Maker::Sharp;
        assert_eq!(owed(maker, &scenes), Ok(vec![]), "no Gaussians, none owed");
        let hashes: Vec<String> = (scenes.scenes.iter())
            .map(|s| hash_of(s).unwrap())
            .collect();
        for (p, h) in paths.iter().zip(&hashes) {
            maker.keep(p, &one(h)).unwrap();
        }
        assert_eq!(owed(maker, &scenes), Ok(vec![0, 1]));
        assert!(any_owed(&scenes));
        let gaussians: Vec<Vec<u8>> = (paths.iter())
            .map(|p| std::fs::read(maker.file(p)).unwrap())
            .collect();
        let calls = std::cell::Cell::new(0);
        let measure = |m: &Measuring<'_>| {
            calls.set(calls.get() + 1);
            assert_eq!(m.splats.count(), 1);
            Ok(sample())
        };
        let mut told = Vec::new();
        let mut tell = |m: Measured| told.push(m.index);
        measure_owed((maker, &scenes, &store), &measure, &|| true, &mut tell).unwrap();
        assert_eq!((calls.get(), told), (2, vec![0, 1]));
        assert_eq!(owed(maker, &scenes), Ok(vec![]));
        assert!(!any_owed(&scenes));
        for (p, h) in paths.iter().zip(&hashes) {
            assert_eq!(kept(maker, p, h), Some(sample()));
        }
        // Measured again, nothing owed: nothing done.
        measure_owed((maker, &scenes, &store), &measure, &|| true, &mut |_| {}).unwrap();
        assert_eq!(calls.get(), 2);
        // Kept by the measure before (the first scene's as kept now, the
        // second's as the schema's version 1 kept it): owed again,
        // measured again; the Gaussians' files not written.
        for (k, (p, h)) in paths.iter().zip(&hashes).enumerate() {
            let older = match k {
                0 => to_text(&Kept {
                    measure: "quality-1".into(),
                    made: maker.version().into(),
                    picture: h.clone(),
                    limits: sample(),
                }),
                _ => first_version(maker.version(), h),
            };
            durable::write_atomic(&file(maker, p), older.as_bytes()).unwrap();
        }
        assert_eq!(owed(maker, &scenes), Ok(vec![0, 1]));
        measure_owed((maker, &scenes, &store), &measure, &|| true, &mut |_| {}).unwrap();
        assert_eq!(calls.get(), 4);
        assert_eq!(owed(maker, &scenes), Ok(vec![]));
        for (p, g) in paths.iter().zip(&gaussians) {
            assert_eq!(&std::fs::read(maker.file(p)).unwrap(), g, "left as it was");
        }
    }
}
