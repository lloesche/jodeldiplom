//! The registry as it is, run on a stand-in song: every piece made by a
//! stand-in builder, then one input changed, and what is made again
//! checked against what each input's change must make again, and what it
//! must never touch (the pieces' views and the decisions in the module's doc).

use std::collections::{HashMap, HashSet};

use super::check::{self, State, World};
use super::manifest::Manifest;
use super::registry::*;
use super::view::{Digest, Hash};
use super::{Input, Kind, Piece, PieceId, Source, PIECES};

/// A song as the checker sees it: the inputs from outside, each piece
/// made (its manifest and the views it gives), the views a rebuild leaves
/// as they were, and what was built.
struct Sim {
    pieces: Vec<Piece>,
    outside: HashMap<String, Digest>,
    made: HashMap<PieceId, (Manifest, HashMap<&'static str, Digest>)>,
    same: HashSet<(PieceId, &'static str)>,
    built: Vec<PieceId>,
    runs: u32,
}

/// How an input from outside is known in [`Sim::outside`].
fn key(input: &Input) -> String {
    format!("{} {}", input.from.label(), input.view.label())
}

impl World for Sim {
    fn manifest(&self, piece: PieceId) -> std::io::Result<Option<Manifest>> {
        Ok(self.made.get(&piece).map(|(m, _)| m.clone()))
    }

    fn digest(&self, _: &Piece, input: &Input) -> std::io::Result<Option<Digest>> {
        Ok(match input.from {
            Source::Piece(up) => (self.made.get(&up))
                .and_then(|m| m.1.get(input.view.name))
                .cloned(),
            _ => self.outside.get(&key(input)).cloned(),
        })
    }
}

impl Sim {
    /// Every piece made once.
    fn new() -> Sim {
        let mut outside = HashMap::new();
        for input in PIECES.iter().flat_map(|p| p.inputs) {
            if !matches!(input.from, Source::Piece(_)) {
                outside.insert(key(input), Digest::Xxh3(Hash::of(key(input).as_bytes())));
            }
        }
        let mut sim = Sim {
            pieces: PIECES.to_vec(),
            outside,
            made: HashMap::new(),
            same: HashSet::new(),
            built: Vec::new(),
            runs: 0,
        };
        for id in PIECES.iter().map(|p| p.id).collect::<Vec<_>>() {
            sim.build(id);
        }
        sim.built.clear();
        sim
    }

    /// The views of `id`'s outputs that the pieces after it read.
    fn views_of(&self, id: PieceId) -> Vec<&'static str> {
        (self.pieces.iter().flat_map(|p| p.inputs))
            .filter(|i| i.from == Source::Piece(id))
            .map(|i| i.view.name)
            .collect()
    }

    /// `id` made (or fetched) again from its inputs now: each view of its
    /// outputs new, unless it is to stay the same.
    fn build(&mut self, id: PieceId) {
        self.runs += 1;
        let piece = *super::find(&self.pieces, id).unwrap();
        let now = check::digests(&piece, self).unwrap();
        let manifest = Manifest::of(&piece, &now, Vec::new(), None);
        let old = self.made.remove(&id).map(|(_, v)| v).unwrap_or_default();
        let views = (self.views_of(id).into_iter())
            .map(|v| {
                let kept = old.get(v).filter(|_| self.same.contains(&(id, v)));
                let new = Digest::Xxh3(Hash::of(format!("{} {v} {}", id.0, self.runs).as_bytes()));
                (v, kept.cloned().unwrap_or(new))
            })
            .collect();
        self.made.insert(id, (manifest, views));
        self.built.push(id);
    }

    /// Everything due made, until nothing is: what was made, in order.
    fn settle(&mut self) -> Vec<&'static str> {
        self.built.clear();
        for _ in 0..PIECES.len() + 1 {
            let states = check::check(&self.pieces, self).unwrap();
            let due = check::due(&self.pieces, &states);
            if due.is_empty() {
                return self.built.iter().map(|id| id.0).collect();
            }
            for id in due {
                self.build(id);
            }
        }
        panic!("never settles: {:?}", self.built);
    }

    /// An input from outside, `from` and `view`, changed.
    fn change(&mut self, from: &str, view: &str) {
        let k = format!("{from} {view}");
        assert!(self.outside.contains_key(&k), "{k}");
        self.outside.insert(
            k.clone(),
            Digest::Xxh3(Hash::of(format!("{k} new").as_bytes())),
        );
    }

    /// The maker of `id` a version on.
    fn bump(&mut self, id: PieceId) {
        let p = self.pieces.iter_mut().find(|p| p.id == id).unwrap();
        p.maker.version += 1;
    }

    /// The lyrics fetched (or edited) again: every view new but those in
    /// `same`.
    fn refetch(&mut self, same: &[&'static str]) {
        for v in same {
            self.same.insert((LYRICS_TEXT, v));
        }
        self.build(LYRICS_TEXT);
        self.same.retain(|(id, _)| *id != LYRICS_TEXT);
    }
}

fn sorted(mut names: Vec<&'static str>) -> Vec<&'static str> {
    names.sort_unstable();
    names
}

fn ids(pieces: &[PieceId]) -> Vec<&'static str> {
    sorted(pieces.iter().map(|p| p.0).collect())
}

/// Every piece declared after what it reads, under a name of its own;
/// every one kept through manifests; a fetched piece never due.
#[test]
fn the_registry_reads_upstream_only() {
    let mut seen = HashSet::new();
    for p in PIECES.iter() {
        for i in p.inputs {
            if let Source::Piece(up) = i.from {
                assert!(seen.contains(&up), "{} reads {} after it", p.id.0, up.0);
            }
        }
        assert!(seen.insert(p.id), "{} twice", p.id.0);
    }
    assert!(
        PIECES.iter().all(|p| p.committed),
        "every piece kept through manifests"
    );
    let fetched: Vec<_> = (PIECES.iter())
        .filter(|p| p.kind == Kind::Fetched)
        .map(|p| p.id.0)
        .collect();
    assert_eq!(fetched, ["lyrics-text"]);
    let sim = Sim::new();
    let states = check::check(&sim.pieces, &sim).unwrap();
    assert!(
        states.iter().all(|(_, s)| *s == State::Current),
        "{states:?}"
    );
}

/// The aligner's new version makes the word timing again, and what reads
/// it: the scenes' spans and the shine; never the story's plan, its
/// pictures nor their layers.
#[test]
fn aligner_bump_rebuilds_only_timing_and_spans() {
    let mut sim = Sim::new();
    sim.bump(WORD_TIMING);
    let built = sim.settle();
    assert_eq!(sorted(built), ["scene-spans", "shine", "word-timing"]);
    // Where the timing's sung words come out the same, the shine stands.
    let mut sim = Sim::new();
    sim.same.insert((WORD_TIMING, "sung-words"));
    sim.bump(WORD_TIMING);
    assert_eq!(sorted(sim.settle()), ["scene-spans", "word-timing"]);
}

/// A piece made again to the same views of its outputs makes nothing after
/// it again.
#[test]
fn unchanged_output_stops_downstream() {
    let mut sim = Sim::new();
    for v in sim.views_of(STORY_PLAN) {
        sim.same.insert((STORY_PLAN, v));
    }
    sim.bump(STORY_PLAN);
    assert_eq!(sim.settle(), ["story-plan"]);
}

/// While an input piece does not stand, what reads it waits: it is not
/// due, and nothing is made from the input as it was.
#[test]
fn downstream_waits_for_a_stale_input() {
    let mut sim = Sim::new();
    sim.bump(WORD_TIMING);
    let states: HashMap<PieceId, State> = check::check(&sim.pieces, &sim)
        .unwrap()
        .into_iter()
        .collect();
    assert!(matches!(states[&WORD_TIMING], State::Stale(_)));
    assert_eq!(states[&SCENE_SPANS], State::Waiting("word-timing".into()));
    assert_eq!(states[&SHINE], State::Waiting("word-timing".into()));
    assert_eq!(states[&STORY_PLAN], State::Current);
    let due = check::due(&sim.pieces, &check::check(&sim.pieces, &sim).unwrap());
    assert_eq!(ids(&due), ["word-timing"]);
}

/// Each input changed, what is made again: as the plan's table says.
#[test]
fn each_input_rebuilds_what_reads_it() {
    let story = [
        "pictures",
        "scene-infinisplat",
        "scene-layers",
        "scene-preview",
        "scene-sharp",
        "scene-spans",
        "story-plan",
    ];
    let audio = [
        "alignment-takes",
        "analysis",
        "edited-timing",
        "loudness",
        "moods",
        "scene-spans",
        "shine",
        "stem-outlines",
        "stems",
        "vocal-tracks",
        "voice-evidence",
        "waveforms",
        "word-timing",
    ];
    let separated = [
        "analysis",
        "loudness",
        "shine",
        "stem-outlines",
        "stems",
        "vocal-tracks",
        "voice-evidence",
        "waveforms",
    ];
    let drawn = [
        "pictures",
        "scene-infinisplat",
        "scene-layers",
        "scene-preview",
        "scene-sharp",
        "scene-spans",
    ];
    let timed = [
        "alignment-takes",
        "edited-timing",
        "scene-spans",
        "shine",
        "vocal-tracks",
        "voice-evidence",
        "word-timing",
    ];
    let cases: [(&str, &str, &[&str]); 19] = [
        // The edits by hand (their words, or only a word's times set by
        // hand): their timing and what reads it; never the story, the text
        // found's timing nor the pictures.
        (
            "file:lyric-edits.txt",
            "text-scaffold/1",
            &["edited-timing", "scene-spans", "shine"],
        ),
        // For the sets (pictures, parts): re-committed, each member made
        // again only where its name or stamp then differs.
        ("model:text-encoder", "weights/1", &drawn),
        ("model:faces", "weights/1", &["scene-layers"]),
        ("song", "audio-key/1", &audio),
        ("song", "title-artist/1", &story),
        ("song", "length/1", &["scene-spans"]),
        ("song", "seed-key/1", &drawn),
        ("model:separator", "weights/1", &separated),
        ("setting:rhythm-recipe", "rhythm-recipe/1", &["analysis"]),
        ("model:speech", "weights/1", &timed),
        ("model:recogniser", "weights/1", &timed),
        ("model:gemma", "weights/1", &story),
        ("model:image", "weights/1", &drawn),
        ("model:style", "weights/1", &drawn),
        ("model:depth", "weights/1", &["scene-layers"]),
        (
            "model:sharp",
            "weights/1",
            &["scene-preview", "scene-sharp"],
        ),
        (
            "model:infinisplat",
            "weights/1",
            &["scene-infinisplat", "scene-preview"],
        ),
        ("model:moods", "weights/1", &["moods"]),
        ("setting:karaoke-voice-db", "voice-db/1", &["loudness"]),
    ];
    for (from, view, rebuilt) in cases {
        let mut sim = Sim::new();
        sim.change(from, view);
        assert_eq!(sorted(sim.settle()), *rebuilt, "{from} {view}");
    }
    // The makers' versions.
    for (id, rebuilt) in [
        (VOICE_EVIDENCE, &["vocal-tracks", "voice-evidence"][..]),
        (VOCAL_TRACKS, &["vocal-tracks"][..]),
        (ANALYSIS, &["analysis"][..]),
        (STORY_PLAN, &story[..]),
        (PICTURES, &drawn[..]),
        (SCENE_LAYERS, &["scene-layers"][..]),
        (SCENE_SHARP, &["scene-preview", "scene-sharp"][..]),
        (
            SCENE_INFINISPLAT,
            &["scene-infinisplat", "scene-preview"][..],
        ),
        (SCENE_PREVIEW, &["scene-preview"][..]),
        (LOUDNESS, &["loudness"][..]),
        (MOODS, &["moods"][..]),
    ] {
        let mut sim = Sim::new();
        sim.bump(id);
        assert_eq!(sorted(sim.settle()), rebuilt, "{}", id.0);
    }
    // Lyrics found or edited: other words; the same words again; only the
    // words' times set by hand (the sung lines the same).
    let mut sim = Sim::new();
    sim.refetch(&[]);
    let words = [
        "alignment-takes",
        "pictures",
        "scene-infinisplat",
        "scene-layers",
        "scene-preview",
        "scene-sharp",
        "scene-spans",
        "shine",
        "story-plan",
        "word-timing",
    ];
    assert_eq!(sorted(sim.settle()), words);
    let mut sim = Sim::new();
    sim.refetch(&["sung-lines", "text-scaffold"]);
    assert_eq!(sim.settle(), Vec::<&str>::new());
    let mut sim = Sim::new();
    sim.refetch(&["sung-lines"]);
    assert_eq!(
        sorted(sim.settle()),
        ["alignment-takes", "scene-spans", "shine", "word-timing"]
    );
}

/// `SCENE_PREVIEW` commits and stands against `PICTURES` alone or with optional
/// `SCENE_SHARP`/`SCENE_INFINISPLAT`, and goes stale as an input it is made
/// from is committed anew.
#[test]
fn scene_preview_stands_and_goes_stale_with_its_inputs() {
    use super::commit;
    use super::views::SongWorld;

    let dir = jodel_testkit::TempDir::new("pieces-scene-preview");
    let song = dir.to_path_buf();

    // Commit PICTURES with one scene PNG.
    let pic_name = "scenes/scene-00.png";
    durable::write_atomic(&song.join(pic_name), b"png-v1").unwrap();
    let pic_piece = piece(PICTURES);
    let pic_digests: Vec<_> = pic_piece
        .inputs
        .iter()
        .map(|_| Some(Digest::Xxh3(Hash::of(b"p1"))))
        .collect();
    let mut pic_stage = commit::begin(&song, pic_piece, &pic_digests);
    assert!(pic_stage.take(pic_name).unwrap());
    pic_stage.commit().unwrap();

    // Commit SCENE_PREVIEW without optional splats.
    let preview_piece = piece(SCENE_PREVIEW);
    let world = SongWorld::of(&song);
    let digests = check::digests(preview_piece, &world).unwrap();
    assert!(digests[0].is_some(), "PICTURES required input present");
    assert!(digests[1].is_none(), "SCENE_SHARP optional absent");
    assert!(digests[2].is_none(), "SCENE_INFINISPLAT optional absent");

    let mut stage = commit::begin(&song, preview_piece, &digests);
    stage.write(&PREVIEW_FILE, b"prev01").unwrap();
    stage.commit().unwrap();
    assert!(check::standing(preview_piece, &world).unwrap().is_some());

    // Now commit SCENE_SHARP: SCENE_PREVIEW goes stale (its input's digest).
    let sharp_name = "scenes/scene-00.sharp";
    durable::write_atomic(&song.join(sharp_name), b"sharp-v1").unwrap();
    let sharp_piece = piece(SCENE_SHARP);
    let sharp_digests = check::digests(sharp_piece, &world).unwrap();
    let mut sharp_stage = commit::begin(&song, sharp_piece, &sharp_digests);
    assert!(sharp_stage.take(sharp_name).unwrap());
    sharp_stage.commit().unwrap();

    assert!(
        check::standing(preview_piece, &SongWorld::of(&song))
            .unwrap()
            .is_none(),
        "new optional SCENE_SHARP input must invalidate SCENE_PREVIEW"
    );
}
