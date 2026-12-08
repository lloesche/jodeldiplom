//! A camera model's Gaussians as kept (SHARP's here): its camera brought to the picture's middle,
//! its colours as sRGB bytes, those that cannot show left out; made once a
//! picture beside Flash3D's, read back on their own grid.

#![expect(
    clippy::disallowed_methods,
    reason = "tests: a scene's pictures as the drawing step leaves them"
)]

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::work::scenes::job::tests::drawn;
use crate::work::scenes::{owed, picture_hash, SceneStore};

/// SHARP's Gaussians of a 1536 × 1024 picture, its principal point off the
/// middle: one in front, one too faint, one behind the camera, one not a
/// number.
fn made() -> CameraGaussians {
    CameraGaussians {
        width: 1536,
        height: 1024,
        fx: 1400.0,
        fy: 1400.0,
        cx: 780.0,
        cy: 500.0,
        means: vec![
            [0.5, -0.25, 2.0],
            [0.0, 0.0, 3.0],
            [0.0, 0.0, -1.0],
            [f32::NAN, 0.0, 2.0],
        ],
        opacity: vec![0.8, 0.001, 0.9, 0.9],
        scales: vec![[0.01, 0.02, 0.03]; 4],
        rotations: vec![[1.0, 0.0, 0.0, 0.0]; 4],
        colours: vec![[0.0, 0.5, 1.0]; 4],
    }
}

#[test]
fn sharp_s_gaussians_are_kept_seen_from_the_picture_s_middle() {
    let s = from_camera("abc".into(), &made());
    assert_eq!((s.count(), s.surface), (1, 1), "the one that shows");
    assert_eq!(s.grid, (1536, 1024));
    assert!((s.focal_x - 1400.0 / 1536.0).abs() < 1e-6);
    assert!((s.focal_y - 1400.0 / 1024.0).abs() < 1e-6);
    // Where SHARP's camera shows it, the camera at the middle shows it.
    let g = made();
    let [x, y, z] = g.means[0];
    let [mx, my, mz] = s.means[0];
    assert_eq!(mz, z);
    let sharp = [g.fx * x / z + g.cx, g.fy * y / z + g.cy];
    let ours = [
        s.focal_x * 1536.0 * mx / mz + 768.0,
        s.focal_y * 1024.0 * my / mz + 512.0,
    ];
    for k in 0..2 {
        assert!((sharp[k] - ours[k]).abs() < 1e-3, "{sharp:?} {ours:?}");
    }
    // Linear light to sRGB bytes: a half is 188 of 255 encoded.
    assert_eq!(s.colours[0], [0, 188, 255]);
    assert_eq!((s.opacity[0], s.scales[0]), (0.8, [0.01, 0.02, 0.03]));
}

/// A stand-in for SHARP: the same Gaussians for every picture, counted.
#[derive(Default)]
struct Stand {
    calls: AtomicUsize,
}

impl CameraNets for Stand {
    fn gaussians(&self, _: &Rgb, hash: &str) -> Result<Splats, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut g = made();
        // As many as a picture's: past the sizes Flash3D's files hold.
        let n = 20_000;
        g.means = (0..n)
            .map(|i| {
                [
                    (i % 200) as f32 * 0.01 - 1.0,
                    (i / 200) as f32 * 0.01 - 0.5,
                    2.0,
                ]
            })
            .collect();
        g.opacity = vec![0.5; n];
        g.scales = vec![[0.004; 3]; n];
        g.rotations = vec![[1.0, 0.0, 0.0, 0.0]; n];
        g.colours = vec![[1.0, 0.5, 0.0]; n];
        Ok(from_camera(hash.into(), &g))
    }
}

/// Made once a picture, beside it and beside Flash3D's file's place (never
/// it), read back on SHARP's grid; owed while one is not kept; a picture
/// drawn again made again alone.
#[test]
fn sharp_s_gaussians_are_made_once_beside_each_picture() {
    let dir = jodel_testkit::TempDir::new("scenes-sharp");
    let song = dir.join("a song.wav");
    durable::write_atomic(&song, b"a song").unwrap();
    let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
    let paths = drawn(&store, &song);
    let scenes = store.scenes_of(&song).unwrap();
    let nets = Stand::default();
    assert_eq!(owed(Maker::Sharp, &scenes), Ok(true));
    assert_eq!(
        make_gaussians(Maker::Sharp, &scenes, &nets, &|| false, &mut |_| ()),
        Ok(TakenApart::GivenUp)
    );
    let took = make_gaussians(Maker::Sharp, &scenes, &nets, &|| true, &mut |_| ()).unwrap();
    assert!(matches!(&took, TakenApart::All(t) if t.iter().all(Option::is_some)));
    assert_eq!(nets.calls.load(Ordering::SeqCst), 2);
    assert_eq!(owed(Maker::Sharp, &scenes), Ok(false));
    for path in &paths {
        let hash = picture_hash(&std::fs::read(path).unwrap());
        assert_eq!(Maker::Sharp.file(path), path.with_extension("sharp"));
        assert!(!path.with_extension("splats").exists(), "not Flash3D's");
        let back = Maker::Sharp.kept(path, &hash).expect("read back");
        assert_eq!((back.count(), back.grid), (20_000, (1536, 1024)));
        assert_eq!(back.colours[0], [255, 188, 0]);
    }
    // Again: nothing made.
    make_gaussians(Maker::Sharp, &scenes, &nets, &|| true, &mut |_| ()).unwrap();
    assert_eq!(nets.calls.load(Ordering::SeqCst), 2);
    // A picture drawn again: its Gaussians anew, alone.
    crate::work::scenes::job::tests::picture(Some(100.0))
        .save(&paths[1])
        .unwrap();
    assert_eq!(owed(Maker::Sharp, &scenes), Ok(true));
    // Only the scene made is handed on: whose, which of how many.
    let mut handed = Vec::new();
    let mut made = |s: crate::work::scenes::Splatted<'_>| {
        handed.push((s.maker, s.index, s.of, s.splats.count()));
    };
    let took = make_gaussians(Maker::Sharp, &scenes, &nets, &|| true, &mut made).unwrap();
    assert_eq!(handed, [(Maker::Sharp, 1, 2, 20_000)]);
    assert!(matches!(&took, TakenApart::All(t) if t[0].is_none() && t[1].is_some()));
    assert_eq!(nets.calls.load(Ordering::SeqCst), 3);
}

/// Every maker but Flash3D has its camera model, each its own file, ending,
/// stage and checkpoint, InfiniSplat's after SHARP's.
#[test]
fn each_camera_model_is_its_maker_s_own() {
    assert!(camera(Maker::Flash3d).is_none());
    let makers: Vec<Maker> = CAMERAS.iter().map(|c| c.maker).collect();
    assert_eq!(makers, [Maker::Sharp, Maker::InfiniSplat]);
    for (i, a) in CAMERAS.iter().enumerate() {
        assert_eq!(camera(a.maker).map(|c| c.file), Some(a.file));
        assert_eq!(a.maker.extension(), a.extension);
        assert_eq!(a.maker.version(), a.version);
        assert_eq!(a.sha256.len(), 64);
        assert!(a.url.starts_with("https://huggingface.co/") && a.bytes > 1 << 30);
        for b in &CAMERAS[i + 1..] {
            assert!(a.file != b.file && a.extension != b.extension && a.stage != b.stage);
        }
    }
    assert_eq!(INFINISPLAT.file, "infinisplat-rgb.ckpt");
    assert!(INFINISPLAT.licence.contains("Apache"));
}

/// InfiniSplat's Gaussians kept beside SHARP's, neither touching the
/// other's: each owed and made on its own.
#[test]
fn infinisplat_s_gaussians_are_kept_beside_sharp_s() {
    let dir = jodel_testkit::TempDir::new("scenes-infinisplat");
    let song = dir.join("a song.wav");
    durable::write_atomic(&song, b"a song").unwrap();
    let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
    let paths = drawn(&store, &song);
    let scenes = store.scenes_of(&song).unwrap();
    let nets = Stand::default();
    make_gaussians(Maker::InfiniSplat, &scenes, &nets, &|| true, &mut |_| ()).unwrap();
    assert_eq!(owed(Maker::InfiniSplat, &scenes), Ok(false));
    assert_eq!(owed(Maker::Sharp, &scenes), Ok(true), "SHARP's still owed");
    for path in &paths {
        assert_eq!(
            Maker::InfiniSplat.file(path),
            path.with_extension("infinisplat")
        );
        assert!(!path.with_extension("sharp").exists());
    }
    make_gaussians(Maker::Sharp, &scenes, &nets, &|| true, &mut |_| ()).unwrap();
    assert_eq!(nets.calls.load(Ordering::SeqCst), 2 * paths.len());
    assert_eq!(owed(Maker::InfiniSplat, &scenes), Ok(false));
}
