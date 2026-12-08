//! What the programs on the multiply's tiles check of their source (on any
//! machine, through naga): [`check_sources`].

use super::Tiles;

/// A program's source on each tiles: without them (`source(None)`) it
/// validates and writes for Metal; on each tiles it validates with f16 and
/// cooperative matrices, its entry points are its kernels there
/// (`entries`: each kernel's entry point and the values of its `override`
/// constants; kernels may share an entry point), each of its tensor-core
/// kernels (those of `tiled` it has)
/// takes no more workgroup memory than the tiles are chosen for
/// ([`Tiles::memory`]; on 8 × 8 within Apple's 32 KB), and on the 8 × 8
/// ones (Metal's simdgroup matrices) it writes for Metal in every language
/// version wgpu may take there (2.3, the first with them, to 4.0), the
/// products as simdgroup matrices of f16 into f32, with each kernel's
/// constants (resolved first, as wgpu does).
pub(crate) fn check_sources(
    source: impl Fn(Option<Tiles>) -> String,
    entries: impl Fn(Option<Tiles>) -> Vec<Entry>,
    tiled: &[&str],
) {
    let names = |kernels: &[Entry]| {
        let mut names: Vec<&str> = kernels.iter().map(|k| k.0).collect();
        names.sort_unstable();
        names.dedup();
        names
    };
    // f16s packed in f32s unpacked (`unpack2x16float`): what wgpu grants on
    // every Vulkan and Metal device.
    crate::engine::check_source(
        &source(None),
        naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        &names(&entries(None)),
    );
    assert!(
        Tiles::Eight.memory() <= 32 * 1024,
        "8 × 8 within Apple's 32 KB"
    );
    for tiles in [Tiles::Sixteen, Tiles::Eight] {
        let module = naga::front::wgsl::parse_str(&source(Some(tiles)))
            .unwrap_or_else(|e| panic!("{tiles:?}: {e}"));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16
                | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::COOPERATIVE_MATRIX,
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{tiles:?}: {e:?}"));
        let kernels = entries(Some(tiles));
        let all = names(&kernels);
        let mut points: Vec<&str> = module
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        points.sort_unstable();
        assert_eq!(points, all, "{tiles:?}");
        for entry in tiled.iter().filter(|e| all.contains(e)) {
            let bytes = workgroup_bytes(&module, &info, entry);
            assert!(
                bytes <= tiles.memory(),
                "{entry} on {tiles:?}: {bytes} bytes of workgroup memory"
            );
        }
        if tiles == Tiles::Sixteen {
            continue;
        }
        let mut sets: Vec<&[(&str, f64)]> = Vec::new();
        for k in &kernels {
            if !sets.contains(&k.1) {
                sets.push(k.1);
            }
        }
        for (set, lang_version) in sets
            .iter()
            .flat_map(|s| [(2, 3), (3, 2), (4, 0)].map(|v| (*s, v)))
        {
            let mut constants = naga::back::PipelineConstants::default();
            for (name, value) in set {
                constants.insert((*name).to_owned(), *value);
            }
            let (module, info) =
                naga::back::pipeline_constants::process_overrides(&module, &info, None, &constants)
                    .unwrap_or_else(|e| panic!("{set:?}: {e}"));
            let options = naga::back::msl::Options {
                lang_version,
                ..Default::default()
            };
            let (msl, _) = naga::back::msl::write_string(
                &module,
                &info,
                &options,
                &naga::back::msl::PipelineOptions::default(),
            )
            .unwrap_or_else(|e| panic!("Metal {lang_version:?} {set:?}: {e}"));
            for e in &all {
                assert!(msl.contains(e), "{e} in Metal {lang_version:?}");
            }
            for part in [
                "simdgroup_half8x8",
                "simdgroup_float8x8",
                "simdgroup_multiply_accumulate",
                "simdgroup_store",
            ] {
                assert!(msl.contains(part), "{part} in Metal {lang_version:?}");
            }
            assert!(!msl.contains("16x16"), "no 16 × 16 in Metal");
        }
    }
}

/// A kernel as [`check_sources`] takes it: its entry point and the values
/// of its `override` constants.
pub(crate) type Entry = (&'static str, &'static [(&'static str, f64)]);

/// The bytes of workgroup memory the entry point `entry` of `module` uses
/// (its workgroup variables', each counted once).
fn workgroup_bytes(module: &naga::Module, info: &naga::valid::ModuleInfo, entry: &str) -> u32 {
    let index = module
        .entry_points
        .iter()
        .position(|e| e.name == entry)
        .unwrap_or_else(|| panic!("{entry} is an entry point"));
    let uses = info.get_entry_point(index);
    module
        .global_variables
        .iter()
        .filter(|(h, g)| g.space == naga::AddressSpace::WorkGroup && !uses[*h].is_empty())
        .map(|(_, g)| module.types[g.ty].inner.size(module.to_ctx()))
        .sum()
}
