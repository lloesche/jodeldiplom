use super::*;

fn colour(rgb: [u8; 3], share: f32) -> Colour {
    Colour {
        rgb,
        lab: lab(rgb),
        share,
    }
}

/// The style test's cover colours by their nearest plain names.
#[test]
fn colours_have_plain_names() {
    let named = |hex: &str| colour_name(lab(hex.parse::<Rgb>().unwrap().0));
    assert_eq!(named("#53b8f7"), "sky blue");
    assert_eq!(named("#f7b250"), "apricot");
    assert_eq!(named("#f2f4f4"), "off-white");
    assert_eq!(named("#fbfb10"), "lemon yellow");
    assert_eq!(named("#f9a9f9"), "bubblegum pink");
    assert_eq!(named("#0b0a0c"), "black");
}

/// Near colours merge, the small go, and of the rest the five most
/// distinct are taken, a dark cover's accent among them.
#[test]
fn the_palette_is_the_most_distinct_colours() {
    let colours = [
        colour([20, 20, 22], 0.50),
        colour([26, 24, 28], 0.20),
        colour([40, 38, 40], 0.10),
        colour([200, 30, 30], 0.06),
        colour([210, 40, 35], 0.02),
        colour([240, 240, 235], 0.06),
        colour([90, 180, 240], 0.03),
        colour([60, 60, 66], 0.03),
    ];
    let names: Vec<String> = paints(&colours).into_iter().map(|p| p.name).collect();
    assert_eq!(names[0], "black", "the near-blacks merged: the largest");
    assert!(names.contains(&"red".to_owned()), "{names:?}");
    assert!(names.contains(&"off-white".to_owned()), "{names:?}");
    assert!(
        !names.contains(&"sky blue".to_owned()),
        "3 % is too small: {names:?}"
    );
    let many: Vec<Colour> = (NAMES.iter().step_by(6))
        .map(|n| colour(n.1, 0.1))
        .collect();
    assert_eq!(paints(&many).len(), MOST_PAINTS);
}

/// Every rendering phrase the mask keeps holds a word one of the lists
/// would otherwise take: none is there for nothing.
#[test]
fn every_rendering_phrase_holds_a_list_word() {
    let lists = [CONTENT, COLOURS, DESIGN, FRAMES, THINGS];
    for entry in RENDERING {
        let holds = (entry.split(' '))
            .any(|w| (lists.iter()).any(|l| forms(w).iter().any(|f| l.contains(&f.as_str()))));
        assert!(holds, "{entry:?} holds no word of a list");
    }
}

/// Where a phrase is read: a trait of an artwork or of a photograph, or
/// the medium line.
#[derive(Clone, Copy, Debug)]
enum As {
    Art,
    Photo,
    Medium,
}

/// The cleaning, phrase by phrase: the rendering phrases kept through the
/// mask (in the colour pass too), subjects in compounds, frames, design
/// and a photograph's words on an artwork out; the medium line losing only
/// its words of design, frames, things and colours.
#[test]
fn the_cleaning_keeps_rendering_and_leaves_out_the_rest() {
    use As::{Art, Medium, Photo};
    let table: &[(As, &str, Option<&str>)] = &[
        // Media and modes a colour names, kept.
        (
            Art,
            "charcoal drawing texture",
            Some("charcoal drawing texture"),
        ),
        (Art, "charcoal sketch marks", Some("charcoal sketch marks")),
        (Art, "soft pastel strokes", Some("soft pastel strokes")),
        (Art, "oil pastel smudges", Some("oil pastel smudges")),
        (Art, "gold leaf accents", Some("gold leaf accents")),
        (
            Photo,
            "silver gelatin print tones",
            Some("silver gelatin print tones"),
        ),
        (
            Photo,
            "black and white film grain",
            Some("black and white film grain"),
        ),
        (
            Photo,
            "black-and-white contrast",
            Some("black-and-white contrast"),
        ),
        (Photo, "monochrome film look", Some("monochrome film look")),
        (Photo, "sepia tone wash", Some("sepia tone wash")),
        (Photo, "sepia-toned print", Some("sepia-toned print")),
        (Art, "neon glow highlights", Some("neon glow highlights")),
        // Kinds of picture and light a subject word names, kept.
        (
            Art,
            "comic book halftone dots",
            Some("comic book halftone dots"),
        ),
        (
            Art,
            "1970s children's books illustration",
            Some("1970s children's books illustration"),
        ),
        (Art, "picture book gouache", Some("picture book gouache")),
        (Art, "street art stencils", Some("street art stencils")),
        (
            Photo,
            "street photography grit",
            Some("street photography grit"),
        ),
        (Photo, "low key lighting", Some("low key lighting")),
        (Photo, "low-key lighting", Some("low-key lighting")),
        (Photo, "high key light", Some("high key light")),
        (Art, "water-based washes", Some("water-based washes")),
        (Photo, "sun-faded grade", Some("sun-faded grade")),
        (Photo, "sun-bleached grade", Some("sun-bleached grade")),
        (
            Art,
            "wave patterns of fine line",
            Some("wave patterns of fine line"),
        ),
        (Art, "ukiyo-e wave lines", Some("ukiyo-e wave lines")),
        (Art, "bold horizontal bands", Some("bold horizontal bands")),
        (Art, "colour bands", Some("colour bands")),
        (Art, "hand-drawn ink lines", Some("hand-drawn ink lines")),
        (Art, "hand-painted lettering", None),
        (Art, "hand-cut paper shapes", Some("hand-cut paper shapes")),
        (Photo, "bird's-eye view", Some("bird's-eye view")),
        (Photo, "head-on view", Some("head-on view")),
        (Photo, "high dynamic range", Some("high dynamic range")),
        (Art, "poster paint fills", Some("poster paint fills")),
        // How the picture is filled, kept; a frame around it, out.
        (Photo, "eye-level framing", Some("eye-level framing")),
        (Photo, "tight framing", Some("tight framing")),
        (
            Photo,
            "the frame filled edge to edge",
            Some("the frame filled edge to edge"),
        ),
        (Photo, "centred in the frame", Some("centred in the frame")),
        (Art, "heavy, defined borders", None),
        (Art, "thin frame around the picture", None),
        (Photo, "dark vignette", None),
        (Photo, "wide margin", None),
        (Art, "inset panel", None),
        // Subjects, in a compound too, out.
        (Art, "flower-filled patterns", None),
        (Art, "star-studded swirls", None),
        (Art, "tree-lined depth", None),
        (Art, "sun-drenched glow", None),
        (Art, "moon-shaped curves", None),
        (Art, "a woman's flowing hair", None),
        (Art, "tiny stars scattered", None),
        (Art, "rolling ocean waves", None),
        (Art, "open books", None),
        // Design theory, and a photograph's words on an artwork, out.
        (Art, "strong visual balance", None),
        (Art, "layered paper cutouts", None),
        (Art, "sharp camera focus", None),
        (
            Photo,
            "shallow lens depth of field",
            Some("shallow lens depth of field"),
        ),
        // Colours out, but a line's; things out of a phrase.
        (Art, "deep blue and red gradients", Some("gradients")),
        (Art, "charcoal grey fills", Some("fills")),
        (Art, "bright yellow highlights", Some("highlights")),
        (Art, "flat fills of pastel", Some("flat fills")),
        (Art, "soft glow, warm grain", Some("soft glow, warm grain")),
        (Art, "thick black outlines", Some("thick black outlines")),
        (Art, "psychedelic poster swirls", Some("psychedelic swirls")),
        (
            Art,
            "ornament covers every area",
            Some("ornament covers every area"),
        ),
        (
            Art,
            "dense ornament covering the whole area",
            Some("dense ornament covering the whole area"),
        ),
        // A photograph's light, grade and framing, kept.
        (
            Photo,
            "soft key light from the left",
            Some("soft key light from the left"),
        ),
        (Photo, "hard key lighting", Some("hard key lighting")),
        (
            Photo,
            "warm golden hour light",
            Some("warm golden hour light"),
        ),
        (Photo, "cool blue hour dusk", Some("cool blue hour dusk")),
        (Photo, "cool white balance", Some("cool white balance")),
        (
            Photo,
            "tightly framed close view",
            Some("tightly framed close view"),
        ),
        (Photo, "centrally framed", Some("centrally framed")),
        (
            Photo,
            "loosely framed wide view",
            Some("loosely framed wide view"),
        ),
        // The medium line: only the words go, never the line.
        (
            Medium,
            "dynamic 1980s airbrush illustration",
            Some("1980s airbrush illustration"),
        ),
        (Medium, "layered paper collage", Some("paper collage")),
        (
            Medium,
            "1960s psychedelic poster illustration",
            Some("1960s psychedelic illustration"),
        ),
        (
            Medium,
            "framed art nouveau print",
            Some("art nouveau print"),
        ),
        (Medium, "album cover art in gouache", Some("art in gouache")),
        (Medium, "screen-printed posters", Some("screen-printed")),
        (
            Medium,
            "art nouveau print with borders",
            Some("art nouveau print"),
        ),
        (Medium, "charcoal drawing", Some("charcoal drawing")),
        (Medium, "soft pastel drawing", Some("soft pastel drawing")),
        (
            Medium,
            "gold leaf illustration",
            Some("gold leaf illustration"),
        ),
        (Medium, "silver gelatin print", Some("silver gelatin print")),
        (
            Medium,
            "black and white 35 mm photograph",
            Some("black and white 35 mm photograph"),
        ),
        (
            Medium,
            "monochrome film photograph",
            Some("monochrome film photograph"),
        ),
        (
            Medium,
            "landscape painting in red oils",
            Some("landscape painting in oils"),
        ),
        (Medium, "composition", Some("")),
    ];
    let mut wrong = Vec::new();
    for &(read, phrase, expected) in table {
        let (mut notes, mut slipped) = (Vec::new(), Vec::new());
        let got = match read {
            As::Art => cleaned(phrase, false, "trait", (&mut notes, &mut slipped)),
            As::Photo => cleaned(phrase, true, "trait", (&mut notes, &mut slipped)),
            As::Medium => Some(medium(phrase, &mut notes)),
        };
        if got.as_deref() != expected {
            wrong.push(format!("{read:?} {phrase:?}: {got:?}, not {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // An empty medium line is no "()" in the plan's prompt.
    let rule = crate::core::story::prompt::cover_rule("");
    assert!(
        !rule.contains("()") && rule.contains("cover: there"),
        "{rule}"
    );
    let rule = crate::core::story::prompt::cover_rule("ink engraving");
    assert!(rule.contains("cover (ink engraving): there"), "{rule}");
}

/// The answers read: an artwork's traits without subjects, design words
/// and photographs' words, its line trait with its colour, other colours
/// out; an artwork's density and patterns lead its words; a photograph's
/// look is one.
#[test]
fn a_cover_s_look_is_its_rendering_only() {
    let (mut notes, mut slipped) = (Vec::new(), Vec::new());
    let first = r#"{"kind": "artwork", "sure": true, "why": "a psychedelic illustration"}"#;
    assert_eq!(kind(first, &mut notes), (false, Some(true)));
    assert!(!kind("photograph?", &mut notes).0, "not read: artwork");
    let second = r#"```json
        {"style": "1960s psychedelic poster illustration",
         "traits": ["thick black outlines", "flat unshaded fills", "a woman's flowing hair",
                    "strong visual balance", "sharp camera focus", "bright yellow highlights",
                    "every area filled with small ornament"]}```"#;
    let colours = [colour([83, 184, 247], 0.5), colour([249, 169, 249], 0.4)];
    let look = read(second, false, &colours, (&mut notes, &mut slipped)).unwrap();
    assert_eq!(slipped, ["woman"]);
    assert_eq!(
        look.traits(),
        [
            "thick black outlines",
            "flat unshaded fills",
            "highlights",
            "every area filled with small ornament"
        ]
    );
    assert_eq!(
        look.words(),
        "1960s psychedelic illustration, thick black outlines, flat unshaded fills, \
         highlights, every area filled with small ornament, palette of sky blue #53b8f7, \
         bubblegum pink #f9a9f9"
    );
    assert_eq!(
        look.words_within(1),
        "1960s psychedelic illustration, thick black outlines, palette of sky blue \
         #53b8f7, bubblegum pink #f9a9f9"
    );
    // An artwork's density and patterns lead, cleaned as traits are.
    let led = r#"{"style": "art nouveau ink engraving",
        "density": "every area filled with no empty space",
        "patterns": "whiplash curves, a woman's flowing hair, golden swirls",
        "traits": ["fine black ink lines"]}"#;
    let look = read(led, false, &colours, (&mut notes, &mut slipped)).unwrap();
    let CoverLook::Artwork { patterns, .. } = &look else {
        panic!("an artwork: {look:?}")
    };
    assert_eq!(patterns, "whiplash curves, swirls");
    assert_eq!(
        look.words_within(0),
        "every area filled with no empty space, whiplash curves, swirls, art nouveau ink \
         engraving, palette of sky blue #53b8f7, bubblegum pink #f9a9f9"
    );
    // A long first phrase is cut at the most words, a later one left out.
    let long = r#"{"style": "ukiyo-e woodblock print",
        "density": "every single area densely filled with fine lines and no empty space",
        "patterns": "flowing line patterns, curling crests of foam in every corner",
        "traits": []}"#;
    let look = read(long, false, &colours, (&mut notes, &mut slipped)).unwrap();
    let CoverLook::Artwork {
        density, patterns, ..
    } = &look
    else {
        panic!("an artwork: {look:?}")
    };
    assert_eq!(density, "every single area densely filled with fine lines");
    assert_eq!(patterns, "flowing line patterns");
    // A photograph's look has no density or patterns, even said; nothing
    // usable: none.
    let photo = r#"{"style": "grainy 1970s 35 mm portrait photograph",
                    "density": "every area filled", "traits": ["shallow lens depth of field"]}"#;
    let look = read(photo, true, &colours, (&mut notes, &mut slipped)).unwrap();
    assert!(matches!(look, CoverLook::Photograph { .. }), "{look:?}");
    assert_eq!(look.traits(), ["shallow lens depth of field"]);
    assert!(look
        .words()
        .starts_with("grainy 1970s 35 mm portrait photograph, shallow"));
    assert!(read("no idea", false, &colours, (&mut notes, &mut slipped)).is_none());
    assert!(notes
        .iter()
        .any(|n| n.contains("\"1960s psychedelic poster illustration\": \"poster\" taken out")));
}
