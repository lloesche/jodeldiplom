//! Whether lyrics settled anew are still the song a story was planned for
//! ([`same_song`]), and the plan's scenes carried onto the new lines
//! ([`carry`]).
//!
//! Lyrics change under a plan: timed anew, another of LRCLIB's texts of the
//! song taken, a word spelled otherwise, a chorus written out in full or
//! once, ad-libs. A song's folder is named by its audio, so the song itself
//! never changes; only a text matched to it wrongly is another song's. So
//! the story and its pictures stay unless the lines are plainly another
//! song's: the share of the shorter text's distinct word pairs found in the
//! other ([`likeness`]) below [`OTHER_SONG`]. A chorus repeated or written
//! once, or one text holding the other, changes nothing of it.

use std::collections::{HashMap, HashSet};

use super::{Plan, Scene};

/// The likeness ([`likeness`]) below which lyrics are another song's (the
/// story purged): two songs share a few stock pairs ("in the", "i love",
/// "all night"), well under a fifth of either's.
pub const OTHER_SONG: f64 = 0.2;

/// The likeness below which lyrics kept as the same song's are said in the
/// trace as doubtful (kept all the same).
pub const DOUBTFUL: f64 = 0.5;

/// The likeness at which a line is taken for one of the plan's lines.
pub const SAME_LINE: f64 = 0.5;

/// `text`'s words, lower case, letters and figures only (an apostrophe
/// dropped: "don't" is "dont").
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '’'))
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// The pairs of neighbouring words of a line (a lone word a pair with
/// nothing).
fn line_pairs(line: &str) -> Vec<(String, String)> {
    let w = words(line);
    if w.len() == 1 {
        return vec![(w[0].clone(), String::new())];
    }
    w.windows(2).map(|p| (p[0].clone(), p[1].clone())).collect()
}

/// How alike two texts' lines are, 0 to 1: of the text with fewer distinct
/// word pairs, the share found in the other. Two empty texts are alike;
/// an empty one and another are not.
pub fn likeness<S: AsRef<str>, T: AsRef<str>>(a: &[S], b: &[T]) -> f64 {
    let set = |lines: &[&str]| -> HashSet<(String, String)> {
        lines.iter().flat_map(|l| line_pairs(l)).collect()
    };
    let a: Vec<&str> = a.iter().map(AsRef::as_ref).collect();
    let b: Vec<&str> = b.iter().map(AsRef::as_ref).collect();
    let (a, b) = (set(&a), set(&b));
    match a.len().min(b.len()) {
        0 if a.len() == b.len() => 1.0,
        0 => 0.0,
        least => a.intersection(&b).count() as f64 / least as f64,
    }
}

/// How alike two lines are, 0 to 1: the share of their word pairs in
/// common, counted (Dice's coefficient).
fn line_likeness(a: &str, b: &str) -> f64 {
    let count = |line: &str| {
        let mut out: HashMap<(String, String), usize> = HashMap::new();
        for pair in line_pairs(line) {
            *out.entry(pair).or_default() += 1;
        }
        out
    };
    let (a, b) = (count(a), count(b));
    let total: usize = a.values().sum::<usize>() + b.values().sum::<usize>();
    if total == 0 {
        return 1.0;
    }
    let common: usize = (a.iter())
        .map(|(pair, n)| (*n).min(b.get(pair).copied().unwrap_or(0)))
        .sum();
    2.0 * common as f64 / total as f64
}

/// Whether lines `now` are still the song whose lines `then` a story was
/// planned for: not plainly another song's.
pub fn same_song(then: &[String], now: &[String]) -> bool {
    likeness(then, now) >= OTHER_SONG
}

/// `plan`, made for lines `then`, carried onto lines `now`: each scene's
/// first line the first line of `now` after the one before that is like
/// it [`SAME_LINE`] or more, else at its share of the way through; scenes
/// that find no line left are dropped. None for a plan with no scenes.
pub fn carry(plan: &Plan, then: &[String], now: &[String]) -> Option<Plan> {
    let firsts: Vec<usize> = plan.scenes.iter().map(|s| s.first_line).collect();
    let scenes: Vec<Scene> = (plan.scenes.iter().zip(placed(&firsts, then, now)))
        .map_while(|(scene, at)| {
            Some(Scene {
                first_line: at?,
                prompt: scene.prompt.clone(),
            })
        })
        .collect();
    (!scenes.is_empty()).then_some(Plan { scenes })
}

/// Where each of the lines `firsts` of `then` (scenes' first lines, rising)
/// falls among the lines `now`: the same line where the lines are the same;
/// else the first line of `now` after the one before that is like it
/// [`SAME_LINE`] or more, else at its share of the way through (the first
/// at the first); none for those that find no line left.
pub fn place(firsts: &[usize], then: &[String], now: &[String]) -> Vec<Option<usize>> {
    if then == now {
        return firsts.iter().map(|&f| Some(f)).collect();
    }
    placed(firsts, then, now)
}

/// [`place`] by likeness alone.
fn placed(firsts: &[usize], then: &[String], now: &[String]) -> Vec<Option<usize>> {
    let mut out = Vec::with_capacity(firsts.len());
    let mut last: Option<usize> = None;
    for (k, &first) in firsts.iter().enumerate() {
        let from = last.map_or(0, |l| l + 1);
        if k > 0 && from >= now.len() {
            out.push(None);
            continue;
        }
        let at = if k == 0 {
            0
        } else {
            let old = then.get(first).map(String::as_str).unwrap_or("");
            let found = (from..now.len()).find(|&n| line_likeness(old, &now[n]) >= SAME_LINE);
            found.unwrap_or_else(|| {
                let share = first * now.len() / then.len().max(1);
                share.clamp(from, now.len() - 1)
            })
        };
        last = Some(at);
        out.push(Some(at));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &[&str]) -> Vec<String> {
        text.iter().map(|l| (*l).to_owned()).collect()
    }

    /// A song's lines, made up for the test.
    fn ferry() -> Vec<String> {
        lines(&[
            "Grey water under the morning ferry",
            "Gulls are calling from the harbour wall",
            "I left my coat on the bench at the station",
            "Nobody waiting when the evening falls",
            "Row me over, row me over",
            "To the lights on the other side",
            "Row me over, row me over",
            "Where the tide keeps the night",
        ])
    }

    /// Another song's, made up too, with the commonest words in it.
    fn desert() -> Vec<String> {
        lines(&[
            "Red dust rising on the highway",
            "I can see you in the rear view light",
            "Engine humming like a lullaby",
            "We will drive until the end of the night",
            "Oh the miles, oh the miles",
            "Carry me home to you",
        ])
    }

    /// The same song timed anew (the same lines), respelt here and there,
    /// its chorus once more, a line's case and marks otherwise, a line
    /// less: the same song. Another song's lyrics: not.
    #[test]
    fn a_retimed_or_respelt_song_is_the_same_another_is_not() {
        let then = ferry();
        assert!(same_song(&then, &then));
        let mut respelt = then.clone();
        respelt[0] = "Grey water under the mornin' ferry".into();
        respelt[2] = "I left my coat on the bench by the station".into();
        respelt[4] = "ROW ME OVER! Row me over...".into();
        assert!(likeness(&then, &respelt) > DOUBTFUL);
        let mut longer = then.clone();
        longer.extend_from_slice(&then[4..8]);
        assert_eq!(likeness(&then, &longer), 1.0, "holds the other");
        let mut shorter = then.clone();
        shorter.remove(3);
        assert_eq!(likeness(&then, &shorter), 1.0);
        let other = desert();
        assert!(!same_song(&then, &other), "{}", likeness(&then, &other));
        assert_eq!(
            words("Don't  STOP, 99 Luftballons!"),
            ["dont", "stop", "99", "luftballons"]
        );
    }

    /// A chorus written once (with a mark for its repeats) or out in full
    /// six times; one full of ad-libs; a short song with a line respelt:
    /// each the same song.
    #[test]
    fn repeats_ad_libs_and_short_songs_stay_the_same_song() {
        let verses = [
            "The kettle sings on a winter morning",
            "Frost on the window like a map of the stars",
            "You draw a river with the tip of your finger",
            "And we follow it down to wherever we are",
        ];
        let chorus = [
            "Hold the lantern high, hold it high",
            "Let the snow fall soft on the valley tonight",
            "Every road comes home when the lamps are bright",
        ];
        let mut once = lines(&verses);
        once.extend(lines(&chorus));
        once.push("[Chorus x6]".into());
        let mut full = lines(&verses);
        for _ in 0..6 {
            full.extend(lines(&chorus));
        }
        assert!(
            likeness(&once, &full) > DOUBTFUL,
            "{}",
            likeness(&once, &full)
        );
        let ad_libs: Vec<String> = (full.iter())
            .map(|l| {
                let mut w: Vec<&str> = l.split(' ').collect();
                w.insert(w.len() / 2, "(yeah)");
                format!("{} (oh oh)", w.join(" "))
            })
            .collect();
        assert!(same_song(&full, &ad_libs), "{}", likeness(&full, &ad_libs));
        let short = lines(&[
            "Small boat, small sail",
            "Out past the lighthouse rail",
            "Small boat, small sail",
            "Home before the evening gale",
        ]);
        let mut respelt = short.clone();
        respelt[1] = "Out past the light-house rail".into();
        assert!(likeness(&short, &respelt) > DOUBTFUL);
    }

    /// Two songs that share stock phrases ("I love you", "all night long",
    /// "hold me tight") are still told apart.
    #[test]
    fn songs_sharing_stock_phrases_stay_apart() {
        let a = lines(&[
            "I love you baby, all night long",
            "Hold me tight beneath the harbour crane",
            "Pigeons settle on the copper roofs",
            "The tram bell rings along the quay",
            "I love you baby, all night long",
            "Count the barges going out to sea",
            "Hold me tight, the fog is rolling in",
            "My grandmother's piano in the hall",
            "Chestnuts roasting by the ferry gate",
            "A fiddler busking for the morning crowd",
            "Rain is drumming on the chapel slate",
            "Lanterns swinging from the masts aloud",
        ]);
        let b = lines(&[
            "I love you baby, all night long",
            "Neon cactus by the motel pool",
            "Hold me tight and turn the radio up",
            "Coyotes singing to the satellite",
            "Gasoline and peppermint and dust",
            "I love you baby, all night long",
            "Polaroids are fading on the dash",
            "We split a soda at the border town",
            "Tumbleweed is racing down the interstate",
            "Mirrors full of thunderheads and heat",
            "Your sunglasses are crooked on your face",
            "Diner coffee bitter, pie is sweet",
        ]);
        assert!(!same_song(&a, &b), "{}", likeness(&a, &b));
    }

    /// Carried onto the lines now, each scene starts at its line where it
    /// is still there (a line put in before it, one respelt), else at its
    /// share of the way; scenes stay in order and within the lines.
    #[test]
    fn a_plan_s_scenes_are_carried_onto_the_new_lines() {
        let then = ferry();
        let plan = super::super::plan(
            &[0, 2, 4, 6],
            ["a", "b", "c", "d"].map(String::from).to_vec(),
        );
        let mut now = then.clone();
        now.insert(1, "Ooh".into());
        now[5] = "Row me ova, row me over".into();
        let carried = carry(&plan, &then, &now).unwrap();
        let firsts: Vec<usize> = carried.scenes.iter().map(|s| s.first_line).collect();
        assert_eq!(firsts, [0, 3, 5, 7]);
        let prompts: Vec<&str> = carried.scenes.iter().map(|s| s.prompt.as_str()).collect();
        assert_eq!(prompts, ["a", "b", "c", "d"]);
        // Fewer lines than scenes: the scenes that find none left go.
        let few = vec![then[0].clone(), then[2].clone()];
        let carried = carry(&plan, &then, &few).unwrap();
        let firsts: Vec<usize> = carried.scenes.iter().map(|s| s.first_line).collect();
        assert_eq!(firsts, [0, 1]);
    }
}
