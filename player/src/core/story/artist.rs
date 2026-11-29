//! Who a song's artist is, as the language model knows them, asked on its
//! own before the plan ([`ask`], read by [`read`]): the artist's (or the
//! band's lead singer's) heritage, skin tone and gender, or that it does
//! not know. Asked inside the plan's long answer, the model's choice of
//! who the people are shifted with every word of the prompt (a Tracy
//! Chapman song drawn once with a Black cast, once with a Latina partner
//! and a white old man); a short question of a fact it knows holds. The
//! answer anchors the plan ([`Artist`]): the narrator is of the artist's
//! heritage, and the song's crowd is the artist's people, unless the
//! lyrics or a known story say otherwise; a character's looks or the
//! song's crowd that share neither its heritage nor its skin tone
//! ([`Artist::shares`]) are asked again, told it
//! (`super::check::Read::questions`). It outranks the cover's guess for
//! the narrator (the cover's people are seen, not known). A source only
//! where known: an answer that does not know, or names no heritage,
//! anchors nothing. The asks never name the artist (no real person's name
//! goes to the model's plan): only their gender, heritage and skin tone
//! ([`Artist::described`]); the name is for the trace.

use super::prompt::by;
use super::repair::{self, text};
use super::rules::{self, says_skin};
use super::Song;

/// The question of who `song`'s artist is; none where the song names no
/// artist.
pub fn ask(song: &Song) -> Option<String> {
    (!song.artist.trim().is_empty()).then(|| {
        format!(
            "Who is the artist of the song \"{}\"{}? Say only what you know for certain, never a \
             guess: the artist's own heritage (for a band, its lead singer's), their skin tone and \
             their gender.\nAnswer only JSON: {{\"known\": true or false, \"singer\": \"their \
             name\", \"heritage\": \"their ethnicity or heritage\", \"skin\": \"their skin tone\", \
             \"gender\": \"woman, man or another\"}}; {{\"known\": false}} when you do not know \
             who they are.",
            song.title,
            by(song)
        )
    })
}

/// The most tokens the answer takes.
pub const ANSWER: usize = 160;

/// Who a song's artist is, as the model knows them: a name, a heritage
/// (said), a skin tone and a gender (each empty where not said).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Artist {
    /// Their name (for the trace only).
    pub singer: String,
    /// Their heritage.
    pub heritage: String,
    /// Their skin tone ("dark brown"), without the word skin.
    pub skin: String,
    /// Their gender.
    pub gender: String,
}

/// Words a skin tone or a heritage is said in that name the same people
/// (each group, lower case): "Black" and "African American" match.
const SAME: &[&[&str]] = &[
    &["black", "african american", "african-american"],
    &["white", "caucasian", "european", "european american"],
    &["latino", "latina", "hispanic", "latinx"],
];

/// Words that come before a skin tone in looks but are not of it ("with
/// dark skin", "of light skin", "her brown skin").
const BEFORE_TONE: &[&str] = &[
    "with",
    "of",
    "and",
    "has",
    "have",
    "having",
    "possessing",
    "a",
    "an",
    "the",
    "her",
    "his",
    "their",
    "its",
];

/// Words that open a compound heritage in lower case too ("african
/// american", "Native American", "Afro-Cuban"); other words do where they
/// are written capitalised and end as heritages do ([`HERITAGE_ENDINGS`]:
/// "Mexican-American", "Irish American").
const COMPOUND_FIRST: &[&str] = &[
    "african", "asian", "native", "afro", "anglo", "latin", "euro", "indo", "arab",
];

/// How a heritage's word ends ("Mexican", "Chinese", "Irish").
const HERITAGE_ENDINGS: &[&str] = &["an", "ese", "ish"];

/// Whether the word `before` (as written) right before a heritage in
/// looks makes it part of another ("African American" names no
/// "American"): a word of [`COMPOUND_FIRST`], or one written capitalised
/// (a part's first word too) that is a colour of people
/// ([`rules::COLOURED`]: "Black American") or of five letters at least
/// ending as a heritage does ([`HERITAGE_ENDINGS`]), never a word of a
/// person ([`rules::is_person`]: "Woman African American"). Any other
/// ("Young Black woman", "Tall African American man") joins none.
fn compound(before: &str) -> bool {
    if rules::is_person(before) {
        return false;
    }
    let w = before.to_lowercase();
    let upper = before.starts_with(char::is_uppercase);
    let ends = w.chars().count() >= 5 && HERITAGE_ENDINGS.iter().any(|e| w.ends_with(e));
    COMPOUND_FIRST.contains(&w.as_str())
        || (upper && (rules::COLOURED.contains(&w.as_str()) || ends))
}

/// `text`'s words as they are compared: each as written and in lower case
/// ([`rules::words`]).
fn words(text: &str) -> Vec<(&str, String)> {
    rules::words(text).map(|w| (w, w.to_lowercase())).collect()
}

/// `phrase` and the phrases [`SAME`] gives it, each as its lower-case
/// words.
fn alike(phrase: &str) -> Vec<Vec<String>> {
    let own = rules::lower(phrase);
    let mut all = vec![own.clone()];
    for group in SAME {
        if group.iter().any(|p| rules::lower(p) == own) {
            all.extend(group.iter().map(|p| rules::lower(p)));
        }
    }
    all.retain(|p| !p.is_empty());
    all
}

/// The skin tones `looks` say: in each part between commas, the words
/// directly before "skin" or "skinned", after the last word of
/// [`BEFORE_TONE`] ("long dark hair, light brown skin": "light brown").
fn tones(looks: &str) -> Vec<Vec<String>> {
    let mut all = Vec::new();
    for part in looks.split([',', ';', '.']) {
        let w = rules::lower(part);
        for (i, word) in w.iter().enumerate() {
            if word == "skin" || word == "skinned" {
                let from = (0..i)
                    .rev()
                    .find(|&j| BEFORE_TONE.contains(&w[j].as_str()))
                    .map_or(0, |j| j + 1);
                all.push(w[from..i].to_vec());
            }
        }
    }
    all
}

/// Whether `looks` (one part of them, between commas) name `heritage` as a
/// whole phrase of its own: its words in a row, not joined to a word
/// before them that makes it part of another heritage ([`compound`]); one
/// that is a colour too only capitalised as a name is
/// ([`rules::names_people`]: "Black woman, braids", never "Black leather
/// jacket").
fn names(looks: &[(&str, String)], heritage: &[String]) -> bool {
    let n = heritage.len();
    let coloured = n == 1 && rules::COLOURED.contains(&heritage[0].as_str());
    let next = |at: usize| looks.get(at + 1).map(|w| w.0);
    (0..(looks.len() + 1).saturating_sub(n)).any(|at| {
        let here = (0..n).all(|k| looks[at + k].1 == heritage[k])
            && (!coloured || rules::names_people(looks[at].0, at == 0, next(at)));
        let joined = at > 0 && compound(looks[at - 1].0);
        here && !joined
    })
}

impl Artist {
    /// The artist as the trace says them: "Tracy Chapman, woman, African
    /// American, dark brown skin".
    pub fn said(&self) -> String {
        let described = self.described();
        let named = [self.singer.as_str(), described.as_str()];
        let parts: Vec<&str> = named.into_iter().filter(|p| !p.is_empty()).collect();
        parts.join(", ")
    }

    /// The artist as the plan is told them, no name: "woman, African
    /// American, dark brown skin".
    pub fn described(&self) -> String {
        let parts = [self.gender.clone(), self.kin()];
        let parts: Vec<String> = parts.into_iter().filter(|p| !p.is_empty()).collect();
        parts.join(", ")
    }

    /// The artist's people: their heritage and skin tone, "African
    /// American, dark brown skin".
    pub fn kin(&self) -> String {
        match self.skin.is_empty() {
            true => self.heritage.clone(),
            false => format!("{}, {} skin", self.heritage, self.skin),
        }
    }

    /// Whether `looks` (a character's, or who the song's crowd is) share
    /// the artist's heritage or skin tone: the heritage as a whole phrase
    /// of its own ([`names`]), or the skin tone as the whole tone the looks
    /// say before "skin" ([`tones`]), either as said or as [`SAME`] says
    /// it ("Black" for "African American"). Looks that share neither are
    /// asked again, told the artist; the model keeps them where the lyrics
    /// say otherwise.
    pub fn shares(&self, looks: &str) -> bool {
        // Each part between commas apart: "Woman, African American" names it.
        let parts: Vec<Vec<(&str, String)>> = looks.split([',', ';', '.']).map(words).collect();
        let heritage =
            (alike(&self.heritage).iter()).any(|h| parts.iter().any(|part| names(part, h)));
        let tones = tones(looks);
        let skin = alike(&self.skin).iter().any(|s| tones.contains(s));
        heritage || skin
    }
}

/// The artist in the model's `answer` ([`ask`]); none where it does not
/// know them (or holds no JSON) or names no heritage (each said in
/// `notes`). A heritage is taken as named, mixed or not: it is the
/// artist's own.
pub fn read(answer: &str, notes: &mut Vec<String>) -> Option<Artist> {
    let Some(value) = repair::json(answer, notes) else {
        notes.push("who the artist is is not said".into());
        return None;
    };
    let part = |key: &str| {
        let t = text(value.get(key)).unwrap_or_default();
        t.trim().trim_end_matches('.').trim().to_owned()
    };
    let known = repair::yes(value.get("known")) != Some(false);
    let skin = part("skin");
    let skin = match says_skin(&skin) {
        true => skin
            .trim_end_matches("skinned")
            .trim_end_matches("skin")
            .trim_end_matches([' ', '-'])
            .to_owned(),
        false => skin,
    };
    let artist = Artist {
        singer: part("singer"),
        heritage: part("heritage"),
        skin,
        gender: part("gender"),
    };
    if !known || artist.heritage.is_empty() {
        notes.push(format!(
            "who the artist is is not known (answered {}): no anchor",
            answer.trim().replace('\n', " ")
        ));
        return None;
    }
    Some(artist)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The artist of `heritage`, of `skin` tone.
    fn of(heritage: &str, skin: &str) -> Artist {
        Artist {
            singer: "someone".into(),
            heritage: heritage.into(),
            skin: skin.into(),
            gender: "man".into(),
        }
    }

    /// A known artist is read whole ("skin" taken off its tone, a mixed
    /// heritage kept as named), said by name in the trace and without it
    /// to the plan; one not known, or of no heritage, is no anchor.
    #[test]
    fn an_artist_is_an_anchor_only_where_known() {
        let mut notes = Vec::new();
        let answer = "```json\n{\"known\": \"yes\", \"singer\": \"Tracy Chapman\", \"heritage\": \
                      \"African American\", \"skin\": \"dark brown skin\", \"gender\": \
                      \"woman\"}\n```";
        let artist = read(answer, &mut notes).expect("known");
        assert_eq!(
            artist.said(),
            "Tracy Chapman, woman, African American, dark brown skin"
        );
        assert_eq!(
            artist.described(),
            "woman, African American, dark brown skin"
        );
        assert_eq!(artist.kin(), "African American, dark brown skin");
        let mixed = "{\"known\": true, \"heritage\": \"mixed Black and white\", \"skin\": \"tan\"}";
        assert_eq!(
            read(mixed, &mut notes).expect("named").heritage,
            "mixed Black and white"
        );
        for unknown in [
            "{\"known\": false}",
            "{\"known\": \"no\", \"heritage\": \"Irish\"}",
            "{\"known\": true, \"heritage\": \"\", \"skin\": \"pale\"}",
            "I do not know.",
        ] {
            assert_eq!(read(unknown, &mut notes), None, "{unknown}");
        }
        assert!(notes.iter().any(|n| n.contains("no anchor")));
        let song = crate::core::story::tests::song();
        assert!(ask(&song).expect("an artist").contains("The Example Band"));
        let nameless = Song {
            artist: String::new(),
            ..song
        };
        assert_eq!(ask(&nameless), None);
    }

    /// Looks share the artist's heritage as a phrase of its own, or the
    /// whole skin tone said before "skin", as written or as its like:
    /// never a colour of hair or clothes, a part of a tone, or a heritage
    /// inside another, as the real answers of feltstories4 had them.
    #[test]
    fn looks_share_the_artist_s_heritage_or_whole_tone() {
        let outkast = of("African American", "dark");
        assert!(!outkast.shares("A grown woman, medium build, long dark hair, olive skin"));
        assert!(outkast.shares("A grown man with dark skin, short hair"));
        assert!(
            outkast.shares("A Black woman in her 30s, braids"),
            "Black is African American"
        );
        assert!(outkast.shares("woman, African-American, in her 20s"));
        let brown = of("Jamaican", "brown");
        assert!(!brown.shares("A young Latina woman, light brown skin"));
        assert!(brown.shares("a man, brown-skinned, in his 50s"));
        assert!(!brown.shares("a black leather jacket, light skin"));
        let american = of("American", "Caucasian");
        assert!(!american.shares("African American man, 60s, dark skin"));
        assert!(!american.shares("a Mexican-American woman, tan skin"));
        assert!(!american.shares("Native American elder, copper skin"));
        assert!(american.shares("an American man in his 40s, ruddy skin"));
        assert!(
            american.shares("a woman, white skin, red hair"),
            "white is Caucasian"
        );
        // A colour is a heritage only capitalised, and as a part's first
        // word only alone or before a person ("Black woman", "Woman,
        // Black", never "Black leather jacket", "White-haired man"); a word
        // before a heritage joins it only where it is one itself ("Young
        // Black woman", "Tall African American man", "Woman African
        // American" name it; the looks' own format, "Woman, African
        // American, …", too).
        let chapman = of("African American", "dark brown");
        assert!(!chapman.shares("Latina woman, light skin, a black leather jacket"));
        assert!(chapman.shares("A Black woman, braids"));
        assert!(outkast.shares("Woman, African American, in her 20s"));
        assert!(!chapman.shares("Black leather jacket, light skin"));
        assert!(chapman.shares("Black woman, braids"));
        assert!(chapman.shares("Woman, Black, 30s"));
        assert!(chapman.shares("Woman African American, 40s"));
        assert!(!of("Caucasian", "pale").shares("White-haired man, olive skin"));
        assert!(chapman.shares("Young Black woman, short braids"));
        assert!(chapman.shares("Tall African American man, 40s"));
        assert!(!american.shares("a Black American man, 30s, dark skin"));
        assert!(!american.shares("an Irish American woman, freckles"));
    }
}
