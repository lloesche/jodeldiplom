//! The moments the user edited in their themes (layout version 6:
//! `themes/<theme>/moments/<moment>.toml`, a moment's tracks and notes
//! playing at some tiers) taken into the jingles ([`plan`]), split as the
//! built-in ones were: a jingle a tier (each played by the event of that
//! rung or tier: [`events_of`]), tiers alike one jingle, nothing of the
//! game left in it (a track's levels by tier its level at that tier, its
//! degrees following the ladder or the count following the transpose, a
//! call saying that tier's word).
//!
//! - **Plain's** edit keeps the built-in name (`word-x4`, the user's edit
//!   of that jingle, every theme's).
//! - **Another theme's** becomes a jingle of the user's named after the
//!   theme (`Winter word-x4`), its events mapped to it in the theme's
//!   `events.toml`.
//!
//! Where an edit splits otherwise than the built-in one did, the theme's
//! `events.toml` maps each event to its jingle; a jingle that played an
//! edited one inside it (a rung its stinger) is copied, the copy playing
//! the edit (in Plain, as the user's edit of it). Each jingle named apart
//! from its moment keeps the moment's name for its seed
//! ([`Jingle::named`]), so it sounds as it did. A file that does not read,
//! or of a folder that is no theme, is kept apart.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use toml::{Table, Value};

use super::{apart, capitalised, relative, Step};
use crate::events::{By, EventId};
use crate::jingle::{Jingle, Jingles, Toml, Track};
use crate::library::Item;
use crate::store::dirs::Data;
use crate::themes::{events, user_file, Source, Themes, PLAIN};
use crate::tiers::Tier;

/// A theme's old folder of moments.
const FOLDER: &str = "moments";

/// The tiers a moment was played at: none (under the first), then each.
fn every_tier() -> Vec<Option<Tier>> {
    std::iter::once(None).chain(Tier::ALL.map(Some)).collect()
}

/// The events that played the moment `moment` (as the conductor played
/// it), each at its tier: its kind's (a moment was a kind of event; the
/// diploma's chime is the points', its stinger the best streak's).
fn events_of(moment: &str) -> Vec<(EventId, Option<Tier>)> {
    let kind = match moment {
        "chime" => "points",
        "stinger" => "best",
        // Kinds that were no moments.
        "points" | "best" => return Vec::new(),
        m => m,
    };
    EventId::of_kind(kind).map(|e| (e, e.tier())).collect()
}

/// `tier` as a moment's file wrote it.
fn tier_name(tier: Option<Tier>) -> &'static str {
    tier.map_or("none", Tier::name)
}

/// Whether a table of a moment's file (a track, a note) plays at `tier`:
/// its `tiers` name it, or it has none.
fn plays_at(table: &Table, tier: Option<Tier>) -> bool {
    (table.get("tiers").and_then(Value::as_array))
        .is_none_or(|a| a.iter().any(|v| v.as_str() == Some(tier_name(tier))))
}

/// A number of a moment's file (an integer is one too).
fn number(v: &Value) -> Option<f64> {
    v.as_float().or_else(|| v.as_integer().map(|i| i as f64))
}

/// The moments a jingle's table plays inside it: each its track's place
/// there (the track names no jingle until it is found), the moment and the
/// tier.
type Subs = Vec<(usize, String, Option<Tier>)>;

/// The moment `old` (a file's table) at `tier` as a jingle's table (no
/// tracks where nothing of it plays there), and the moments it plays
/// inside it.
fn at_tier(old: &Table, tier: Option<Tier>) -> (Table, Subs) {
    let mut tracks = Vec::new();
    let mut subs = Subs::new();
    let empty = Vec::new();
    let old_tracks = old.get("track").and_then(Value::as_array).unwrap_or(&empty);
    for track in old_tracks.iter().filter_map(Value::as_table) {
        if !plays_at(track, tier) {
            continue;
        }
        let kind = track.get("kind").and_then(Value::as_str).unwrap_or("");
        if kind == "call" && tier.is_none() {
            continue;
        }
        let mut new = Table::new();
        for (key, value) in track {
            match key.as_str() {
                "tiers" | "tier_level" => {}
                "follows" => {
                    if value.as_str().is_some_and(|f| f != "none") {
                        new.insert("transposes".into(), Value::Boolean(true));
                    }
                }
                "kind" if kind == "moment" => {
                    new.insert("kind".into(), Value::String("jingle".into()));
                }
                "moment" => {
                    let sub = value.as_str().unwrap_or("").to_owned();
                    subs.push((tracks.len(), sub, tier));
                }
                "says" => {
                    let t = tier.unwrap_or(Tier::TOP);
                    let word = match value.as_str() {
                        Some("times") => format!("times {}", t.multiplier()),
                        _ => t.name().to_lowercase(),
                    };
                    new.insert("says".into(), Value::String(word));
                }
                "notes" => {
                    let notes: Vec<Value> = (value.as_array().unwrap_or(&empty).iter())
                        .filter_map(Value::as_table)
                        .filter(|n| plays_at(n, tier))
                        .map(|n| {
                            let mut n = n.clone();
                            n.remove("tiers");
                            Value::Table(n)
                        })
                        .collect();
                    new.insert("notes".into(), Value::Array(notes));
                }
                _ => {
                    new.insert(key.clone(), value.clone());
                }
            }
        }
        // A level by tier: the track's level at this one.
        let by_tier = (track.get("tier_level").and_then(Value::as_table))
            .and_then(|l| l.get(tier_name(tier)))
            .and_then(number);
        if let Some(f) = by_tier.filter(|&f| f != 1.0) {
            let level = new.get("level").and_then(number).unwrap_or(1.0);
            new.insert("level".into(), Value::Float(level * f));
        }
        tracks.push(Value::Table(new));
    }
    let mut table: Table = (old.iter())
        .filter(|(k, _)| *k != "track")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    table.insert("track".into(), Value::Array(tracks));
    (table, subs)
}

/// The tracks of a jingle's table.
fn tracks_of(table: &Table) -> &[Value] {
    table
        .get("track")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

/// The jingles there are as this plan goes (the built-in ones, the user's,
/// and those planned), and the events' lines each theme has (planned); the
/// user's jingles as the plan found them, and the names it has given (what
/// a new one's is free of).
struct World {
    themes: Themes,
    built_in: Themes,
    jingles: BTreeMap<String, Jingle>,
    lines: BTreeMap<String, BTreeMap<String, String>>,
    library: Jingles,
    named: Vec<String>,
}

impl World {
    /// The jingle `event` plays in `theme`, as the world has it now.
    fn resolve(&self, theme: &str, event: &str) -> Option<String> {
        let there = |j: &str| self.jingles.contains_key(j);
        for t in self.themes.chain(theme) {
            let planned = self.lines.get(t).and_then(|l| l.get(event));
            if let Some(j) = planned.filter(|j| there(j)) {
                return Some(j.clone());
            }
            let built = (events::maps(&self.built_in, t).mappings(event).into_iter())
                .find(|m| m.from == crate::themes::table::Mapped::Own(Source::BuiltIn));
            if let Some(m) = built.filter(|m| there(&m.value)) {
                return Some(m.value);
            }
        }
        there(event).then(|| event.to_owned())
    }

    /// The jingle the moment `moment` at `tier` is in `theme` as the world
    /// has it: its event's there, else (a moment played inside others
    /// alone: a phrase's call) the jingle named like it.
    fn of_moment(&self, theme: &str, moment: &str, tier: Option<Tier>) -> Option<String> {
        match events_of(moment).into_iter().find(|(_, t)| *t == tier) {
            Some((e, _)) => self.resolve(theme, e.name()),
            None => self.jingles.contains_key(moment).then(|| moment.to_owned()),
        }
    }

    /// A name for a jingle of the user's in `theme` like `wish`
    /// ([`crate::library::Collection::free_name`]; in Plain a built-in
    /// one's, as its edit).
    fn free_name(&mut self, theme: &str, wish: &str) -> Option<String> {
        let edit = (theme == PLAIN).then_some(Toml);
        self.library.free_name(wish, edit, &mut self.named)
    }
}

/// An old moment's file: its name, where it is, what it holds.
type OldFile = (String, PathBuf, Vec<u8>);

/// The moment a jingle was made of: its seed (the built-in split's are
/// seeded by theirs, as this plan seeds those it names apart), else its
/// name.
fn moment_of(j: &Jingle) -> &str {
    j.seed.as_deref().unwrap_or(&j.name)
}

/// The steps of taking the user's moments in the data folder `data` into
/// the jingles: the jingles and the themes' events written, and the
/// moments' files removed (none: there are none). A file kept apart is
/// named apart from `taken`.
pub(super) fn plan(data: &Data, taken: &mut Vec<PathBuf>) -> (Vec<Step>, Vec<Step>) {
    let dir = data.themes();
    let themes = Themes::over(&dir);
    let mut files: Vec<(String, Vec<OldFile>)> = Vec::new();
    for theme in crate::store::mover::names(&dir) {
        let Some(folder) = user_file(&dir, &theme, FOLDER) else {
            continue;
        };
        let found: Vec<OldFile> = (crate::store::mover::names(&folder).into_iter())
            .filter(|f| !durable::is_temporary(f))
            .filter_map(|f| {
                let path = folder.join(&f);
                let bytes = crate::store::mover::read(&path).ok()?;
                Some((f, path, bytes))
            })
            .collect();
        if !found.is_empty() {
            files.push((theme, found));
        }
    }
    if files.is_empty() {
        return (Vec::new(), Vec::new());
    }
    // The bases first: a theme sees what its bases' edits became.
    files.sort_by_key(|(t, _)| themes.chain(t).len());
    let library = Jingles::over(data.jingles());
    let mut world = World {
        built_in: Themes::built_in(),
        jingles: (library.list().into_iter())
            .filter_map(|e| Some((e.name.clone(), library.get(&e.name)?)))
            .collect(),
        lines: BTreeMap::new(),
        themes,
        library,
        named: Vec::new(),
    };
    let (mut writes, mut removes) = (Vec::new(), Vec::new());
    for (theme, found) in files {
        let mut edits: BTreeMap<String, Table> = BTreeMap::new();
        for (file, path, bytes) in found {
            removes.push(Step::Remove(relative(data, &path)));
            let read = (file.strip_suffix(".toml"))
                .filter(|_| !world.themes.chain(&theme).is_empty())
                .zip(std::str::from_utf8(&bytes).ok())
                .and_then(|(m, text)| Some((m.to_owned(), toml::from_str::<Table>(text).ok()?)));
            match read {
                Some((m, table)) => {
                    edits.insert(m, table);
                }
                None => {
                    crate::trace::note(format_args!(
                        "migrate: {theme}/{FOLDER}/{file} is kept apart: no moment of a theme"
                    ));
                    let at = apart(
                        data,
                        &[crate::store::dirs::THEMES, &theme, FOLDER],
                        &path,
                        taken,
                    );
                    writes.push(Step::Write(relative(data, &at), bytes));
                }
            }
        }
        writes.extend(theme_jingles(data, &theme, &edits, &mut world));
    }
    // Each theme's events' lines, written whole.
    for (theme, lines) in &world.lines {
        let Some(file) = user_file(&dir, theme, events::FILE) else {
            continue;
        };
        let table: Table = (lines.iter())
            .map(|(e, j)| (e.clone(), Value::String(j.clone())))
            .collect();
        if let Ok(text) = crate::themes::table::table_text(&table) {
            writes.push(Step::Write(relative(data, &file), text.into_bytes()));
        }
    }
    (writes, removes)
}

/// A moment at a tier as a jingle's table, and the moments inside it.
type Made = (Table, Subs);

/// A moment's tiers alike as one jingle: its name, the moment, the tiers,
/// its table and the moments it plays inside it.
struct Group {
    name: String,
    moment: String,
    tiers: Vec<Option<Tier>>,
    table: Table,
    subs: Subs,
}

/// The jingles `theme`'s edited moments `edits` become in `world` (and
/// the copies of those that play them), each a step writing its file; the
/// world told them and the theme's events' lines.
fn theme_jingles(
    data: &Data,
    theme: &str,
    edits: &BTreeMap<String, Table>,
    world: &mut World,
) -> Vec<Step> {
    let base = |m: &str| match theme == PLAIN {
        true => m.to_owned(),
        false => format!("{} {m}", capitalised(theme)),
    };
    // Each edited moment at each tier it was played at (by its events, or
    // inside another edited one), and how its jingles are named apart.
    let mut wanted: BTreeSet<(String, Option<Tier>)> = BTreeSet::new();
    let mut naming: BTreeMap<String, By> = BTreeMap::new();
    for m in edits.keys() {
        let events = events_of(m);
        let (tiers, by) = match events.as_slice() {
            [] => played_inside(world, theme, m),
            e => (e.iter().map(|(_, t)| *t).collect(), e[0].0.by()),
        };
        naming.insert(m.clone(), by.unwrap_or(By::Rung));
        wanted.extend(tiers.into_iter().map(|t| (m.clone(), t)));
    }
    let mut at: BTreeMap<(String, Option<Tier>), Made> = BTreeMap::new();
    let mut todo: Vec<(String, Option<Tier>)> = wanted.into_iter().collect();
    while let Some((m, t)) = todo.pop() {
        if at.contains_key(&(m.clone(), t)) {
            continue;
        }
        let (table, subs) = at_tier(&edits[&m], t);
        for (_, sub, tier) in &subs {
            if edits.contains_key(sub) {
                todo.push((sub.clone(), *tier));
            }
        }
        at.insert((m, t), (table, subs));
    }
    // Each moment's tiers alike (the same table, the same moments inside
    // it) made one jingle, named; an empty one only where an event played
    // something there as built (silent now).
    let mut names: BTreeMap<(String, Option<Tier>), String> = BTreeMap::new();
    let mut groups: Vec<Group> = Vec::new();
    for m in edits.keys() {
        let mut mine: Vec<(Vec<Option<Tier>>, &Made)> = Vec::new();
        for t in every_tier() {
            let Some(made) = at.get(&(m.clone(), t)) else {
                continue;
            };
            let silent_as_built = (events_of(m).iter())
                .filter(|(_, et)| *et == t)
                .all(|(e, _)| world.resolve(theme, e.name()).is_none());
            if tracks_of(&made.0).is_empty() && silent_as_built {
                continue;
            }
            match mine.iter_mut().find(|(_, g)| *g == made) {
                Some((ts, _)) => ts.push(t),
                None => mine.push((vec![t], made)),
            }
        }
        // Named after the event of its first tier, as the built-in ones
        // (`riser-x16`, also the top rung's); one played inside others
        // alone, after the moment where it is one jingle.
        let single = mine.len() == 1 && events_of(m).is_empty();
        for (ts, (table, subs)) in mine {
            let wish = match single {
                true => base(m),
                false => format!("{}{}", base(m), naming[m].suffix(ts[0])),
            };
            let Some(name) = world.free_name(theme, &wish) else {
                continue;
            };
            for &t in &ts {
                names.insert((m.clone(), t), name.clone());
            }
            groups.push(Group {
                name,
                moment: m.clone(),
                tiers: ts,
                table: table.clone(),
                subs: subs.clone(),
            });
        }
    }
    let mut steps = Vec::new();
    let mut made: Vec<Jingle> = Vec::new();
    for Group {
        name,
        moment: m,
        tiers: ts,
        mut table,
        subs,
    } in groups
    {
        // The jingles inside it found: the theme's edit, else what the
        // world plays there; one there is none of left out.
        let tracks: Vec<Value> = (tracks_of(&table).iter().cloned().enumerate())
            .filter_map(|(k, mut v)| {
                if let Some((_, sub, tier)) = subs.iter().find(|(at, ..)| *at == k) {
                    let found = (names.get(&(sub.clone(), *tier)).cloned())
                        .or_else(|| world.of_moment(theme, sub, *tier))?;
                    v.as_table_mut()?
                        .insert("jingle".into(), Value::String(found));
                }
                Some(v)
            })
            .collect();
        table.insert("track".into(), Value::Array(tracks));
        let text = toml::to_string(&table).unwrap_or_default();
        match Jingle::read(&m, &text) {
            Ok(j) => {
                let j = j.named(&name);
                let said = (ts.iter())
                    .map(|t| tier_name(*t))
                    .collect::<Vec<_>>()
                    .join(", ");
                let head = format!("# {theme}'s moment {m}, as the user kept it (at {said}).\n");
                let file = data.jingles().join(format!("{name}.toml"));
                steps.push(Step::Write(
                    relative(data, &file),
                    (head + &j.to_text()).into_bytes(),
                ));
                made.push(j);
            }
            Err(e) => crate::trace::note(format_args!(
                "migrate: {theme}'s moment {m} does not make a jingle ({e}): left out"
            )),
        }
    }
    // The events of the edited moments, each mapped where the world plays
    // another jingle for it.
    let mut lines: BTreeMap<String, String> = BTreeMap::new();
    for m in edits.keys() {
        for (e, t) in events_of(m) {
            if let Some(name) = names.get(&(m.clone(), t)) {
                if world.resolve(theme, e.name()).as_ref() != Some(name) {
                    lines.insert(e.name().to_owned(), name.clone());
                }
            }
        }
    }
    for j in made {
        world.jingles.insert(j.name.clone(), j);
    }
    // The events of the other moments whose jingle plays an edited one
    // inside it: a copy playing the edit.
    for e in EventId::all() {
        if lines.contains_key(e.name()) {
            continue;
        }
        let Some(was) = world.resolve(theme, e.name()) else {
            continue;
        };
        if let Some(copy) = copied(data, theme, (&was, e.tier()), &names, world, &mut steps) {
            if copy != was {
                lines.insert(e.name().to_owned(), copy);
            }
        }
    }
    world
        .lines
        .entry(theme.to_owned())
        .or_default()
        .extend(lines);
    steps
}

/// The tiers the moment `moment`, which no event plays itself (a phrase's
/// call), is played at in `theme` as the world has it: inside the jingles
/// the events play there, at theirs (none of them: under the first, a
/// jingle of its own); and how the first of those events is named apart
/// from its kind's others (its jingles are named so too).
fn played_inside(world: &World, theme: &str, moment: &str) -> (Vec<Option<Tier>>, Option<By>) {
    let mut tiers: Vec<Option<Tier>> = Vec::new();
    let mut by = None;
    for e in EventId::all() {
        let mut next: Vec<String> = world.resolve(theme, e.name()).into_iter().collect();
        let mut seen: Vec<String> = Vec::new();
        while let Some(name) = next.pop() {
            let Some(j) = world.jingles.get(&name).filter(|_| !seen.contains(&name)) else {
                continue;
            };
            seen.push(name);
            if moment_of(j) == moment && !tiers.contains(&e.tier()) {
                tiers.push(e.tier());
                by = by.or(e.by());
            }
            next.extend(j.names());
        }
    }
    if tiers.is_empty() {
        tiers.push(None);
    }
    (tiers, by)
}

/// The jingle `was` (played at `tier`) as `theme` plays it with its edits
/// `edited`: itself, where nothing inside it is edited; else a copy
/// playing the edits (Plain's under its own name, another theme's named
/// after the theme), its step written. None where no name is free.
fn copied(
    data: &Data,
    theme: &str,
    (was, tier): (&str, Option<Tier>),
    edited: &BTreeMap<(String, Option<Tier>), String>,
    world: &mut World,
    steps: &mut Vec<Step>,
) -> Option<String> {
    let j = world.jingles.get(was)?.clone();
    let mut subs: Vec<(usize, String)> = Vec::new();
    for (k, t) in j.tracks().iter().enumerate() {
        let Track::Jingle(sub) = t else {
            continue;
        };
        let inner = world
            .jingles
            .get(&sub.jingle)
            .map(|s| moment_of(s).to_owned());
        let to = match inner.and_then(|m| edited.get(&(m, tier))) {
            Some(edit) => edit.clone(),
            None => copied(data, theme, (&sub.jingle, tier), edited, world, steps)?,
        };
        if to != sub.jingle {
            subs.push((k, to));
        }
    }
    if subs.is_empty() {
        return Some(was.to_owned());
    }
    let wish = match theme == PLAIN {
        true => was.to_owned(),
        false => format!("{} {was}", capitalised(theme)),
    };
    // Copied already (another event plays it too): that copy.
    let name = match world.named.contains(&wish) {
        true => wish,
        false => world.free_name(theme, &wish)?,
    };
    let mut copy = j.named(&name);
    copy.edit_tracks(|tracks| {
        for (k, to) in subs {
            if let Some(Track::Jingle(sub)) = tracks.get_mut(k) {
                sub.jingle = to;
            }
        }
    });
    let head = format!("# {theme}'s {was}, playing the moments the user kept in it.\n");
    let file = data.jingles().join(format!("{name}.toml"));
    steps.push(Step::Write(
        relative(data, &file),
        (head + &copy.to_text()).into_bytes(),
    ));
    world.jingles.insert(name.clone(), copy);
    Some(name)
}
