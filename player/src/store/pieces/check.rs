//! The checker: whether a song's pieces stand, upstream first.
//!
//! A piece stands ([`State::Current`]) where its manifest says it was made
//! in the format and by the maker (version and parameters) the registry
//! names now, from inputs whose views are, byte for byte, the views now. A
//! piece whose input piece does not stand waits for it
//! ([`State::Waiting`]): nothing is ever made from a provisional input.
//! A piece made again whose outputs give the same views makes nothing
//! after it again: its dependants' recorded views still match.

use std::collections::HashMap;
use std::io;

use super::manifest::Manifest;
use super::view::Digest;
use super::{Input, Kind, Piece, PieceId, Source, View};

/// Where a piece of a song stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    /// Made, and still what it would be made of now.
    Current,
    /// Made, but of something else: why.
    Stale(Vec<Why>),
    /// Not made (or not whole).
    Missing,
    /// It cannot be judged nor made now: this input (its source's label)
    /// does not stand or is not to be had.
    Waiting(String),
}

/// Why a piece made does not stand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// Its format changed.
    Format,
    /// Its maker's version or parameters changed.
    Maker,
    /// The view of a declared input changed (or came, or went).
    Input(Source, View),
    /// Its manifest names an input the registry no longer declares: its
    /// source's label and its view's.
    Dropped(String, String),
}

/// What the checker reads of a song.
pub trait World {
    /// The committed manifest of `piece`, its outputs verified; none where
    /// there is none (or none whole); an error where it cannot be read now.
    fn manifest(&self, piece: PieceId) -> io::Result<Option<Manifest>>;

    /// The fingerprint of `input`'s view of `piece` as it is now; none
    /// where it is not to be had (an optional input: absent); an error
    /// where it cannot be read now (what reads it waits).
    fn digest(&self, piece: &Piece, input: &Input) -> io::Result<Option<Digest>>;
}

/// Where `piece` stands, made as `manifest` says, its inputs' views now
/// `now` (each input's, in its order: none where it is not to be had).
pub fn judge(piece: &Piece, manifest: Option<&Manifest>, now: &[Option<Digest>]) -> State {
    assert_eq!(now.len(), piece.inputs.len(), "{}", piece.id.0);
    if let Some(input) = wanting(piece, now) {
        return State::Waiting(input);
    }
    let Some(m) = manifest else {
        return State::Missing;
    };
    let mut why = Vec::new();
    if (m.format.0.as_str(), m.format.1) != (piece.format.name, piece.format.version) {
        why.push(Why::Format);
    }
    let maker = &piece.maker;
    if (m.maker.0.as_str(), m.maker.1, m.maker.2)
        != (maker.name, maker.version, maker.params_hash())
    {
        why.push(Why::Maker);
    }
    for (input, digest) in piece.inputs.iter().zip(now) {
        let then = m.input(&input.from.label(), &input.view.label());
        // An optional input gone since (the stems pruned for room) is not
        // a change of what was made: only one that came, or differs.
        let gone = input.optional && digest.is_none();
        if then != digest.as_ref() && !gone {
            why.push(Why::Input(input.from, input.view));
        }
    }
    let declared = |from: &str, view: &str| {
        (piece.inputs.iter()).any(|i| i.from.label() == from && i.view.label() == view)
    };
    for gone in m.inputs.iter().filter(|i| !declared(&i.from, &i.view)) {
        why.push(Why::Dropped(gone.from.clone(), gone.view.clone()));
    }
    if why.is_empty() {
        State::Current
    } else {
        State::Stale(why)
    }
}

/// The first input of `piece` not to be had now (its source's label), of
/// its inputs' fingerprints `now`: none where every one it needs is there.
/// A piece is never made, nor committed, while one is wanting.
pub fn wanting(piece: &Piece, now: &[Option<Digest>]) -> Option<String> {
    (piece.inputs.iter().zip(now))
        .find(|(input, digest)| digest.is_none() && !input.optional)
        .map(|(input, _)| input.from.label())
}

/// `piece` as `world` has it now: its committed manifest where it stands
/// ([`State::Current`]); none where it does not; an error where it cannot be
/// read now.
pub fn standing(piece: &Piece, world: &dyn World) -> io::Result<Option<Manifest>> {
    let manifest = world.manifest(piece.id)?;
    let state = judge(piece, manifest.as_ref(), &digests(piece, world)?);
    Ok(manifest.filter(|_| state == State::Current))
}

/// The fingerprints of `piece`'s inputs now, as `world` has them, in the
/// piece's order; an error where one cannot be read now (nothing is made
/// nor judged stale for that).
pub fn digests(piece: &Piece, world: &dyn World) -> io::Result<Vec<Option<Digest>>> {
    (piece.inputs.iter())
        .map(|input| world.digest(piece, input))
        .collect()
}

/// Every piece of `pieces` (upstream first) for a song, as `world` has
/// it: a piece one of whose input pieces does not stand waits for it
/// (an optional one not made is taken as absent). An error where a
/// manifest cannot be read now.
pub fn check(pieces: &[Piece], world: &dyn World) -> io::Result<Vec<(PieceId, State)>> {
    let mut states: HashMap<PieceId, State> = HashMap::new();
    let mut out = Vec::new();
    for piece in pieces {
        let mut waiting = None;
        for input in piece.inputs {
            let Source::Piece(up) = input.from else {
                continue;
            };
            let state = states
                .get(&up)
                .unwrap_or_else(|| panic!("{} reads {} before it is declared", piece.id.0, up.0));
            let absent = input.optional && *state == State::Missing;
            if *state != State::Current && !absent {
                waiting = Some(up.0.to_owned());
                break;
            }
        }
        let state = match waiting {
            Some(up) => State::Waiting(up),
            None => judge(
                piece,
                world.manifest(piece.id)?.as_ref(),
                &digests(piece, world)?,
            ),
        };
        states.insert(piece.id, state.clone());
        out.push((piece.id, state));
    }
    Ok(out)
}

/// The pieces to make now, in order: derived ones (never a fetched one)
/// that are stale or not made, every input of theirs standing.
pub fn due(pieces: &[Piece], states: &[(PieceId, State)]) -> Vec<PieceId> {
    (states.iter())
        .filter(|(_, s)| matches!(s, State::Stale(_) | State::Missing))
        .filter(|(id, _)| {
            super::find(pieces, *id).is_some_and(|p| matches!(p.kind, Kind::Derived(_)))
        })
        .map(|(id, _)| *id)
        .collect()
}
