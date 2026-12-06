//! What the player keeps on disk between runs, every file through the
//! `durable` crate.
//!
//! - Where: the two folders, the settings and the data ([`dirs`]), and a
//!   move of the data folder that no interruption loses ([`mover`]).
//! - What each kind of file holds, and the version it is read in
//!   ([`cache`]: the schemas).
//! - The user's own, beside the settings file or in the data folder: the
//!   session and the queues saved ([`session`]), the beat grids fixed by
//!   hand ([`grids`]), the singer's delays ([`delays`]), the best scores
//!   ([`scores`]), the singing kept ([`keep`]) and the Shader tab's looks
//!   ([`looks`]). The user's instruments, jingles and themes are read
//!   through [`crate::library`] and [`crate::themes`], and written on one
//!   thread ([`library`]).
//! - Every song's folder, named by the hash of its bytes, and the index of
//!   the songs known ([`song`]); the old layout, a folder a kind, taken to
//!   it once ([`rekey`]).
//! - What could be made again: the stems kept ([`stems`]). The workers
//!   keep the rest of it ([`crate::work`]); a song's pieces, what each is
//!   made from and when it is made again, in one registry ([`pieces`]).
//! - The thread a store writes its files on, in the order asked
//!   ([`writer`]).

pub mod cache;
pub mod delays;
pub mod dirs;
pub mod grids;
pub mod keep;
pub mod library;
pub mod looks;
pub mod mover;
pub mod names;
pub mod pieces;
pub mod rekey;
pub mod scores;
pub mod session;
pub mod song;
pub mod stems;
pub mod writer;
