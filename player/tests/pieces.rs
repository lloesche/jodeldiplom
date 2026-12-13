//! `docs/song-pieces.md` is the registry's table
//! (`jodeldiplom::store::pieces::table`), never written by hand: a piece
//! added or changed in the code without the document fails here. Run the
//! tests with `UPDATE_PIECES=1` to write it anew.

#![allow(
    clippy::disallowed_methods,
    reason = "tests: the document written anew when UPDATE_PIECES asks"
)]

use std::path::PathBuf;

#[test]
fn pieces_table_is_current() {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../docs/song-pieces.md");
    let table = jodeldiplom::store::pieces::table();
    if std::env::var_os("UPDATE_PIECES").is_some() {
        durable::write_atomic(&file, table.as_bytes()).unwrap();
    }
    let kept = std::fs::read_to_string(&file).unwrap_or_default();
    assert!(
        kept == table,
        "docs/song-pieces.md is not the registry's table: run the tests with \
         UPDATE_PIECES=1 to write it anew.\nThe table now:\n{table}"
    );
}
