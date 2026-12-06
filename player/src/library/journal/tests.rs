use super::*;

fn step(file: &str, new: Option<&str>, old: Option<&str>) -> Step {
    Step {
        file: file.to_owned(),
        new: new.map(|s| s.as_bytes().to_vec()),
        old: old.map(|s| s.as_bytes().to_vec()),
    }
}

/// A folder of its own named after `name`, with the files `files` in it.
fn folder(name: &str, files: &[(&str, &str)]) -> (jodel_testkit::TempDir, std::path::PathBuf) {
    let tmp = jodel_testkit::TempDir::new(name);
    let dir = tmp.join("instruments");
    durable::create_dir_all(&dir).unwrap();
    for (f, text) in files {
        durable::write_atomic(&dir.join(f), text.as_bytes()).unwrap();
    }
    (tmp, dir)
}

fn read(dir: &Path, f: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(f)).ok()
}

/// A journal reads back as written, every step's bytes (a line break, a
/// tab, none) as they were; one cut short, one longer, and one naming a
/// file outside its folder read as none.
#[test]
fn a_journal_reads_back_whole_or_not_at_all() {
    let steps = vec![
        step("Horns 1.txt", Some("engine saw\nlevel = 1\n"), None),
        step("Horns.txt", None, Some("engine pd\n\tx\n")),
        step("Horns 2.txt", Some("engine fm\n"), Some("")),
    ];
    let bytes = encode(&steps);
    assert_eq!(decode(&bytes), Some(steps));
    assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
    let mut longer = bytes.clone();
    longer.push(b'x');
    assert_eq!(decode(&longer), None);
    for bad in ["../x.txt", "a/b.txt", "noext", "x.t t"] {
        assert_eq!(
            decode(&encode(&[step(bad, Some("x"), None)])),
            None,
            "{bad}"
        );
    }
}

/// A change cut short by a crash (its journal left) is made whole by the
/// next look, the journal gone; with none there, nothing is done.
#[test]
fn a_change_cut_short_is_finished() {
    let (_tmp, dir) = folder("journal-finish", &[("Foo.txt", "engine saw\n")]);
    let steps = vec![
        step("Foo 1.txt", Some("engine saw\n"), None),
        step("Foo 2.txt", Some("engine fm\n"), None),
        step("Foo.txt", None, Some("engine saw\n")),
    ];
    durable::write_atomic(&dir.join(FILE), &encode(&steps)).unwrap();
    // The first file made before the crash.
    durable::write_atomic(&dir.join("Foo 1.txt"), b"engine saw\n").unwrap();
    assert_eq!(finish(&dir).unwrap(), Finished::Done);
    assert!(!dir.join(FILE).exists());
    assert_eq!(read(&dir, "Foo.txt"), None);
    assert_eq!(read(&dir, "Foo 2.txt").as_deref(), Some("engine fm\n"));
    assert_eq!(read(&dir, "Foo 1.txt").as_deref(), Some("engine saw\n"));
    assert_eq!(finish(&dir).unwrap(), Finished::Nothing);
}

/// A new change finds a journal not finished: it is finished first, never
/// written over; then the new change is made.
#[test]
fn an_unfinished_journal_is_finished_before_a_new_change() {
    let (_tmp, dir) = folder("journal-pending", &[]);
    let pending = vec![step("Glow 2.txt", Some("engine pd\n"), None)];
    durable::write_atomic(&dir.join(FILE), &encode(&pending)).unwrap();
    let next = vec![step("Pop.txt", Some("engine fm\n"), None)];
    run(&dir, next).unwrap();
    assert_eq!(read(&dir, "Glow 2.txt").as_deref(), Some("engine pd\n"));
    assert_eq!(read(&dir, "Pop.txt").as_deref(), Some("engine fm\n"));
    assert!(!dir.join(FILE).exists());
}

/// Every write comes before every removal, whatever order the steps are
/// given in: a write that fails leaves every file there (the one to be
/// removed is still there), and the journal goes with the put-back.
#[test]
fn writes_come_before_removals_and_a_failure_puts_back() {
    let (_tmp, dir) = folder(
        "journal-order",
        &[("Foo.txt", "engine saw\n"), ("Bar.txt", "engine pd\n")],
    );
    let steps = vec![
        step("Foo.txt", None, Some("engine saw\n")),
        step("Bar.txt", Some("engine fm\n"), Some("engine pd\n")),
        step("Foo 2.txt", Some("engine fm\n"), None),
    ];
    let order: Vec<String> = ordered(steps.clone()).into_iter().map(|s| s.file).collect();
    assert_eq!(order, ["Bar.txt", "Foo 2.txt", "Foo.txt"]);
    let mut put_fails = |d: &Path, f: &str, b: Option<&[u8]>| match f {
        "Foo 2.txt" if b.is_some() => Err(io::Error::other("disk full")),
        _ => put(d, f, b),
    };
    assert!(run_by(&dir, steps, &mut put_fails).is_err());
    assert_eq!(read(&dir, "Foo.txt").as_deref(), Some("engine saw\n"));
    assert_eq!(read(&dir, "Bar.txt").as_deref(), Some("engine pd\n"));
    assert_eq!(read(&dir, "Foo 2.txt"), None);
    assert!(!dir.join(FILE).exists());
}

/// A put-back that fails too leaves the journal of the put-back: finished
/// at the next start, the files are as they were (the change the user was
/// told was not kept is not kept).
#[test]
fn a_failed_put_back_is_finished_at_the_next_start() {
    let (_tmp, dir) = folder("journal-put-back", &[("Bar.txt", "engine pd\n")]);
    let steps = vec![
        step("Bar.txt", Some("engine fm\n"), Some("engine pd\n")),
        step("New.txt", Some("engine saw\n"), None),
    ];
    let mut calls = 0;
    let mut put_fails = |d: &Path, f: &str, b: Option<&[u8]>| {
        calls += 1;
        match (f, calls) {
            // The second write fails, then the put-back of the first.
            ("New.txt", _) | ("Bar.txt", 3..) => Err(io::Error::other("locked")),
            _ => put(d, f, b),
        }
    };
    assert!(run_by(&dir, steps, &mut put_fails).is_err());
    assert_eq!(read(&dir, "Bar.txt").as_deref(), Some("engine fm\n"));
    assert!(dir.join(FILE).exists(), "the put-back's journal left");
    assert_eq!(finish(&dir).unwrap(), Finished::Done);
    assert_eq!(read(&dir, "Bar.txt").as_deref(), Some("engine pd\n"));
    assert_eq!(read(&dir, "New.txt"), None);
    assert!(!dir.join(FILE).exists());
}

/// A journal that does not read is set aside, the files left as they are,
/// and a change goes on past it.
#[test]
fn a_journal_that_does_not_read_is_set_aside() {
    let (_tmp, dir) = folder("journal-unread", &[("Foo.txt", "engine saw\n")]);
    durable::write_atomic(&dir.join(FILE), b"jodeldiplom-journal 2\nwhatever\n").unwrap();
    assert_eq!(finish(&dir).unwrap(), Finished::SetAside);
    assert!(!dir.join(FILE).exists());
    assert!(dir.join(SET_ASIDE).exists());
    assert_eq!(read(&dir, "Foo.txt").as_deref(), Some("engine saw\n"));
    run(&dir, vec![step("Pop.txt", Some("x"), None)]).unwrap();
    assert_eq!(read(&dir, "Pop.txt").as_deref(), Some("x"));
}
