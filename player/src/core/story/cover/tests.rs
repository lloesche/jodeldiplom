use super::*;

/// Who is on the cover is asked with the song's title and artist, and
/// read: each person in a few words, at most four; none where the answer
/// holds no JSON (said).
#[test]
fn the_cover_s_people_are_asked_and_read() {
    let song = crate::core::story::tests::song();
    let ask = people_ask(&song);
    assert!(ask.starts_with(
        "This is the album cover of \"Harbour Song\" by The Example Band. Only the people"
    ));
    assert!(ask.contains("ethnicity and skin tone") && ask.contains("{\"people\": ["));
    let mut notes = Vec::new();
    let five = r#"{"people": ["a", "b", "", "c", "d", "e"]}"#;
    assert_eq!(people(five, &mut notes), ["a", "b", "c", "d"]);
    assert!(notes.iter().any(|n| n.contains("5 people on the cover")));
    assert!(people("nobody", &mut notes).is_empty());
    assert!(notes.iter().any(|n| n == "who is on the cover is not said"));
}
