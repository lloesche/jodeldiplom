# How the player's controls interact

What each control does to the others, above all to a transition. The
tests named after each rule hold it; a change that breaks a rule fails
them.

A transition goes through these states:

| State | Meaning |
|---|---|
| set up | shown on the Transition tab, not sent |
| armed | taken by the engine, waiting for its window |
| preparing | about 4 s before the window: the next track opens on the player's second head, linked on the desk to the playing one, and decodes ahead |
| mixing | the window is heard |
| settling | the next track plays on alone, its tempo straightening |
| done | |

On the Transition tab, the first three show as `enter sets the cues` / `g arms`
/ `armed`, and the last two as `mixing`.

## Stems

The stems are strips of the desk inside the player's (the Mixer tab); the
stem keys are their mutes.

- **S1.** Stems can be switched at any time, in any state, and never call
  a transition off. They never change when it starts or ends, its window,
  where the next track comes in, its pairing or its tempo. They change
  only which stems are heard, on the desk, in every state: during a
  transition both tracks play on the same strips (each on a head of its
  own), so a stem's strip acts on both.
  - `stems_muted_during_a_transition_are_heard_on_both_tracks` (engine)
  - `stems_switched_while_armed_leave_the_transition_where_it_was` (engine)
  - `stems_switched_at_a_bar_in_the_window_change_there` (engine)
  - `stems_switched_while_settling_go_into_the_next_tracks_fades` (engine)
  - `stem_toggles_never_touch_the_transition` (player)
- **S2.** A stem key's change lands on the first beat of the next bar at
  least 0.1 s ahead, to the frame of the player's output (or at once, per
  the setting, or without bars or a position); pressed again before that
  bar, the change is taken back there. `alt+0` puts every stem's strip
  back as it starts, its mutes on the bar too. Kept stems need no more
  than 0.1 s, during a transition too. Its frame comes from the last two positions
  told (none after a seek, a jump or another track until two more), so it
  is the frame heard there, on the head on air: through a mix the playing
  track's, after the hand-over the next track's.
  - `stems_switch_on_the_next_bar_as_mutes_of_their_strips`
  - `a_first_touch_lands_on_a_bar_its_stems_will_meet`
  - `a_stem_muted_on_its_frame_is_heard_and_unmuted_the_file_is_again`
  - `stems_switch_from_keys_and_buttons_with_a_gpu`
  - `a_stem_key_during_a_mix_lands_on_its_bar_of_the_head_on_air`
  - `in_real_time_a_stem_muted_on_its_bar_and_a_pause_keep_the_mix_in_place` (engine)
- **S3.** Switching stems never moves playback: no jump, no restart, no
  gap. A strip's change is a 20 ms ramp, and the desk crosses between the
  file and the stems over 10 ms (linearly: they are the same music).
  - `a_stem_muted_on_its_frame_is_heard_and_unmuted_the_file_is_again`
  - the mixer's lanes tests (output)
- **S4.** With every stem's strip as it starts the desk plays the file,
  bit for bit; the stems are heard in its place only while one is
  touched, and the file again once none is and the ramps have settled.
  - `a_stem_muted_on_its_frame_is_heard_and_unmuted_the_file_is_again`
  - `main_through_a_lane_input_is_bit_exact_with_stems_made` (engine)
- **S5.** The stems are read from the kept files while a stem's strip is
  touched or the Mixer, Karaoke or Transition tab (or the mode) shows.
  Otherwise none are read. A track got ready plays its kept stems: nothing
  is separated while it plays.
  - `the_stems_are_made_while_touched_or_a_tab_shows_them`
  - `kept_stems_play_without_a_separation` (engine)
- **S6.** A transition with stems touched never jumps: each track's stems
  are on the desk throughout (read along its map as its parts, its file
  their sum), and the next track's move back onto its file after the mix
  is not heard. A stem changed on a bar inside the window changes there;
  a stem soloed is heard alone throughout, the file never silent while it
  stands for the stems.
  - `a_transition_with_a_stem_muted_never_jumps` (engine)
  - `a_transition_with_a_stem_soloed_never_goes_silent` (engine)
  - `a_stem_muted_on_a_bar_in_the_window_goes_off_there` (engine)
  - `the_next_tracks_return_to_its_file_is_not_heard` (engine)
  - `a_part_soloed_keeps_main_while_main_stands_for_the_parts` (output)
- **S7.** After a transition the next track goes back onto its own route,
  and its stems are heard as the strips have them (on the desk, from its
  parts), whatever they were during it: the transition's fades are its
  own automation on the desk, gone at its end.
  - `after_a_transition_the_next_track_plays_its_own_route_again` (engine)
  - `the_next_tracks_return_to_its_file_is_not_heard` (engine)

## Transition keys

- **T0.** `enter` (and a double click) on the Transition tab never moves
  playback: it sets the transition's cue on the track focused, over the
  bars selected, else eight bars from the cursor's bar. The fades show on
  a track once it has a cue; `p` without one only names the preset in the
  header. The window starts at the playing track's cue and the next track
  comes in at its own; it lasts as long as the longer cue (of those
  selected, if either was), counted in the playing track's bars.
  - `g_arms_a_transition_from_the_cue_into_the_cue`
  - `the_cues_decide_the_window_and_an_armed_one_follows_them`
  - `the_transition_cursor_moves_by_bars_and_cues_one`
  - `the_fade_curves_go_to_the_lanes_of_a_transition` (view)
- **T1.** `p`, `m`, `r` and the fades edited (`e`) change a transition
  set up or armed. Armed, it is sent again with the same window and
  entry, and keeps them, also while preparing; a new cue moves it to the
  cue. During the mix they do nothing, and say so.
  - `transition_keys_wait_while_mixing` (player)
  - `a_plan_changed_while_preparing_keeps_its_window`
- **T2.** `g` arms at the two cues, only once both tracks have one and
  the playing track's has not been heard yet, and disarms. `esc` disarms
  (after clearing a selection); with nothing armed it clears the focused
  track's cue. During the mix, `g`, `enter` and `esc` do nothing, and
  say so: a mix under way is never cut off by a transition key.
  - `transition_keys_wait_while_mixing` (player)
  - `calling_off_a_mix_under_way_does_nothing`
- **T3.** Only moving playback calls a transition off: a seek, the next
  or previous track, playing another track, stopping, a new queue, or a
  queue change that takes away its next track. Pausing does not: it
  pauses the playing track, the desk holds the next one with it, and the
  transition goes on after the pause where it was. The next track key
  during the mix cuts into the next track where it is heard: the playing
  track fades out over 30 ms there and the next one plays on alone (it
  never starts over).
  - `a_paused_transition_goes_on_after_the_pause`
  - `a_mix_paused_in_its_window_goes_on_after_the_pause`
  - `next_while_a_transition_mixes_cuts_into_the_next_track_where_it_is`
  - `n_mixes_into_the_next_track_by_the_transition_tabs_preset` (player)
  - the transition and queue tests
- **T4.** Settings other than the stems never call a transition off.
  Armed, the transition takes them when it prepares. During it, they
  apply once it is over (a notice says so).
  - `other_settings_during_a_mix_wait_for_its_end`
- **T5.** Whatever ends a transition (done, called off, the output device
  switched, the engine restarted) leaves the Transition tab with no transition
  armed or mixing. A word from the engine about one that is gone is not
  taken.
  - `g_arms_a_transition_from_the_cue_into_the_cue`
  - `the_transition_cursor_moves_by_bars_and_cues_one`
  - `an_engine_restart_leaves_no_transition_behind` (player)
- **T6.** `esc` never leaves the Transition tab: only `tab`, `shift+tab` and the tab buttons
  do.
  - `the_transition_cursor_moves_by_bars_and_cues_one`
- **T7.** The pointer on the Transition tab: a press on a lane puts the
  cursor on the beat at or before it, and a second press on that beat
  soon after cues its bar as `enter` does (playback stays); a drag selects
  bars, following the pointer anywhere until it is let go of (a tremble
  within the beat pressed selects nothing); the secondary button drags a
  block's view; the wheel zooms the block under the pointer around it.
  Over the whole track a press seeks the playing track (the next one's
  view goes there), the secondary button drags the span shown, the wheel
  scrolls it. A click of the secondary button (let go of within a few
  points of where it was pressed) over the lanes or the whole track
  seeks the playing track to the time pressed, paused or playing (the
  next one's view goes there); dragged further, it only drags the view.
  The `fit lyrics` button is `z`.
  - `a_click_on_a_lane_puts_the_cursor_and_a_double_click_cues_there`
  - `dragging_across_the_lanes_selects_bars`
  - `the_secondary_button_drags_a_transition_view`
  - `a_press_on_the_whole_track_seeks_and_the_wheel_there_scrolls`
  - `a_right_click_on_a_transition_view_seeks_there`
  - `the_wheel_zooms_the_block_under_the_pointer_around_it`
  - `the_fit_lyrics_button_is_z`
  - `z_zooms_the_selected_track_to_fit_its_lyrics`

## Jumps

- **J1.** Bar jumps (`1`–`9` when the bar heard ends, with shift at once) are refused while
  a transition is armed or under way. A jump would move the playing
  track's time, which the window is set in.
  - `bar_jumps_wait_for_no_transition` (player)
- **J2.** A jump never leaves a gap, and lands on its bar, also with stems
  off.
  - the jump tests

- **J3.** The folder's path over the browser's list links each folder
  above the one shown: a click on it shows that folder, the one it was in
  selected.
  - `each_part_of_the_path_names_its_folder` (player)

## Queue

- **Q1.** Removing or moving tracks never interrupts what plays. The one
  playing, removed, gives way to the next. A transition goes on while its
  next track is still the one after the playing one, and is called off
  when it is not. Removing and moving act on the queue only while it
  shows: run from the palette over the browser, they do nothing.
  - the queue tests
  - `a_transition_follows_its_tracks_through_the_queue`
  - `queue_moves_from_the_palette_do_nothing_while_the_browser_shows`
- **Q2.** Saving the session or a queue never changes playback.
- **Q3.** A track in the queue shows a spinner while it is worked on, a
  dot while work for it is still to come, and nothing once all of it is
  in the caches (its analysis and waveforms, its lyrics looked up and
  timed). What is in the cache is handed over at once when it is wanted
  (the Transition tab's lanes, Karaoke's lines), never behind an analysis under
  way.
  - `the_cache_answers_while_an_analysis_is_under_way`
  - `queue_side` (the snapshot)
- **Q4.** A song picked while paused (a double click or `enter` on its
  queue row) plays at once, heard with no more presses, as does the next
  or previous track; only a seek stays paused. The same after a pause in
  Karaoke mode and `esc` (in the mode itself a paused song goes on only at
  Next, after its count-in: K3).
  - `a_song_picked_while_paused_plays`
  - `a_double_click_on_a_queue_row_is_two_clicks_on_it` (the window)
  - `another_track_played_while_paused_plays` (engine)
- **Q5.** A queue row's icons are all lit only when nothing is left to do
  for its track: a step's last icon (the tempo, the lyrics, the
  pictures, a framed landscape: lit only once its scenes are drawn and
  taken apart) lights once that step is done and no worker is at it; the
  story, an open book, lights once its plan is written, and stays lit
  while the story is looked at again for lyrics timed anew. A song no
  source has lyrics for is heard from its voice once a run, however often
  the queue is got ready again, and its lyrics icon lights once it is.
  Under the pointer every icon shows what is known: the key and the tempo
  in a line; the rough outlines of the four stems, a row each (vocals,
  drums, bass, other; `…` while they are read, made once and kept in the
  song's folder); what is known of the song's lyrics: where they came
  from, how their words were timed, how well they fit the song (and the
  warning, for lyrics machine learning heard); the story's scenes in its
  plan's words; its pictures small (read once, sent to the GPU once).
  - `a_queue_rows_icons_are_all_lit_only_when_nothing_is_left_for_it`
  - `the_queue_lyrics_icon_says_what_is_known_of_them`
  - `the_queue_lyrics_icon_shows_the_lyrics_on_hover`
  - `every_queue_icon_shows_what_is_known`
  - `every_queue_icon_shows_its_tip_on_hover`
  - `outlines_are_made_once_and_read_back`
  - `the_queue_is_got_ready_ahead_and_its_icons_light_up_in_turn`
  - `a_track_with_no_lyrics_found_is_heard_once_a_run`

## Preparation

What the queue shows of a song being got ready is only what its work
really found, as its workers tell it: never a progress they did not tell.

- **P1.** Each step's results are kept for the song as they are told (the
  key once the file is decoded, the stems as each chunk is separated and
  once they all are, the beat once decided, the words looked up, heard,
  timed, the story planned and written, each of its pictures begun and
  each scene drawn, its scenes taken apart, each camera model's 3D of
  them scene by scene, its 3D's limits measured; a story planned again starts
  afresh, its words, scenes and count from before gone), for the last six
  songs worked on, and only for work done now: a song whose results were
  all in the caches has none. Telling them costs no work of its own: what
  the workers have is sent as it is (a scene as a small square of it).
  Where a story stands (at work, to come, not made now and why, made, or
  none) is one fact the core works out (`prep::StoryStand`), in one set
  of words for every screen; to come, it says the scenes drawn so far
  ("4 of 23 scenes drawn, waiting its turn"), or, every scene drawn, that
  their depth and 3D are left ("15 scenes drawn; their depth and 3D wait
  their turn"), or, taken apart (its pictures told), that its 3D is left
  ("15 scenes drawn; their 3D waits its turn"). Its 3D is part of the
  story: it is made only once every camera model's Gaussians and their
  limits are.
  - `a_story_is_done_only_once_its_3d_is`
  - `partial_results_fill_the_songs_preparation_and_its_view`
  - `a_story_planned_again_starts_afresh`,
    `a_story_s_stand_says_itself_once` (`core::prep`)
- **P2.** A queue row being got ready says the step under way (the key
  listened for, the song taken apart, the beat found, the words looked
  up, heard or timed, "planning the story…", the model "thinking…"
  before each answer of the plan, "drawing scene 4 of 23…",
  the scenes given depth, "InfiniSplat's 3D, scene 2 of 7…", "measuring
  its 3D's limits…"; of the work started last), and each result
  found instead for 2.5 s, with a tick ("scene 4 of 23 ✓"); nothing once
  no work is on it. The step a job is at is one source for every screen
  that says a song is being prepared: the queue's caption, the
  preparation view, the Karaoke tab's why and the mode's line under the
  title ("its story: drawing scene 4 of 23…", K1b).
  - `a_rows_caption_follows_the_step_running`
  - `the_game_waits_for_the_story_and_says_where_it_is`
- **P3.** The right column follows the queue's selected song. While it is
  being got ready, the right column shows its preparation in place of the
  cover and the track's text: its steps, each
  what it does or found (a song analysed before its tempo and key too,
  from the caches), and in the cover's place the latest result big
  (held 3 s, then the stems as they are separated): the beat's stretch of
  waveform with its ticks coming in and a pulse on each beat the play
  head passes, the key's chord on a keyboard, the stems' lanes filling,
  the words lit in time. While its story is made (K29), the story is built
  on the song's cover: its words typed out over the cover darkened as the
  plan tells them (how each try ended, then the scenes' prompts; on a
  shade, so they read on any cover), then its scenes taking the cover's
  place tile by tile as they are drawn, fading in, "Scene N of M drawn" its
  headline as each lands. Otherwise (its story made, none for good, or
  not made now), the card is the song's own cover. Once nothing is left
  to do for it (at once, also for a song ready from the caches), or while
  it waits with nothing of its work done yet, the column is its cover
  alone, at the cover's place and size, with no steps, headline or text
  (a placeholder where the file has no cover; never another song's);
  the song playing selected, ready, shows the track playing's cover and
  text as off the queue.
  - `partial_results_fill_the_songs_preparation_and_its_view`
  - `an_idle_preparation_view_rests`
  - `a_ready_song_selected_shows_its_cover_alone`
  - `the_story_is_built_on_the_cover_and_the_cover_comes_back`
  - `the_cover_s_tiles_are_the_scenes`
  - `a_song_analysed_before_says_its_tempo_and_key`
- **P4.** The preparation view moves only while it shows and something
  changes: a worker at its song, a result coming in or held. Waiting for
  the rest of its work with nothing new, it rests (the window draws
  nothing for it), as it does once it goes; each change that comes by
  itself (a reveal or a hold over) is due once, so it is drawn.
  - `an_idle_preparation_view_rests`
  - `an_idle_preparation_view_asks_the_app_for_no_frames`
- **P5.** A result found sounds a soft pluck from the game's synth (a glint
  over it, higher for each later step), at once on the desk, only while no
  music plays: with a track playing or a preview on, no sound at all. One a
  frame at most, and only for a result found within a second (a window
  not drawn for a while plays none of what it missed); the Effects strip
  down, none.
  - `a_found_result_sounds_only_with_no_music`
  - `every_sound_plays_and_is_named_apart` (`sfx::bench`)
- **P6.** A song's work on the GPU goes by model (`work::stages`): each
  model's jobs wait in a queue of their own, first in first out (the song
  playing next goes before no other), one at a time, each on its worker's
  thread; a job needing two models (an analysis's stems and beat network)
  runs once it is its turn in both. Jobs start in the order they were
  queued: once one waits for room on the card, none queued after it starts
  before it. The models stay on the card while what is loaded, by their
  footprints (worked out from their shapes before loading), fits its
  budget less a margin; where the next would not fit, those not in use
  make room (the one used longest ago first), never one at work or with a
  job queued before: a model drains what was queued for it before another
  takes its room, and a job queued meanwhile waits until then. One thread
  plans, and lets models go with no lock held, before the jobs it starts.
  A model whose footprint is not known yet (its files not there yet) runs
  alone, as does one whose footprint panics; one whose release panics is
  taken as let go: neither stops any work. A
  minute with nothing to do lets every model go, on any card. Karaoke
  mode takes the card (but while a song held for Next waits for its
  preparation): no job starts, not even for the song sung (nothing runs
  on the GPU as a song is sung: what it needs, its singer's phrases too,
  is prepared before), a job running stops at its next background
  submission (refused, on the job's own threads too; no model set up for
  it) and is queued again in its old place, and every model not at work
  is let go. An analysis
  stopped so keeps no stems file and tells no stems. Leaving the mode, a
  job asked to stop and not stopped yet goes on, the jobs stopped run
  again in their order, what they kept (a story's pictures) not done
  twice. A job that queues another inside its turn panics.
  - `a_stage_runs_its_jobs_first_in_first_out_one_at_a_time`
  - `a_job_needing_two_models_runs_once_both_are_its_turn`
  - `on_a_small_card_a_model_drains_its_queue_before_the_next_takes_its_room`
  - `a_song_queued_meanwhile_waits_until_the_models_queue_is_empty`
  - `a_stage_asked_again_and_again_holds_no_other_off`
  - `models_that_fit_stay_loaded_together`
  - `the_models_not_in_use_make_room_the_oldest_first`
  - `every_model_goes_after_a_minute_with_nothing_to_do`
  - `karaoke_mode_takes_the_card`
  - `a_job_granted_as_the_mode_comes_is_cut`
  - `a_job_stopped_for_the_mode_waits_again_in_its_old_place`
  - `a_model_whose_footprint_is_not_known_runs_alone`
  - `a_model_that_panics_stops_no_work`
  - `entering_the_mode_stops_a_running_job_and_lets_its_model_go`
  - `a_drawing_stopped_for_the_song_sung_keeps_its_pictures` (`work::story`)
  - `a_cut_analysis_keeps_no_stems_and_tells_none` (`work::rhythm`)
  - `a_cut_job_has_its_next_submission_refused`,
    `a_job_cut_sets_nothing_up_and_nothing_stands`,
    `a_submission_dropped_is_on_the_gpu_no_more` (jodel-gpu)
  - `the_planner_lets_models_go_and_then_starts_the_jobs`
  - `a_turn_inside_a_turn_panics`
  - `the_models_register_themselves_where_they_are_made`
  - `each_network_takes_about_what_its_shapes_say` (jodel-gpu)

- **P7.** The window draws what moves smoothly by itself at the cap of
  what shows, one table (`gui::paint::cap`): the game (Karaoke mode, the
  Transition tab while music plays, its slide too, a lane following the
  playhead) at the display's refresh always; with no background GPU work
  running, the Shader tab at 60 a second and anything else at the
  refresh; with it running, everything but the game at 30. Input and a
  press holding the pointer are drawn at the refresh always; what moves
  calmly (the spectrum, the clock) at 30 everywhere. Background GPU work
  keeps one piece's worth on the GPU at most while something moves and
  gives way more only while refreshes are
  missed with it on the GPU: its pieces shrink first, then it rests, never
  under half the time but in the game.
  - `the_frame_rate_is_capped_by_what_shows`,
    `a_tick_that_missed_a_refresh_is_told` (`gui::paint`)
  - `moving_alone_keeps_a_piece_on_the_gpu_and_rests_none`,
    `only_refreshes_missed_while_background_work_was_on_the_gpu_starve`,
    `a_starved_window_shrinks_the_pieces_before_any_rest`,
    `only_where_a_dropped_frame_hurts_does_the_share_go_under_half`
    (jodel-gpu)
- **P8.** A queued song starts playing only once every active preparation
  job in `State::preparing` is done for it (stems and analysis, lyrics and
  timing, and its story while Story Mode is on). Trying to play, skip to,
  advance into, or transition into an unprepared track holds it, moves it
  to the front of preparation priority, and shows one status line saying
  what preparation is left; as soon as its last job finishes it starts
  automatically. Its lyrics waiting to be timed go right after the step
  under way, whenever they were found (to be heard, where none were found,
  after the timings waiting); once they are
  settled its story is asked for first as the song held, and a story
  round under way that did not begin with it gives way to it (K29).
  Stopping, picking another prepared track, or removing it cancels the
  wait. Browser preview is never gated.
  - `unprepared_track_is_held_prioritized_and_auto_starts_when_ready`
  - `the_songs_waiting_ahead_follow_the_order_got_ready`
    (`work::lyrics::worker`)
  - `story_mode_off_does_not_wait_for_story`
  - `stop_picking_another_prepared_track_or_removing_cancels_pending_wait`
  - `browser_preview_plays_immediately_for_unprepared_track`
  - `transitions_do_not_arm_or_skip_mix_into_unprepared_next_track`
  - `queue_advance_holds_at_end_for_unprepared_next_track_and_releases_when_ready`
  - `next_previous_gate_unprepared_tracks_and_empty_preparing_starts_immediately`
## Karaoke

- **K1.** Karaoke mode exists only fullscreen. On the Karaoke tab, as in
  the mode, the voice plays at its slider's level (the vocals' lane on the
  desk, over the VOCALS strip, which stays as set), moved at once, so what is heard, metered and
  recorded there is what the mode plays; leaving the tab, by any way, puts
  the lane back at full, and coming back plays the voice at its level
  again. `esc` on the tab does nothing.
  - `the_tab_plays_the_voice_at_its_level_and_esc_does_nothing_there`
- **K1b.** The player requires a GPU of at least 8 GB at startup; while
  the GPU is still looked for at the start, no song is sung by any way in
  (the tab's button and its keys, the palette, Next), and the tab says
  that. Once found, a song is sung only
  once it is fully prepared: every job the queue's icons show for it done
  (Q5: its analysis and waveforms, and its stems where they are separated;
  its lyrics, found or heard from the voice, and timed, or found where
  they cannot be timed: no speech model, or the timing failed; with the
  game and Story Mode on, its story made where stories are available),
  and it has lyrics to sing
  (not none found, an instrumental, or the look-up failed); with the game
  and Story Mode on, a song left with no story for good (no timed sung lines, or a plan
  whose tries all failed) is refused, the why saying it can be sung with the
  game off. What cannot be done on the machine counts as done, as for the
  icons, so no song waits for it for ever. Until then the tab's button is
  disabled, with why beside it as its hint (what is still being done for
  the song, job by job in the icons' words), entering the mode by any way
  is refused with the same on the status line, and in the mode Next is
  greyed out. A prepared
  song whose lyrics nothing reads in (further down the queue than the tab
  reads, or no karaoke showing) is as its lyrics were settled, never
  still being prepared.
  - `no_karaoke_while_looking_for_a_gpu`
  - `no_karaoke_for_a_song_until_it_is_fully_prepared`
  - `no_karaoke_for_a_song_until_its_lyrics_are_ready`
  - `what_cannot_be_done_here_holds_no_song_up`
  - `a_prepared_song_whose_lyrics_are_not_read_in_is_as_they_were_settled`
  - `the_game_waits_for_the_story_and_says_where_it_is`
- **K1c.** In the mode, a song held for Next while it is still being
  prepared (a song's end held it, or `N`) is not started: the stage says
  what is still to come for it, and Next (`enter`, `space`, its button)
  plays nothing then but waits for it: the song starts, with its
  count-in, as soon as its last job is done. `N`, `P` or `esc` call the
  wait off; a song that turns out to have nothing to sing is refused, as
  at Next.
  - `in_the_mode_the_next_song_waits_until_it_is_prepared`
- **K2.** `esc` is the only way out of the mode (`tab`, the screens and the
  palette's tabs are not reached from it). Going in stops the song playing
  (or paused) and holds it at its start, Next showing at once; going out
  never moves playback and comes back to the tab, the voice still at its
  level. Going in with shift (`shift+enter`, shift+click on the button)
  leaves the song where it is: nothing stops or rewinds, no count-in (for
  trying things out). The song the tab and the mode are about is one: the
  one held for Next, else the one heard, else the queue's current one,
  else the one selected in the queue. Going back in after a song's end
  held the next one holds that one (the one the tab shows, its lyrics the
  ones checked), until another song plays.
  - `the_mode_plays_the_voice_at_its_level_and_esc_keeps_it_on_the_tab`
  - `shift_enter_goes_into_the_mode_where_the_song_is`
  - `held_then_esc_then_enter_keeps_the_song_held`
  - `a_song_played_after_the_mode_is_the_one_held_next`
- **K3.** In the mode, a song's end holds the next song at its start: only
  Next (`enter`, `space`, a click on Next's button) plays it, after its
  count-in. `N` skips to the song after, held for Next. The mode arms no
  transitions (one armed is called off going in), and `g`, bar jumps and
  the seek keys do nothing there; the controls' seek bar seeks, except
  while a song is held for Next or counting in. Nothing plays in the mode
  without a count-in: `space` pauses a song playing and is Next
  otherwise, and a song the game paused goes on at Next only after the
  same count-in (one paused in Edit Mode or before Edit Mode came on, or
  sought since, goes on at once: K5c), whatever its preparation does then (its analysis
  or story made again is for its next time). Next's button says what it does:
  "Start" on entering the mode, "Resume" for a song paused, "Next" after a
  song. A song played to its end (the game on; sought on or not, the
  last of the queue too, nothing scored too) shows its result while the
  next waits, a diploma headed "Jodeldiplom" filled in beat by beat (a
  sheet of cream felt, stitched, its stickers clay buttons sewn on, its
  medal clay on felt ribbons, its big words plain bold clay-coloured
  letters), each moment with its sound (heard after the song, on the device that stays
  open): the first Next during its reveal completes it at once
  (nothing played or sounded again), the next plays the song.
  - `holding_stops_after_a_track_and_names_the_next` (engine)
  - `the_result_is_heard_after_the_song`
  - `sounds_after_the_song_play_on_the_device_kept_open` (output)
  - `a_skip_plays_nothing_again` (sounds)
  - `the_mode_arms_no_transitions_and_makes_no_jumps`
  - `next_in_the_mode_holds_the_next_song_for_start`
  - `next_twice_goes_on_from_the_song_held`
  - `start_during_the_reveal_completes_it_and_the_next_starts_the_song`
  - `a_song_sought_on_and_played_out_shows_its_result`
  - `a_song_played_out_with_nothing_scored_shows_its_result`
  - `a_paused_song_goes_on_while_it_is_prepared_again`
  - `space_never_plays_a_song_without_its_count_in`
  - `a_pause_in_the_intro_during_the_count_in_shows_resume`
- **K3b.** The mode's lines never move for its controls: those come up
  over the picture's bottom (a translucent bar: previous, pause, next, the
  time heard, the seek bar and the length, the voice slider, the way out,
  and the keys under them) only while the pointer is near the bottom (the bottom 15 % of the
  window's height, never less than the bar and two lines) and while a
  slider or the seek bar is held; no key brings them up. They fade in and
  out over 0.2 s, and out 1.5 s after the pointer leaves the bottom (or
  the window); they take clicks exactly while they show at all. The
  stage's progress (its felt ribbon, its phrases' clay and the time left's patch and LEDs) and the bar never show at
  once: the progress sinks and fades in the fade's first half, the bar
  comes in its second (and the other way round as they go). The pointer
  has its own rule, as in a video player: while the mode shows it hides
  over the window once it has
  been still for 2.5 s (since its last move, or since the mode came),
  whether the controls show or not; any move anywhere on the screen shows
  it at once (a button held too, however small the move), and leaving the mode
  shows it, whenever. Keys and clicks do what they did, the pointer hidden
  or not, and leave it as it is.
  - `the_controls_come_up_near_the_bottom_over_the_lines_with_a_seek_bar`
  - `the_controls_fade_in_stay_linger_and_fade_out` (unit)
  - `the_pointer_hides_after_it_was_still_in_the_mode_only` (unit)
  - `the_pointer_hides_when_still_and_shows_when_moved_or_out` (unit)
  - `the_progress_goes_before_the_bar_comes` (unit)
  - `the_progress_gives_way_to_the_controls_bar` (unit)
  - `space_never_plays_a_song_without_its_count_in`
- **K3c.** Next has one place to click: the stage's gold button ("Next"
  and an arrow pointing right, as wide as they are), at the right edge a
  little above the middle, its bottom always above where the pointer
  brings the controls up (in a window too short for both, raised to stay
  so: going to it never brings them up), whenever the
  mode waits for Next: entering the mode, a song held, beside a song's
  result (never on the diploma; the song it plays named under it). A
  press on it is Next, as `enter` is (during a result's reveal it
  completes it, the next starts the song); greyed while that song cannot
  be sung yet. The pointer shows a hand over it. The controls have no
  Next (their play button is greyed while nothing plays; while a song
  plays it pauses it, as `space` does).
  - `next_is_next_by_click_during_and_after_the_reveal`
  - `next_shows_alone_at_the_right_out_of_the_controls_reach` (unit)
  - `next_stands_beside_the_diploma` (unit)
- **K3d.** "When starting the next song always should reset, in terms of
  game state." However a song comes to be sung from its start (entering
  the mode, Next or Start, Next after a result, a song's end holding the
  next, previous or next in the mode mid-song), it starts a new run, the
  one place one starts: nothing of the run before is left. In the core:
  the score, the streak and its rung (the multiplier), the phrases' tiers,
  the happenings (the bubbles burst, the words rescued), the frames heard,
  the demo (no AUTO). On the stage: the glow and the rung, the tiers' and
  rungs' effects held and playing out (the marquee's bulbs, the edges on
  fire, the rainbow, the lane's glow and flames), the bursts and sparks,
  the meter, the badge, the score's counter. Until the new song scores a
  phrase of its own its stage is bare, its score 0; the result of the song
  before stays until Next. The stage follows the scoring, so whatever else
  starts it over mid-song (a seek back of more than a second, the song's
  notes made anew) leaves it as bare. The song held is shown as it is
  (another song's score never shows over it), and Start plays it; previous
  holds the song just before ready to play at once (K7), a song further
  back starts once it is prepared again (K1c). Next and previous in the
  controls go on from the song held.
  - `a_song_changed_mid_run_leaves_nothing_of_the_run`
  - `after_the_result_the_next_song_starts_with_a_bare_stage`
  - `entering_the_mode_and_a_song_held_start_a_new_run`
  - `the_scoring_started_over_mid_song_leaves_a_bare_stage`
- **K3e.** A key pressed with the logo key held (Cmd on a Mac, the Windows
  key) is the system's, never the player's: the Mac's screenshots
  (Cmd+Shift+3 or 4, with Control for the clipboard) and Windows' (Win+Shift+S)
  do nothing in the player, whatever the layout makes of the digit. Cmd+V
  on a Mac pastes, as ctrl+v does elsewhere; no other key binds the logo
  key (Cmd+C is the system's copy, never ctrl+c's quit).
  - `keys_with_the_logo_key_held_are_the_system_s` (unit)
- **K4.** A change of the voice's level never moves playback and never
  touches a transition (as S1). In the mode it is heard at once. The
  Voice slider is a position along its travel (`karaoke_voice`, 0 to
  100 %) read on the fader's taper (M4) from −∞ up to its 0 dB, the voice
  at its own level, and shown in dB; on the tab `←` `→`, in the mode
  `↑` `↓`, and the wheel move it 1 dB (from −∞ up to −45 dB, and at
  −45 dB or below down to −∞), with shift 1 % of its travel; a click or
  drag lands on a whole percent.
  - `the_mode_plays_the_voice_at_its_level_and_esc_keeps_it_on_the_tab`
  - `the_voice_slider_is_the_taper_up_to_0_db_and_steps_a_db` (unit)
  - `a_slider_under_the_pointer_lands_on_whole_percents`
  - `a_stem_level_on_the_desk_is_heard_at_once_and_untouched_is_the_file_again` (engine)
- **K4b.** In the mode `←` or `→` held (with shift too) scrubs the song, as a DJ spins a
  record: backwards or forward at twice the speed (`SCRUB_SPEED`), every
  stem heard as it plays (the voice at its level), the speed eased over
  `SCRUB_RAMP` (0.3 s, in and out) from the one heard (1 playing, 0
  paused) through zero to there, and as eased back when let go (to 1, or
  to a stand when paused); the sound fades out near a stand, so a grab, a
  turn and a let-go never click, and the position never jumps. Both keys
  held, the one pressed last has it; one let go of, the other takes over.
  Let go, the song plays on from where the scrub got to, or stays paused
  there; the lyrics, the bubbles and the playhead follow what is heard all
  along, backwards too. A scrub is refused exactly when a seek is (a song
  held for Next, a count-in) and for a song whose stems are not kept (the
  engine says why), and the singing is scored as across a seek
  from where it started to where it ended: nothing the microphone hears
  meanwhile is placed in the song. The engine ends a scrub at once when
  playback is moved elsewhere (play, seek, next, stop), refuses one while
  a transition is set up, and while one is under way refuses jumps, key
  changes and transitions (each says why). Grabbed again before it handed
  back, it turns on as one scrub. In Edit Mode the same keys scrub, and
  Edit Mode stays on.
  - `the_mode_s_arrows_scrub_and_move_the_voice`
  - `edit_mode_scrubs_and_moves_the_voice_as_the_mode_does`
  - `a_scrub_key_held_scrubs_and_let_go_hands_back`
  - `no_scrub_where_no_seek_is`
  - `held_back_it_plays_backwards_then_on_from_there` (engine)
  - `paused_it_stays_paused_where_the_scrub_left_it` (engine)
  - `on_lanes_the_parts_are_scrubbed_and_end_before_the_hand_back` (engine)
  - `grabbed_again_while_let_go_it_turns_without_a_hand_back` (engine)
  - `a_tap_shorter_than_its_start_does_nothing` (engine)
  - `no_scrub_without_the_stems_kept` (engine)
  - `short_of_tape_it_eases_to_a_stand_and_goes_on_when_there_is_more` (unit)
  - `the_drawn_clock_goes_the_way_the_track_does` (unit)
  - `a_pause_standing_within_a_frame_behind_the_drawn_time_keeps_it`,
    `a_pause_standing_behind_the_drawn_time_takes_it_back_before_the_resume`,
    `a_pause_and_a_resume_move_the_drawn_time_by_nothing`,
    `the_drawn_clock_goes_on_to_a_stand_and_stays` (unit),
    `a_pause_tells_where_the_track_goes_on_and_a_resume_when_it_does`
    (engine) (paused, the playhead goes on with what the device still
    plays up to where the song goes on from, as the engine tells it, and
    stands there, never back by a frame or less; resumed, it stands until
    the engine tells the first frame heard past there, then runs on with
    the song at once)
  - `the_rules_between_moves` (unit)
  - `a_grab_and_a_let_go_move_on_smoothly` (unit)
  - `a_long_hold_backwards_reads_the_stems_backwards` (unit)
- **K5.** The count-in is "3", "2", "1", a second each, and "1" ends as the
  song's first word is sung (its words timed; else at its start). Before
  it, from Next, the song's title and artist show alone for 2 s and fade
  out over 1 s; then the first line alone until it is sung. A song sung
  from 6 s in or later plays at once (title and count over its intro);
  one sung sooner starts that much later, after silence.
  It follows the audio clock, drawn from the positions heard. The lines
  stay readable under the numbers. `esc` in the silence before the song
  calls the start off, and the song is held at its start again; in its
  intro the song plays on, and `space` pauses it there. A pause or a stop
  of the song heard before its first word (`space` or the stage's pause in
  the intro or during its "3", "2", "1", a playback failure) gives the
  song's count-in up: no number stays on the screen, and the stage shows
  "Resume" (after a failure "Next", the song held at its start). Resume
  brings a count-in of its own; the song's count comes again before its
  first word only where it fits whole after where it went on (K5b). Only
  the engine's word that it paused or stopped counts, and only once it
  has started Next's track: a pause told late, for what played before
  Next, leaves Next's count-in as it is. Another track started meanwhile
  (a file that failed went on to the next, a mix ran on) ends it.
  - `start_counts_in_three_seconds_whatever_the_song`
  - `a_pause_in_the_intro_during_the_count_in_shows_resume`
  - `an_engine_pause_in_the_intro_shows_resume`
  - `next_while_still_seen_paused_keeps_its_count_in`
  - `a_late_pause_keeps_the_count_in_next_gave`
  - `a_failure_during_the_count_in_leaves_next_on_the_stage`
  - `another_track_started_ends_the_count_in`
  - `the_count_in_ends_as_the_first_word_is_sung`
  - `the_title_fades_before_the_count_and_the_music_waits_for_it`
  - `lyrics_are_asked_for_on_the_tab_and_follow_the_song`
  - `a_count_in_is_silence_then_the_track_heard_from_its_end` (engine)
  - `esc_during_a_count_in_calls_the_start_off`
- **K5b.** The count-in comes again, whatever started the song (the mode
  entered with shift, `N`, a seek): before its first sung line, at its
  full size, and before the singing comes back after a break of 8 s or more,
  half as large in the same place at the top: apart from the lines, never
  moving with them. Whole or not at all: where
  the song has been heard from without a jump (the mode entered there, a
  seek, another song, a pause ended) less than three seconds before the
  words, there is none. Never two counts at once.
  - `a_long_break_counts_in_again_whole_or_not_at_all`
- **K5c.** Resume counts in only after a pause in the game. A song playing
  that pauses outside Edit Mode (`space`, the controls' pause, a pause
  during a scrub; a pause outside the mode, on a tab, too) is marked to
  count in when it goes on; nothing else marks it, and a change of the
  output device under a paused song (played, sought and paused again)
  leaves the mark as it was. Resume (`space`, `enter`, the button) then
  brings its "3", "2", "1" (`space` during it keeps the song paused, the
  mark kept); without the mark it goes on at once. The song playing again
  or stopping clears the mark, and so do Edit Mode coming on (`E` neither
  pauses nor plays the song: it plays on or stays paused as it was) and
  any seek or scrub (the seek bar, a scrub's hand-back): a pause in
  Edit Mode goes on at once, in it and after it is left, and a pause in
  the game, then a seek or a scrub, goes on at once from there. The
  scoring is as for any pause (nothing is heard meanwhile; a seek or a
  scrub as K4b), and a run Edit Mode was on in is not sung whole anyway.
  Edit Mode never counts in: no count before the first line and no cue
  before the singing comes back after a break while it is on.
  - `a_game_pause_counts_in_on_resume`
  - `a_seek_or_scrub_after_a_game_pause_resumes_at_once`
  - `edit_mode_keeps_the_song_playing_and_resumes_without_a_count_in`
  - `edit_mode_after_a_game_pause_drops_its_count_in`
  - `a_game_pause_still_counts_in_after_leaving_the_mode_and_coming_back`
  - `edit_mode_leaves_no_count_in_on_resume` (unit)
  - `edit_mode_shows_no_cue_before_a_break_ends`
  - `a_count_in_on_resume_comes_from_a_pause_of_a_song_playing_only` (unit)
  - `a_device_change_keeps_the_count_in_on_resume_as_it_was` (unit)
- **K6.** The microphone is open while the Karaoke tab or the mode shows,
  or the Mixer tab with its MIC strip selected, and closed elsewhere (the
  Mixer tab alone does not open it). It is listened to, to hear the singer, and never
  played: it has no level, and nothing of it reaches the speakers. To take
  the music's echo out of it, it sees what the device plays, buffer by
  buffer (a tap at the output's last step, set for every song's output,
  at the device's one rate: what the echo canceller has learnt of the
  room is kept from song to song; another device or rate, or an engine
  restarted, starts it again). `i` takes the next input, kept in the
  settings.
  - `the_microphone_hears_song_after_song_on_one_opening` (output)
  - `what_the_echo_canceller_learnt_carries_over_to_the_next_output` (output)
  - `the_microphone_is_open_while_karaoke_shows`
  - `the_faders_are_set_on_the_mixer_and_again_on_a_new_one`
- **K6b.** The microphone's row is the first on the Karaoke tab's card of
  what it knows (no rows for the songs' lyrics there, no key hint under it,
  no line of keys at the tab's foot: the help lists them). Its name (`another` where it is silent or did not
  open) opens the microphones' list: under it on the Karaoke tab, over
  the desk under the MIC strip's name while that strip listens, in the
  settings' device list's look. It is listed afresh in the background each
  time it opens (never while it is shut, nor when one is chosen), the one the settings name (else
  the one open) marked and selected. A microphone chosen there is taken
  as `i` takes one, on the same way: kept in the settings and saved,
  opened at once, said; one that does not open says why as one `i` takes
  does, and the list still opens to choose another; one gone since the
  list was listed is not listed again, but fails to open and says why. A
  second press on the name closes the list; leaving the tab (or the
  strip), or the microphone opening again, closes it too. It opens only
  while the microphone is open or did not open (not while it opens); a
  listing that comes after it closed, or a choice of an entry not there,
  changes nothing.
  - `the_karaoke_panel_starts_with_the_mic_and_lists_no_next_songs`
  - `the_karaoke_card_starts_with_the_mic`
  - `a_microphone_chosen_from_the_list_is_kept_as_i_keeps_one`
  - `a_microphone_chosen_from_the_list_that_does_not_open_says_why`
  - `a_microphone_gone_since_it_was_listed_says_why_when_chosen`
  - `the_microphones_list_takes_only_what_belongs_to_it`
  - `the_microphones_name_opens_its_list_and_a_click_there_chooses_one`
- **K16.** The microphone never changes what plays: with it open, tapped,
  singing, its echo canceller on or off, the device gets exactly the bytes
  the engine wrote, in every format.
  - `a_tap_never_changes_what_plays` (output)
  - `the_cleaner_takes_the_echo_of_what_plays_out_of_the_voice` (output)
- **K11.** The words light up `karaoke_lead` (200 ms by default) before
  the voice sings them, so they can be read first: the lines, their fill
  and their scrolling all run that much ahead of what is heard.
  - `lyrics_are_asked_for_on_the_tab_and_follow_the_song`
- **K7.** Lyrics are looked up while Karaoke shows: the song and the next
  two; in the mode, the song just before too (only that one), so previous
  holds a song Start plays at once, while one further back has its lyrics
  read in again first. Only their words are taken; any times they come with are dropped
  (never shown, never kept, never an anchor). Once our word timing has
  them, a line comes up two seconds before its first word, is sung from
  its first word to its last (filling word by word), and a pause of more
  than four seconds shows `♪`; two seconds before the pause ends the next
  line moves up into its place. Lines only ever move up.
  - `after_a_pause_the_lines_go_on_up`
  - `lyrics_are_asked_for_on_the_tab_and_follow_the_song`
- **K8.** The speech model and the speech recogniser are got before the
  player starts, by its setup screen (`crate::setup`), into `models` in the
  data folder, each checked against the length and SHA-256 built in (the
  recogniser's checkpoint downloaded and checked, packed at 4 bits, the
  packed file checked, the checkpoint removed); with both there and
  checked, the player starts at once and never goes online for them. With
  a usable GPU, karaoke story mode's models (and its scenes' depth) are
  got the same way; a model kept as a folder (the story's
  image model, its
  decoder, its text encoder) is got in one step, each file at its path in
  the folder and checked, a file left whole by a run that stopped kept.
  The screen cannot be skipped: a failure offers only Try again and Quit, each a
  button and a key (Enter or r, q or Esc); while setup goes on, Quit.
  The window comes up at once, on this screen, at every start: the
  graphics card chosen and the files looked for, then the player's own
  start (the session read, the sound device opened) are its steps, done
  in the background, and the player shows once it has started.
  - `everything_is_got_checked_and_stamped_then_nothing_more`
  - `a_models_folder_is_got_in_one_step_and_then_taken_as_it_is`
  - `a_folder_with_one_wrong_file_gets_only_that_one_again`
  - `offline_it_waits_for_try_again_and_goes_on_from_there`
  - `the_setup_screen_offers_try_again_and_quit_by_click_and_key`
  - `the_first_view_comes_before_the_slow_start`
  A move of the data folder carries the models' stamps over with them,
  as part of the move: each moved model is checked where it went without
  being hashed, a stamp kept only for a file there whole (never for a copy
  cut short), and a move stopped mid-way and gone on with loses none and
  stamps nothing before its file is there.
  - `the_models_moved_with_the_data_folder_stay_checked_without_hashing`
  - `a_move_stopped_mid_way_stamps_each_model_once_it_is_where_it_went`
  - `a_model_copied_short_is_not_stamped_where_it_goes`
  A text from LRCLIB that does not fit what
  the recogniser hears is swapped for one of LRCLIB's others that does
  (`a_fetched_text_that_does_not_fit_is_swapped_for_one_that_does`). The words of lyrics
  found are timed in the background (the voice separated on the GPU, the
  model on the GPU or half the processor's threads, the whole text aligned
  at once) and kept in the cache; the lines show as soon as the text is
  found and fill word by word once timed. A song no longer wanted is not
  delivered. A player built without it shows the words untimed and says
  so on the tab. Lyrics kept by an older player (with times that came with
  them) are not read, left as they are until looked up again; nothing is
  deleted when read. A timing made by an older aligner stays where it is,
  and the story waits on it (nothing planned or drawn again) until the
  words are timed again; then only the scenes' spans follow.
  - `aligner_bump_end_to_end`
  - `a_line_lasts_until_its_words_are_sung`
  - `the_speech_model_is_found_where_the_build_put_it`
- **K9.** In the mode, lines that change move: for 0.3 s each goes from
  where it was to where it goes (its size and colour too), a new one rises
  in fading in, one that leaves rises away fading out.
  - `the_lines_scroll_from_where_they_were`
- **K12.** The music's echo is taken out of what the microphone hears
  (`karaoke_echo`, on by default), and the singer never is: the voice it
  gives is the microphone less the echo the music predicts, nothing more.
  The meter shows the singer isolated from that voice (`jodel_output::isolate`:
  what the canceller leaves of the band and the room's own sounds, a fire, a
  fan, taken out by a small network trained on singing, 11 to 21 ms late;
  the voice kept stays the canceller's); the tab says how much echo goes and how late
  it comes once learnt (within a second or so of music, however loud).
  With the music alone the meter stays down by more than 20 dB through a
  laptop's speakers; every syllable of a voice sung over it, from twice as
  loud as the echo to 24 dB under it, comes through whole. A held note
  teaches the canceller nothing; the volume turned up is learnt again
  within seconds. `r` records 30 s of what the canceller works with, for
  tuning it. The voice is kept block by block with where in the song it
  was sung, for scoring the singing.
  - `the_cleaner_takes_the_echo_of_what_plays_out_of_the_voice` (output)
  - `the_echo_goes_and_a_voice_over_it_stays` (output, `aec`)
  - `a_laptop_in_a_living_room`, `a_wireless_speaker` (output, `aec`)
  - `a_singer_through_a_laptop`, `a_held_note_never_spoils_the_filter`,
    `the_volume_turned_up_is_learnt_again` (output, `aec`)
  - `r_records_the_echo_canceller`
- **K13.** The Transition tab asks for its tracks' lyrics; once timed,
  their words go across the middle of the `vocals` lane, each where it
  is sung, each letter where the aligner heard it (else spread over the
  syllables), a line where a sound is held, the one heard in the accent
  colour. Where a word stands never depends on which others are in view,
  so scrolling never moves them. `L` turns them off (no lyrics asked
  for) and on, kept in the settings.
  - `the_words_go_on_the_voice_lane_where_they_are_sung`
  - `crowded_words_keep_their_places_as_the_view_scrolls` (`view::lanes`)
  - `the_lane_labels_stand_where_their_words_are_sung` (`view::lanes`)
  - `heard_letters_stand_where_they_are_sung` (`view::lanes`)
  - `the_path_finds_planted_word_times_exactly` (lyrics, the letters)
- **K15.** `z` (or `z fit lyrics` in the Transition tab's bottom border)
  zooms the track selected, and only it, to the widest zoom that leaves
  out no word of its lyrics; without timed lyrics it says so and keeps
  the zoom. The Karaoke tab shows the playing song's voice with its
  words where the other tabs have the spectrum, each where it is sung,
  at the zoom that leaves none out (fixed for the song).
  - `z_zooms_the_selected_track_to_fit_its_lyrics`
  - `the_karaoke_tab_shows_the_voice_with_every_word`
- **K14.** While the Karaoke tab shows with the microphone open, the window
  keeps drawing (the meter moves with the voice), whether a song plays or
  not.
  - `the_microphone_is_open_while_karaoke_shows`
- **K19.** The key (`-` `+` `0` on the Karaoke tab, also its Key row, and
  on the Mixer tab, shown on the PLAYER strip) plays the song up to 6
  semitones higher or lower, its tempo kept: every stem but the drums
  shifted, the whole mix without stems. It never moves playback (no
  jump, no gap; positions and the lyrics' timing are unchanged) and is
  heard within 0.1 s of the frame heard when it was asked for, without a
  click; at 0 the file plays bit for bit again. The song's notes and the
  scoring move with the key heard, and Keep records it. It stays for the
  songs the queue runs into and for the song it is on started again
  (Next), one set while nothing plays is the next song's, and another
  output or an engine restarted keeps it; another song picked is in its
  own key. No transition while the key is shifted, and no key change
  while one is set up; new settings wait for the song's own key or the
  next song, and jumps are refused (each says why).
  - `the_keys_change_the_key_on_the_karaoke_tab_and_show_it`
  - `the_key_slider_is_a_row_of_the_tab`
  - `the_mixer_tab_changes_the_key_and_its_player_strip_shows_it`
  - `the_notes_and_the_scoring_follow_the_key_heard`
  - `a_new_engine_is_told_the_key_after_the_queue`
  - `the_voice_goes_to_wav_and_back_with_its_times` (`store::keep`)
  - `in_another_key_the_notes_move_and_the_singing_is_held_to_them` (`core::singing`)
  - `a_sine_two_up_comes_out_at_its_new_frequency_as_long_and_without_a_click` (engine)
  - `the_drums_keep_their_key_and_the_other_stems_are_shifted` (engine)
  - `back_at_0_the_file_plays_bit_for_bit` (engine)
  - `the_key_carries_into_the_next_track_and_goes_at_a_track_picked` (engine)
  - `two_keys_in_a_row_crossfade_as_one_does` (engine)
  - `a_key_asked_while_nothing_plays_is_the_next_songs` (engine)
  - `a_key_asked_during_a_count_in_is_heard_from_the_songs_first_frame` (engine)
  - `a_seek_keeps_the_key` (engine)
  - `a_head_on_a_time_map_takes_the_key_on_it` (engine)
  - `on_a_device_a_key_change_is_heard_within_a_tenth_of_a_second` (engine)
  - `no_transition_in_a_key_and_no_key_in_a_transition` (engine)
- **K10.** A microphone giving only exact zeros for 1.5 s is shown as
  silent, with what to check (on macOS: the system's permission).
  - `a_microphone_giving_only_zeros_is_told_apart` (output)
  - `lyrics_found_come_again_with_their_words_timed_and_kept`
- **K17.** How late the singer's voice comes is one value, for the scoring
  and what Keep records: the delay measured by a sync for the output and
  microphone in use, else the echo canceller's once steady (within 10 ms
  of itself for 3 s; a delay that jumps is never taken), else the one
  estimated from the singing, else 150 ms; the nudge (−200 to +400 ms in
  steps of 10, kept per output and microphone) on any of them. A measured
  or echo delay is corrected by the singing: the estimate (made with one
  measured too, held against it, all the singing averaged, the delay
  nearest it that fits within 0.5 % of the best, once the best fits 1 %
  better than it, the best itself within 60 ms of it) is taken where it
  is within 60 ms of it; further off, the one measured stands. Silence
  and noise move nothing; a sync again lets the estimate go (it must win
  against the new one afresh), the echo unsteady a while does not. A
  nudge wins: with one, even of 0 (kept apart from none, `-` in
  `delays.txt` version 2), there is no correction, and the Delay slider
  sets the nudge on the delay measured, so the delay stays where it was
  set; a sync drops the nudge, and so does `0` with the Delay row at hand
  (else `0` is the song's own key). The tab's Delay row
  shows the value in force, its sync row where it comes from (with the
  singing's correction: `measured · your singing +30 ms`). Mid-song it
  moves at most 20 ms a second; a nudge or a sync is taken at once.
  Another output or microphone starts the estimate and the echo's wait
  over. A word counts when a tenth of its note time is hit, within 3
  semitones of the melody in the singer's own key (one way of scoring);
  the estimate holds the singing to the notes a little more strictly
  (within 1.5 semitones, a quarter of a word: what the bubbles let count
  counts at so many delays that its hill would be too flat to read).
  A word the melody hears no sure pitch of its own in (rapped, spoken,
  screamed) gets one flat note under all of it at its line's middle, and
  a frame on it counts whenever the microphone hears any sound of the
  voice (its band over −50 dBFS), at any pitch or none; it looks, bursts
  and scores as any word. The estimate leaves those notes out.
  - `a_word_without_a_pitch_gets_one_at_the_line_s_middle`,
    `an_any_pitch_note_hits_with_any_sound_and_misses_in_silence`
    (`core::singing`), `a_sound_without_a_pitch_is_voiced_and_quiet_is_not`
    (`jodel_rhythm::yin`)
  - `the_delay_in_force_is_the_first_there_is_and_says_where_it_comes_from`
  - `the_singing_corrects_a_measured_delay_a_little_short`
  - `mid_song_the_delay_never_jumps_but_a_nudge_or_a_sync_does_at_once`
  - `another_pair_starts_the_estimate_over`
  - `singing_heard_120_ms_late_is_found_within_10_ms` (`core::lag::estimate`)
  - `the_singing_corrects_a_delay_measured_a_little_short`,
    `a_sync_again_lets_the_estimate_go`,
    `noise_never_corrects_a_delay_measured` (`core::lag::estimate`)
  - `the_singing_corrects_a_measured_or_echo_delay_near_it` (`core::lag`)
  - `a_word_asks_a_tenth_of_its_note_time`,
    `any_key_counts_the_shape_within_three_semitones` (`core::singing`)
- **K20.** With the game on, a note's bubble (a bar under its letters in
  the picture; on the GPU's stage a word's pill is its
  notes' bubbles in a row) fills with a glowing liquid as the singer's pitch
  hits it, poured in from its start to a level: how much of it was hit
  (a gap under 60 ms bridged). The liquid's front is a living surface (a
  meniscus and waves moving along it, sloshing a moment when the fill
  jumps, as in the sweep) and a light shimmers through it. The moment a
  word counts as the scoring counts it (a tenth of the frames it
  will have had hit, one more to be sure; one the scoring counts that
  never got there, as it ends), all its bubbles fill, the part already
  sung and the part to come: a sweep across the word to full (0.2 s),
  and the word is won (its scoring, the streak and a rescue shot go by
  that, as ever). A bubble is also full once its fill
  covers 85 % of it, then sweeps to full. In the
  last stretch (above 85 %) its skin strains: a slight bulge (up to
  about 1.1 times) and a wobble. Full, it bursts (0.5 s) once its word is
  over too, as the word's end passes the playhead, never before: a word
  won while still sung is held full till then and pumps, growing slowly
  up to 1.12 times as thick (most of the way in a second) with a slow
  breath (3 %, 1.5 a second), its strain calming to 30 % and its glow
  rising, straining fully again in its last 0.2 s. The longer it was held
  (from 0.3 s, the most at 2 s) the bigger it bursts: from as large as it
  grew, up to twice the drops and bits, flying up to 1.6 times as far
  and as large, its overfilling glowing further, its pop louder with a
  body an octave under it. A word held a moment bursts as any. On the
  stage a word sung longer than the lane behind the playhead is cut where
  the lane ends on the left (its text fading there), so its bubble is
  seen to its end. Bursting,
  the whole bubble goes at once,
  on the stage and in the picture, and is gone: it overfills,
  bulging to 1.3 times in
  80 ms, then tears; its liquid splashes out in 12 drops of a few sizes
  in its colour that arc out and fall, stretched along their way, fading,
  with 6 torn bits of its skin and a few sparkles; a faint wet sheen fades
  where it was in 0.2 s; then the spot is empty (the word keeps its sung
  colour). A bubble never full (filled partly, its word not counting)
  keeps its liquid at its level and never strains, overfills or bursts.
  In the window the GPU draws the liquid and the burst, the stage's
  bubbles and the picture's alike: one instance a bubble's liquid in the
  stage's pipeline (its level, pressure, wobble phase, when it jumped and
  when it bursts; the surface, wobble and overfilling worked out in the
  shader from the time) and one record a burst for the particles (its
  drops and bits). The picture painted on the processor paints a
  bubble's bar empty under its liquid and stops painting it as its burst
  starts (it changes once); the software window paints the fill flat and
  draws no burst, the bar simply goes. The shaders' maths is held to the
  processor's on the GPU. It all goes by the
  singing's own time, the song's as heard less the delay (its frames come
  that much later), so the sweep and the burst are seen whole; a paused
  song holds them; the singer's arrow and dot go by it too. A bubble is
  full once, at a time the frames up to it fix; sought back under a
  second (a nudge mid-song too), what the frames from there did to the
  score (and the key followed) is taken back and they are heard again,
  the score before kept: no burst comes twice, no word scored bursts
  again; a bubble no longer full shows again as it is and bursts again
  only when it fills again. When each bubble bursts is plain data for
  whatever follows it (the sounds: `core::bubbles::pops`), decided a
  sweep ahead for one held full: its pop sounds as it bursts, climbing
  the ladder in the order the bubbles burst (a word rescued bursting
  before its shooter, held on, one step under it), and a rung's stinger
  goes with the pop that reaches it.
  - `a_long_word_won_early_bursts_only_at_its_end` (`core::singing`)
  - `a_bubble_held_full_pumps_then_bursts_the_bigger_the_longer`
    (`view::bubbles`)
  - `a_word_bursts_into_beads_and_felt_confetti` (`gui::stage::crumbs`)
  - `a_word_longer_than_the_lane_behind_is_seen_to_its_end`
    (`gui::stage::words`)
  - `a_word_held_full_pops_as_it_ends_and_bigger`,
    `a_rescue_across_a_rung_never_takes_the_ladder_back` (`sfx::happenings`),
    `a_word_held_full_long_pops_bigger` (`sfx::conductor`)
  - `a_word_counted_is_full_at_once_over_all_its_notes` (`core::bubbles`)
  - `a_word_is_full_exactly_when_the_scoring_counts_it` (`core::bubbles`)
  - `each_bubble_is_full_once_its_time_fixed_by_the_frames_up_to_it`
    (`core::bubbles`)
  - `a_seek_back_takes_back_what_was_heard_from_there` (`core::bubbles`)
  - `short_seeks_back_in_a_row_are_as_heard_straight`,
    `a_delay_nudged_mid_song_is_as_heard_straight` (`core::singing::undo`)
  - `a_word_fills_part_by_part_sweeps_full_then_bursts` (`view::bubbles`)
  - `a_bubble_under_pressure_bulges_and_wobbles`,
    `the_front_ripples_and_sloshes_after_a_jump` (`gui::stage::shapes::liquid`)
  - `a_bubble_leaves_a_fading_sheen`,
    `the_bits_of_skin_fly_out_and_fade`, `the_drops_arc_out_fall_and_fade`
    (`gui::particles::shards`)
  - `the_sparkles_fly_up_and_fade`, `a_burst_on_a_lane_goes_by_with_it`
    (`gui::particles`)
  - `the_particles_shader_draws_what_sprite_says`,
    `the_stage_shader_s_liquid_is_its_reference` (`gui::shader_check`)
  - `a_word_s_bubble_bursts_once_however_late_the_voice`,
    `a_bubble_partly_filled_never_pops` (`gui::stage::shapes::pop`)
  - `the_arrow_shows_while_singing_however_late_the_voice` (bubbles)
  - `a_seek_back_brings_no_ghost_bursts_on_the_stage` (bubbles)
  - `a_bubble_bursts_over_the_picture_and_is_gone_from_it` (bubbles)
  - `the_gpu_draws_the_bubbles_over_the_picture` (bubbles)
  - `the_stage_bursts_a_word_counted` (bubbles)
  - `a_bubble_partly_filled_never_pops` (bubbles)
  - `a_bubble_unpopped_by_a_seek_back_shows_again` (bubbles)
- **K21.** With the game on, the singing shines at the tier its last
  phrase reached (K22: Good, Great, Awesome, Amazing, Diva the top;
  none: nothing): in the window's stage, rainbow bands fan out from the
  playhead behind the pills, their colours running round (more bands,
  reaching further, brighter and turning faster a tier up: a soft
  shimmer at Good, half the lane lit at Awesome, the whole lane glowing
  from Amazing), coming in over 0.25 s from how
  strong it showed; down a tier (not lost), it eases down the same way
  and shines on; a swirl turns round the singer's arrow; the
  multiplier's × shows in rainbow over the playhead, popping as it goes
  up a rung, and left of it, on a dark pill, the rung's name in its
  tier's colour over the streak ("Amazing" over "42 in a row", then
  "×16": narrow, for narrow and upright windows too; laid out by the
  widest it can be, smaller where the screen's edge is near, never past
  it). Each phrase decided throws a
  burst from the playhead for each tier the shine went up (once a
  phrase; sought back under a second, not again; begun again, again):
  stars, notes and rainbow bits shot out, mostly up, spinning, arcing
  down and fading. A phrase reaching no tier collapses the bands and the
  swirl into the playhead over 0.5 s, their colour draining. A seek
  snaps the shine to its tier, with no rise or collapse. In the picture
  (no stage) the bar under the word being sung gets a rainbow edge while
  it shines, and a smaller burst from it a step up. Great adds a glow
  round the lane; each tier above keeps what the one below shows and
  adds to it, a jackpot growing. Awesome: the rainbow brighter over more
  of the lane, the screen's edges on fire at 0.3 (held), a fountain of
  coins from the playhead as its rung (×8) is reached and a coin flicked
  up out of each word hit while the rung holds. Amazing: flames blazing
  off the lane's edges, the edges' fire at 0.6, the line sung on fire
  at 0.3 (held), the fountain at its rung (×16), the flicks and marquee
  bulbs round the lane at 0.6 while it holds. Diva: angels descending
  (a flight every 2.2 s while it holds, the first as soon as it is to
  hold), the edges' fire at 1, the line sung on fire at 0.6 (held); a
  phrase reaching it fires a jackpot of coins and stars from the meter
  and slams "DIVA!" down; reaching its rung (×32) fires the fountain, a
  rain of coins and a slam of "×32"; while it holds, the flicks and the
  bulbs at 1 (every other bulb flashing). Where the word slams down, an
  announcer sings it ("di-VA!", "times thir-ty-TWO!"): one voice of the
  game's synth, in the song's key on its grid, its first vowel on the
  beat the word lands on (the jackpot's downbeat, the stinger's hit), its
  syllables on the eighths after, the last falling a step as it ends;
  under the stinger, softer still over a line being sung, not at all
  with no key known; in a theme's voice where it has one (Halloween's a
  ghost, Winter's a jolly deep voice), on the same notes. Each of these is an effect its
  tier's row lists (held while the singing is at it, eased between the
  rows as its glow eases; fired by a phrase reaching it; fired by
  reaching its rung; or held while at its rung, eased in and out), drawn
  at its point of the stage. They move with the beat where the song's
  grid is sure: the fire flaring on a bar's first beat and breathing
  with the bass, the bulbs chasing a bulb a beat, the coins raining in
  bursts on the beats, the word landing on a bar's first beat and
  shaking the screen. The lyrics and the score stay readable: the edges'
  fire shrinks back from the lyric band and the score's corner (the
  points top right and the rung under them) and shows at most faintly in
  them, the bulbs' glow ends before the line,
  the word lands between the top of the screen and the lane, the line on
  fire keeps its letters' shapes and brightness. The line sung frosted
  is made too and no row lists it. What comes down at the top is
  drawn by one rule whatever the theme: each of its figures (an angel,
  a ghost, a disco ball, a beach ball, each with what it throws) behind the stage
  (under the lane, the bubbles and the lyrics, over the backdrop) or in
  front of it, decided as its flight comes and kept for its life, never
  more than a third of the figures on the screen (every flight's, round
  down) nor more than two in front at once, flights of a time sought
  away from (or another song's) counting no more; one in front never
  over a word's pill longer than 0.4 s at a stretch (worked out ahead
  from its motion and the lane's pills: one that would linger is behind
  all its life; a disco ball is lifted up its thread out of the pill's
  way instead, eased over 0.6 s before it comes, down again after, never
  over a pill, its way worked out again from where it is when the window
  is resized; one found over a pill too long anyway goes behind at once); their light is added onto the frame tone
  mapped as the bloom's is, the angels and ghosts with a glow of their
  own in place of it; a disco flight's three balls one in front at
  most; the balls hang anywhere over the lane, high to low, and no two
  ever meet, every flight's: in a layer (behind, in front) each keeps a
  column of the screen of its own, at most one a layer for each 400 px
  of the width (never fewer than two), and one in front over one behind
  hangs clearly above it all their time at once (one without room does
  not come; one in front sent behind without room fades out over 0.3 s,
  never popping); a beach flight's three
  balls likewise, the one in front bouncing high, its floor over the top
  words, the others from the middle down behind. Over the stage besides
  goes only each flight's glitter, a few small, faint, short-lived
  sparkles falling, held to one cap for every flight. The
  glow, the flames, the jackpot, that glitter and the slammed word's
  glow are light:
  drawn apart at high range, blurred down a chain of halved textures and
  back up, tone mapped and added over the frame (they bloom). Each frame
  the processor gives only the time, the tier (when it changed and how
  strong it showed then), where the lane is, a record a burst and the
  music (the beat and the bar, the levels, the pitches); the shaders move
  it all, their maths held to the processor's on the GPU. The software
  window draws none of it.
  - `the_call_lands_on_the_slam_s_beat_in_key`, `the_call_goes_with_the_slam`,
    `the_call_stays_under_the_stinger_and_ducks_under_singing`,
    `a_theme_s_announcer_calls_the_same_in_its_own_voice`
    (`sfx::conductor`), `a_mono_retrigger_slides_to_its_note`,
    `a_note_s_own_shape_moves_its_vowel` (synth)
  - `every_row_is_in_order` (`tiers`: a row a tier, each looking and
    sounding other than the one before, its sounds' layers all the row
    before's and more, its mark on the meter, its rung above the one
    before)
  - `the_glow_eases_in_and_a_seek_snaps_it`,
    `a_step_up_for_each_level_with_the_phrase_only`,
    `a_step_up_for_each_tier_passed`,
    `a_rung_reached_comes_with_its_moment_and_a_seek_snaps_it`
    (`gui::streak`)
  - `the_badge_comes_pops_and_goes_with_the_rung`,
    `the_pill_fits_before_the_times_and_inside_the_stage`
    (`gui::stage::badge`)
  - `a_new_level_rises_and_a_lost_one_collapses`,
    `a_drop_of_a_level_eases_down_and_shines_on`, `the_rainbow_goes_round`
    (`gui::shine`)
  - `the_bands_grow_with_the_level`, `a_lost_streak_collapses_into_the_playhead`,
    `a_drop_of_a_level_still_shines`,
    `the_shine_an_instance_was_made_with_is_read_back` (`gui::fx::rainbow`),
    `a_step_up_bursts_and_its_pieces_arc_and_fade` (`gui::fx::step_up`),
    `a_flight_comes_every_while_at_the_top_and_at_once_after_a_seek`
    (`gui::fx::flight`)
  - `a_held_strength_is_its_row_s_at_the_row_and_eases_between`,
    `the_lane_glow_ramps_between_the_rows_that_list_it`,
    `the_fire_comes_with_the_rung_and_is_held_while_at_it`,
    `the_rainbow_is_as_strong_as_the_row_its_glow_eases_by`,
    `a_phrase_fires_its_row_s_effects_once`, `no_row_moves_what_it_fires`,
    `rung_effects_are_held_and_fired_by_rung`,
    `the_music_moves_what_a_row_lists` (`gui::fx::board`)
  - `the_beat_and_the_bar_run_between_the_grid_s_beats`,
    `off_the_grid_the_beat_runs_on`,
    `the_pulses_fall_away_and_fade_where_the_grid_is_unsure`,
    `the_levels_the_melody_and_the_sections_come_from_the_waveform`,
    `the_song_heard_is_made_once_an_analysis` (`gui::fx::music`),
    `the_phase_runs_between_two_beats` (`jodel_rhythm`)
  - `the_registry_is_whole_and_its_names_unique`,
    `no_two_effects_define_the_same_wgsl_name`,
    `the_line_sung_takes_the_strongest_treatment` (`gui::fx`),
    `nothing_of_the_library_shows_at_no_tier` (`gui::stage::meter`),
    `the_screen_passes_get_the_lyric_band` (`gui::stage`),
    `the_score_s_corner_is_kept_clear`
    (`gui::fx::edge_fire`),
    `the_score_lies_in_its_corner` (`gui::stage::score`),
    `runs_split_by_group_and_treatment` (`gui::stage::gpu::groups`)
  - what keeps the stage fast on Apple's GPUs (PERFORMANCE.md):
    `each_pipeline_carries_only_its_own_effect_and_picks_by_its_group`,
    `the_screen_passes_draw_only_strips` (`gui::stage::gpu::groups`),
    `every_kind_moves_and_every_look_is_drawn_by_its_own_line`,
    `the_particles_pick_a_drawing_by_its_look_alone` (`gui::particles`)
  - `every_effect_s_shader_is_its_reference`, `every_group_compiles`,
    `the_stage_shader_s_label_pop_is_its_reference`,
    `the_particles_shader_draws_what_sprite_says` (`gui::shader_check`)
  - `the_stage_draws_the_same_frames` (fx_digest),
    `a_look_moved_by_the_music_reaches_the_lyric_treatment`,
    `a_theme_s_dress_reaches_the_lyric_treatment` (fx_looks)
  - `light_rolls_off_to_white` (`gui::bloom`),
    `the_bloom_s_tone_map_is_its_reference` (`gui::shader_check`)
  - `the_bands_shine_by_the_tier`, `a_step_up_bursts_once_a_tier`,
    `a_phrase_without_a_tier_collapses_the_shine`,
    `the_picture_s_bar_gets_a_rainbow_edge` (streak)
- **K22.** Each phrase (a sung line) shines: once its frames are in (0.35 s
  after its last note), it is measured (its words' frames within 3
  semitones of their notes, how far off the notes its pitch is, the
  voicing's lag, the spread on held notes, the long notes held, its top
  and bottom reached) and held against the original singer's same
  phrase (the song's vocals heard as the singer is, the least of three
  hearings; a word's frames counted while it is sung, half the
  original's on it counting it whole): its shine, the coverage's share
  times the quality measures' shares weighted (pitch 0.45, timing 0.20,
  steadiness 0.15, sustain and range 0.10). Its tier: Good at 60 % of
  the original, Great 72 %, Awesome 80 %, Amazing 87 %, Diva 94 % with
  the pitch's share at 92 % too, each bar times what the original itself
  reaches on that phrase in its everyday hearings (another rate, the delay off,
  octave errors, pitch lost: the least, less half its spread) where
  that is under 1, so the original reaches Diva's bars on every phrase;
  a phrase it reaches under 70 % of itself on has no shine (there half
  the phrase sung, or near silence, could be Diva). A phrase the
  original is heard too little on (under two words, or 15 % of its
  notes) has no shine. Diva is earned in a row: a phrase reaching its
  bars counts as Diva only right after a phrase that counted Amazing or
  better, else as Amazing (its tier row says so: `earned`), so the first
  phrase scored is never Diva and the original is Diva from its second
  phrase on; the phrase before is the last one scored (one without a
  shine is skipped), forgotten as the scoring starts over (the song from
  its start, a seek back over a second) and as it was after a seek back
  under a second. The tier a phrase counts as is the one everything reads:
  the meter's badge, the marks, the effects and sounds, the diploma.
  The original's phrases are measured as the song is prepared, never as
  it is sung: once its words are settled timed and its analysis and stems
  are kept (from the kept stems' vocals; nothing separated for them), and
  again for the words a Save or an Audit in Edit Mode settles, as saved,
  before what waits ahead; kept in the song's folder (schema `shine`, the
  measuring's version in the file, with the words and melody they were
  measured for). The karaoke only reads them in: a song sung without them
  kept for the words it shows has no shine, and its preparation is asked
  to measure those very words before what waits ahead (a Save's draft as
  it shows after the Save, not the record read back); it shines once they
  are kept. Nothing is measured while Karaoke mode holds the card (no
  heavy work as a song is sung, on the processor either): a song sung
  without its phrases kept has no shine while it is sung (a measuring
  under way as the mode comes stops at its next hearing of the voice,
  nothing kept), and what it asked for is measured first once the mode
  lets go. A draft not saved,
  or a take shown in its place, has no shine (nothing read nor asked for
  it) until it is saved; words timed line by line have none. After a
  Save the record settled and the draft shown are each measured once this
  run (the draft last: the one file holds it); the same words settling
  again are not looked at again. A song analysed anew has its latest words
  looked at again on the melody kept. The meter at the top of the stage fills as the phrase is sung (its words
  hit) and springs to the shine reached, its tier's name popping over it
  on a badge (popping and fading as the shader times it, drawn over the
  light); the top right shows the points and under them the
  multiplier's rung as the badge names it ("Amazing ×16", whatever the
  last phrase reached), the points rolling up as on an odometer (only the figures
  that change turning, the low ones spinning laps on a big jump; each
  change in its own 0.35 s to 0.6 s, eased, alongside those still
  rolling: never past the score, never more than 0.6 s behind it, each
  column turning only forward; a lower score or one just come shown at
  once). Along the bottom the song's progress shows each phrase in its
  tier's colour, a mark a phrase popping as its tier is decided (a
  little jackpot on Diva), and the time left in a ring that drains, in
  the rainbow while the singing shines. Words hit in a row climb the
  multiplier's rungs, a rung a tier (its row's), named after it: ×2 Good
  at 8 in a row, ×4 Great at 20, ×8 Awesome at 40, ×16 Amazing at 75,
  ×32 Diva at 120 (a song has about 250 words, so a perfect singer
  reaches ×32 about halfway); a word is worth 100 points times the multiplier.
  A word missed alone is rescued by the next word won: its shot (the
  `zap` event) lands 0.32 s later, the word fills and bursts 0.2 s on, and as it bursts "SAVED!" is slammed
  down behind the playhead where a tier's word slams ("DIVA!": the same
  big letters, fall, squash, bounce and dust, a little smaller, butter
  yellow rimmed tomato red, shaking the screen less; a tier's slammed
  word showing wins, none under the meter) and the `saved` event plays
  with the word's pop (a quick pluck up the chord). Each
  word scored, the streak up a rung (to which) or broken (from which),
  and each phrase's tier decided are kept as the
  singing's happenings, plain data for what follows them (the game's
  events, each playing its theme's jingle); a
  song's result has its phrases' tiers, its best tier and how many
  reached each.
  - `the_original_shines_as_itself_and_silence_not_at_all`,
    `a_singer_off_the_notes_shines_less_in_another_key_alike`,
    `the_bars_are_a_share_of_what_the_original_reaches`,
    `diva_is_earned_in_a_row`,
    `weak_singing_is_never_diva_however_low_the_par`,
    `a_reference_from_a_voice_and_as_text`,
    `the_singing_scores_each_phrase_as_it_ends` (`core::shine`),
    `every_earned_row_has_a_row_below` (`tiers`)
  - `short_seeks_back_in_a_row_are_as_heard_straight` (`core::singing`:
    the happenings, the phrases' shine among them, as heard straight),
    `a_streak_multiplies_the_points_and_two_misses_end_it`,
    `a_single_word_missed_is_rescued_by_the_next_word_won`
    (`core::singing`: the rungs and their points)
  - `saved_slams_down_as_its_shot_lands`,
    `saved_is_smaller_and_its_own_colour` (`gui::fx::slam::saved`),
    `saved_slams_down_unless_a_tier_s_word_shows` (`gui::stage::effects`),
    `nothing_shows_under_the_meter_for_a_rescue` (`gui::stage::meter`),
    `a_shot_zaps_and_its_word_pops_saved_as_it_bursts` (`sfx::happenings`)
  - `shine_files_are_pinned` (schemas)
  - `preparation_keeps_the_phrases_once_for_the_words_and_melody`,
    `preparation_waits_for_the_stems_and_the_analysis`,
    `the_karaoke_reads_what_preparation_kept_and_never_measures`,
    `nothing_the_karaoke_runs_measures_a_voice`,
    `a_shine_told_kept_is_read_in_again_for_the_song_sung`,
    `a_measuring_cut_short_keeps_nothing`
    (`work::shine`)
  - `songs_settled_timed_wait_for_their_words_in_their_lane`,
    `the_karaoke_asks_for_the_words_it_shows_and_the_analysis_for_those_waiting`,
    `preparation_measures_each_songs_words_once_and_again_after_a_save`,
    `a_draft_saved_shines_as_the_karaoke_shows_it_after_the_save`,
    `the_lyrics_worker_measures_what_the_karaoke_and_the_analysis_ask_for`,
    `an_ask_is_never_replaced_by_words_settled_after_it`,
    `words_forgotten_or_replaced_while_measured_are_not_held_again`,
    `words_settled_again_are_not_looked_at_again_this_run`,
    `an_analysis_kept_anew_has_the_latest_words_looked_at_again`,
    `words_cut_short_are_first_again`,
    `words_settled_while_an_ask_waits_come_after_it`,
    `words_cut_short_go_back_to_their_lane`,
    `nothing_is_measured_while_the_mode_holds_the_card`
    (`work::lyrics::shining`)
  - `only_words_settled_or_saved_are_landed_for_the_shine`
    (`core::karaoke::edit`)
  - `the_game_is_heard_where_it_lands`,
    `a_seek_calls_off_what_the_game_planned` (sfx: the events' jingles
    played live by the desk's synth, on the song's grid, in its key),
    `a_note_is_heard_from_the_stream_frame_it_was_sent_on`,
    `a_late_note_starts_at_once_or_is_dropped_and_a_seek_calls_off_what_waits`
    (output's `live`), `bubbles_bursting_together_ripple_up_the_ladder` (`sfx::happenings`)
  - `a_jump_rolls_up_to_the_score_and_never_past_it`,
    `a_word_turns_only_the_figures_that_change`,
    `its_lag_is_bounded_while_points_keep_coming`,
    `a_seek_back_or_a_new_song_snaps`,
    `it_draws_the_points_at_rest_and_rolls_inside_its_slots`
    (`gui::stage::score`), `the_score_names_the_rung`
    (`view::karaoke::mode`)
  - `the_stage_asks_for_frames_while_its_score_rolls`,
    `a_score_come_while_the_mode_was_left_shows_at_once`
    (`gui::stage_view`),
    `pictures_moving_by_themselves_bring_calm_frames` (`gui::paint`)
- **K23.** `p` held in Karaoke mode, the demo sings: the game hears a
  perfect singer in place of the microphone (with one open or none), for
  showing the game off. Its frames are the notes the bubbles are made of,
  a few cents of slow wobble on them, nothing where no note is due, at
  the song's time as heard: no voice of it comes late, so while it is
  held the game's delay is none, and its arrow takes up each note as the
  note reaches the playhead (on the frame's own time, at any frame rate);
  the words burst, the streak, the multiplier up to ×32 Diva, the
  shots, the shine and the sounds go as for a singer on time; the
  microphone's pitch is not listened to meanwhile, nor is the delay
  estimated from it. Let go of (or the window left, or the mode), it
  stops at once: nothing after, what it sang stands (no word judged
  again, the streak kept, no moment taken back), and the microphone is
  heard from where it stopped (its voice comes late, so its first frames
  are of moments the demo sang; a seek, another song or the mode left
  ends that wait at once). Pressing or letting go of it moves the stage's
  and the sounds' time by the delay at once. "AUTO" shows in the stage's
  top left corner while it is held. A song the demo sang in (since its scoring last started) shows its result and
  diploma as any, never as a best ("Sung by the demo key: not a best"
  where the best goes), and its singing is not kept (`karaoke_keep`);
  nor is a song's without a voice in it (under a second of the pitch
  tracker's frames with a pitch: the microphone muted or silent, nothing
  sung).
  - `held_through_a_phrase_every_word_bursts_and_the_multiplier_goes_up`,
    `let_go_it_stops_at_once`,
    `let_go_what_it_sang_stands_and_the_microphone_goes_on_after_it`,
    `nothing_is_sung_off_the_notes_and_nothing_without_the_key`
    (`core::singing::demo`)
  - `the_demo_s_arrow_takes_up_each_note_as_it_reaches_the_playhead`
    (bubbles)
  - `a_song_the_demo_sang_shows_its_result_and_sets_no_best`
  - `the_demo_key_is_held_in_the_mode_only`
  - `the_demo_sings_with_no_microphone` (app)
  - `a_song_the_demo_sang_in_is_not_kept`,
    `a_take_without_a_voice_is_not_kept` (`store::keep`)
- **K18.** `s` on the Karaoke tab (or the palette) syncs, with a
  microphone open (else it says one is needed) and the player's strip
  heard on the Mixer tab (not muted or far down, nor another strip soloed:
  a stem's strip soloed silences the clicks too): the song stops, 8 clicks at 90 BPM play after a
  second of silence, on an output of their own (nothing else changes what
  plays), and a "ta" with each is timed in the frames the voice is scored
  in (the song's voice left before the microphone's tap moves to the
  clicks left out). Five answers within 150 ms of their median make the
  delay (their median), kept with `enter` for the output and microphone
  the sync started with (`delays.txt` beside the settings), the nudge
  dropped; else "again?". `r` goes again, `esc` cancels (each a button too),
  leaving the tab calls it off, the output changing ends it.
  - `s_stops_the_song_and_plays_the_clicks_with_a_microphone_open`
  - `no_sync_without_a_microphone_or_where_the_clicks_are_not_heard`
  - `a_delay_measured_is_kept_for_its_output_and_microphone_the_nudge_back_to_0`
  - `a_delay_is_kept_for_the_pair_it_was_measured_with`
  - `too_few_answers_ask_for_another_go_and_leaving_the_tab_calls_it_off`
  - `the_panels_buttons_take_clicks_and_nothing_else_does`
  - `the_app_plays_the_clicks_and_hears_a_ta_after_each`
  - `the_output_changing_mid_sync_ends_it`
  - `the_songs_blocks_left_at_the_start_are_left_out` (`sync`)
- **K24.** The game (`g`, `karaoke_game`) sets the mode's backdrop: with
  it on, where stories are made (K29), the song's story (its scenes all
  through the song, each drawn from its Gaussians, the loading screen
  until the scene showing is drawn);
  with it off (the notes on or not), or where no stories are made (no
  story's models, no scenes' models, no data folder: the game is played
  then all the same), the song's cover blurred heavily, dark and still,
  fills the window, no look over it. Switched mid-song, the next frame
  cuts to the other. While the mode waits for Start or Next (entering
  it, a song held after another's end, the result screen; Next pressed,
  until its song is heard), the game on or off, the backdrop is the
  cover of the song Start or Next plays, as an album cover: whole (never
  cropped, its shape kept), sharp (drawn at every pixel of the window),
  still, in the middle of the window at three quarters of its height (at
  most of its width), its corners slightly rounded, a soft shadow under
  it, over that cover blurred heavily and dark filling the window; no
  look over it (no cover yet: the plain ground), never the song before's
  story or cover; a song paused mid-song keeps its story for Resume. As
  that song starts, the backdrop fades from its framed cover through
  black to what shows for it then (its first scene, the loading screen
  while that is not drawn yet, the blurred cover with the game off):
  500 ms, half down, half up, eased.
  The loading screen is the song's cover filling the window (cropped,
  shaded, sharp, still) and over it, on a felt card, the song's title,
  its artist and a line saying what it waits for (the story, the
  scene's Gaussians being made or read, the card getting ready). It
  shows at least a second, until the scene showing is drawn from its
  Gaussians, then fades into it in half a second. It never holds the
  song back: Shift+Start plays at once under it and Start's countdown
  runs over it. A seek into a scene not drawn yet brings it back; a cut
  to a scene already read does not. A new story shows it again. `b`
  switches the scenes between SHARP's Gaussians and InfiniSplat's at
  once, a caption top left saying which (and the zoom that keeps the
  frame inside them, up to 4×) for two seconds.
  The game and the notes (`p` on the tab, `karaoke_notes`) set its
  sounds. The
  game's live sounds (the pops, the clinks, the
  stingers, the chimes, the jackpot, the payout) go with its bubbles:
  with the game on and the notes hidden, none plays, and switched
  mid-song what was planned and not heard yet is called off. A song's
  diploma still shows after it with the game on, notes or not (the game
  scored it), and its sounds play.
  - `plain_karaoke_has_the_blur_alone_and_the_game_its_story`
    (`gui::backdrop`)
  - `the_backdrop_shows_by_the_mode_s_setting_and_by_the_tab`
    (`gui::backdrop`)
  - `waiting_for_start_shows_the_held_song_s_cover_not_the_story_before`
    (`gui::backdrop`)
  - `the_song_starting_fades_from_its_cover_through_black`
    (`gui::backdrop`)
  - `the_backdrop_draws_the_plain_ground_on_the_gpu_until_a_scene_is_drawn`
    (`gui::backdrop`)
  - `the_loading_screen_shows_till_the_scene_is_drawn_and_fades_out`,
    `the_loading_screen_shows_a_second_even_when_all_is_ready`,
    `a_seek_brings_the_loading_screen_back_a_cut_does_not`,
    `a_new_story_shows_the_loading_screen_again`,
    `the_loading_screen_s_ground_is_the_cover_calm` (`gui::backdrop`)
  - `the_cover_shows_a_second_at_the_least_then_fades_out`,
    `a_seek_into_a_scene_not_ready_brings_the_cover_back`
    (`gui::backdrop::loading`)
  - `the_loading_screen_fades_from_the_cover_into_the_scene_on_the_gpu`
    (`gui::backdrop::splats`)
  - `the_backdrop_key_cycles_every_maker_s_gaussians` (`core::karaoke`)
  - `the_game_is_silent_with_its_notes_hidden` (sfx)
- **K25.** The game's sounds support the song and never overtake it:
  each follows the loudness of the music it is heard over (the sung
  song as the karaoke plays it, measured as the song was prepared) one
  for one, a dB down for each LU the music is under −11 LUFS short-term,
  never over their full level (0 dB) however loud the music, never under
  −20 dB (near silence, silence). So a word's pop sits about 11 LU under
  the music in a quiet verse as in a loud chorus (Fast Car's verses as
  Joyride). The music a sound sits on is the quietest of the 3 s before
  it and the 3 s after it: down already at a drop into a quiet bridge,
  up only once a loud part is under way. Each sound takes its level
  once, as it starts, where the song is heard then (seeks included), and
  keeps it while it sounds: no sound's level changes while it plays; the
  level lands in full on loud sounds and soft ones alike (the synth's
  compressor hears each as at its full level). A song is ready to sing
  only once its loudness is measured (in the step that takes it apart;
  stems kept before owe that step again for it alone, never separated
  again); while it is not read in yet, the sounds are at −20 dB. The
  result after a song takes the song's whole level: its paper, pen, stamps and tunes
  are the same synth's, each the same every time and timed inside to
  what the stage draws (the rustle to the sheet's front, the pen to the
  signature's stroke, a stamp as it lands). The Effects strip's fader is
  the user's own on top (0 dB: as set).
  - `each_sound_takes_the_song_s_level`,
    `every_sound_drops_by_its_full_level`,
    `no_sound_changes_level_while_it_sounds` (`sfx::conductor`)
  - `the_sounds_keep_a_fixed_distance_under_the_music_and_never_go_over_0_db`,
    `the_songs_numbers_land_a_pop_about_ten_lu_under_the_music`,
    `a_quiet_intro_takes_the_sounds_lower`,
    `a_quiet_bridge_takes_the_sounds_lower_before_it_starts`,
    `silence_takes_the_sounds_to_the_floor`,
    `a_loud_chorus_takes_the_sounds_no_higher_than_0_db`,
    `every_level_is_the_rule_s_for_the_quietest_of_its_passage`
    (`sfx::conductor::calibration`)
  - `every_sheet_sound_is_heard_and_ends`, `the_rustle_follows_the_sheet`,
    `the_signature_follows_its_stroke`,
    `a_stamp_lands_on_the_sheet_when_drawn` (`sfx::conductor`)
  - `the_bus_level_comes_before_the_limiter`,
    `a_note_s_own_level_is_set_as_it_starts` (synth),
    `a_level_heard_at_lands_after_the_compressor` (synth, `bus`)
  - `the_stems_kept_are_measured_with_the_voice_as_the_karaoke_plays_it`,
    `the_stems_fed_as_separated_measure_as_kept`,
    `an_old_or_file_loudness_is_measured_again`,
    `the_reader_reads_the_course_kept` (`work::loudness`)
  - `stems_kept_without_loudness_owe_it_alone`,
    `a_loudness_not_read_now_is_never_measured_again` (`work::rhythm`)
  - `the_stems_step_follows_what_is_told_and_never_sticks` (`core::prep`)
  - `an_analysis_read_in_waits_for_its_stems_and_loudness` (`karaoke_ready`)
- **K26.** A song's lyrics edited by hand (Edit Mode's, K27) are the
  user's own, kept beside the lyrics' cache and never forgotten with it,
  read where they are while the data folder moves. They are a record of
  their own (not the player's lyrics as it holds them): the words as last
  saved (times, pins, marks, pitches, voice levels), the last audit kept
  apart from them (a later save leaves it; a new audit or Revert replaces
  it), what was heard (the song's key, which must be its folder's, its
  length, its stems), the conventions its times and pitches are meant by,
  labels, and the aligner's timing apart, each of its words paired with the
  word it timed. Changing the aligner or preparing vocal tracks leaves a
  record intact. Nothing is lost: a file that cannot be read now, is
  damaged, is another song's or a newer player's is never written over
  (the save refused, said); a save that fails leaves what it would have
  written beside the record, each failure its own copy named by when
  (`lyric-edits.unsaved.<secs>.txt`); Revert sets the record aside, each
  Revert its own copy named by when (`lyric-edits.reverted.<secs>.txt`,
  a set-aside audit never written over). An older
  player's files are taken over: its audit as an audited record (made
  before the conventions were written down, when not known, its untimed
  sung words counted), its sparse corrections, the first version's without
  pitches too, timed around their pins and then taken over as a saved
  record by the lyrics' worker alone (a look-up never writes), the old file
  kept beside it as it was (`lyric-edits.v<version>.txt`). The bubbles
  use the melody over each edited interval. A pitch set by hand replaces it
  with a note or slide that follows key changes. A word marked as
  not to be sung (an older player's edits)
  gets no bubble and is not scored; in the mode the voice is turned up
  over it (6 dB over the slider's level, to at least -6 dB), smoothed over
  50 ms, or played at the level set over a word. Every change is undone
  and redone (the app's history, Z9).
  - `edits_are_kept_and_found_while_the_data_folder_moves`,
    `a_record_keeps_the_truth_and_reads_back_as_it_was_written`,
    `a_save_after_an_audit_keeps_the_audit`,
    `keep_never_writes_over_a_file_it_cannot_read`,
    `revert_sets_the_record_aside_and_loses_none`,
    `records_under_earlier_conventions_stay_readable`,
    `a_damaged_record_is_not_read`,
    `a_save_carries_over_what_the_lyrics_do_not_hold`,
    `a_proposal_pairs_with_the_words_it_timed`,
    `a_proposal_known_by_its_version_finds_its_words`,
    `the_dataset_holds_every_audit_a_line` (`work::lyrics::edits`)
  - `hand_timed_words_survive_reload_with_a_different_timer_and_no_cache` (`work::lyrics`)
  - `export_writes_every_audit_a_line_and_pairs_runs_by_recording_key` (alignment example)
  - `lyric_edit_files_are_pinned` (schemas)
  - `a_timing_is_named_by_the_words_and_their_times_not_the_marks` (lyrics)
  - `clean_cache_forgets_every_cache_in_both_places` (`store::dirs`)
  - `a_word_set_by_hand_stays_and_its_neighbours_fit_around_it` (lyrics)
  - `a_word_not_to_be_sung_gets_no_bubble_and_no_score`,
    `a_word_s_pitch_set_by_hand_is_its_notes` (`core::singing`)
  - `a_word_not_sung_turns_the_voice_up_smoothly` (`core::voice_curve`)
  - `the_voice_rises_over_a_word_not_to_be_sung` (mixer)
  - `a_word_moved_and_made_longer_is_set_by_hand_and_its_neighbours_make_room`,
    `a_word_s_pitch_is_set_and_cleared`,
    `lyrics_put_back_select_the_word_they_change` (`core::lyric_edit`)
- **K27.** Edit Mode, in Karaoke mode: `E` (shift and `e`; `home` too,
  where the keyboard has one) turns it on, the song playing on or paused
  as it was (`space` pauses it; a pause there goes on at once, there and
  after it, no count-in: K5c); `E`, `home`, `esc` or Done turn it off,
  the song again as it was; with edits not
  saved it asks first (Save, Discard, Keep editing; `enter` Saves). On, a
  fog lies over the backdrop, a band of felt along the top holds Inspect,
  the song's versions (a list: below) and what the draft is (undo, redo,
  Revert, Save, Done) and, while the song is the one loaded, where the
  playhead is: its time to the tenth and its bar (`1:03.1 · bar 34`; the
  time alone without bars; in a window under 560 points wide it stands in
  the place of what the draft is), and under it the voice stem's waveform
  with its melody and its words scrolls with the song; both slide in from
  the top and out again. A ruler lies along the top of the waveform, in
  Edit Mode and in Inspect alike, by the same time map: the bars' numbers
  (the song's rhythm analysis, counted from 1, a tick at each bar's start)
  and the times (`m:ss`, `m:ss.s` zoomed far in), as many as keep apart at
  the zoom and the width: every 1, 2, 4, 8 … bars and every tenth of a
  second up to every ten minutes, small ticks between; a time that would
  meet a bar's number gives way to it. With the tempo off, or the song not
  analysed yet, times only: no bar is made up. Next
  and the score do not show. A press on a word's bubble selects it (ringed
  in the accent) and holds it: its middle dragged across moves it in time,
  up or down moves its whole pitch by whole semitones; an end dragged
  across (the arrows across showing over it) makes it shorter or longer,
  up or down that end's pitch onto a semitone, the other as it was, a
  slide (with no pitch scale on the lane, up and down does nothing, across
  still moves it); while held, the game's notes follow it, the scoring
  kept, starting over once it is let go of; a drag goes the way it first went,
  a tremble of a few points is no drag, and let go of it is one step. A
  second click soon after writes the word in a field over its bubble, a
  double click on the line sung or the next under the lane writes that
  line; the field takes every key but enter (kept) and `esc` (left as it
  was); a press elsewhere keeps it. `del` or `backspace` takes the word
  selected out. The bubbles and the lines are one copy of the lyrics: an
  edit shows in both at once and is sung and scored at once, a draft until
  Save writes it (saved, never realigned; what it shows stays as it is).
  Audit, nothing unsaved, marks the song verified (an unchanged song too);
  it is refused, and said, while a sung word is not timed (no times, or
  none of any length: time it, or mark it not to be sung). The band's main
  button says what it does: Save, Audit, or Audited (nothing to do). A
  change saved after an audit is saved, not audited, the audit kept. A
  save that fails is said, with where a copy of it was left, and its draft
  kept, unsaved, to save again (never let go of). Nothing reads such a copy
  back: to recover one by hand, close the player and copy the song's
  `lyric-edits.unsaved.<secs>.txt` over its `lyric-edits.txt` (each copy
  is a whole record, in the same format; the song's folder is
  `songs/ab/cd/<key>` in the data folder). A Save that brings back the lines
  last audited is audited again, as the record has it.
  The band's versions button says what the song shows (the draft named by what it came from, "Aligner v45" and "· edited" once changed by hand; or a take
  and "read only") and opens the list every value opens (`↑` `↓`,
  `enter`, `esc`, a click): the draft first, then every take the song has
  (Audited, Saved, Aligner vN, Original), the one shown marked, said while
  they are read. A take chosen shows in the draft's place, read only;
  the draft chosen shows it again. While a take shows, Use this stands in
  the place of undo, redo, Revert and Save, and makes it the draft: one step undo takes back, not saved until Save keeps it as
  the song's timing. The button waits while a word or a label is held, a
  text written or a question asked (the list closes). Settings holds no
  version of a song: only which aligners run (Settings → Lyrics aligners).
  Queue preprocessing runs the engines checked in Settings and saves the
  spectrogram and speech tracks independently. Inspect only reads saved
  tracks. Revert asks first (of
  a song with a record, saying its audit, where it holds one, and any labels are set aside too), then forgets every
  edit of the song, its record set aside: at once the song as the player
  detected it (its timing as kept in its folder, apart from the edits,
  which never touch it; nothing is timed for it) takes the draft's place,
  a step undo takes back, Edit Mode and Inspect (its zoom and its view)
  staying as they were. Nothing is looked up nor timed for it (the record
  set aside is all that is written; the queue's facts take the song as
  detected), and an answer of a look-up from before it is dropped. Where
  that write fails, the song is as it was before (its edits as answered),
  Edit Mode told so (what it had saved, the lyrics and the labels; its
  draft the song as detected, to save or undo), and a save that had failed
  or was not yet kept before Revert is the song's draft to save again
  (what the record holds then is what was answered last; one kept while
  Revert waited is what the record holds), and a Revert over another still
  waiting puts back what was before the first (or, where that one landed
  meanwhile, what it left). Every write has its
  number, Revert's too: an answer lands only its own write (a save's
  failure after a Revert took its place is no failed Revert, and so on).
  The timing detected is read again as Revert is asked (one kept since
  Edit Mode came on is used; an older read answering late is dropped, and
  what was read before is not used meanwhile), in a version this player
  reads, and only of the song's text as found now (kept, or the file's
  own beside it or in its tags).
  Where none can be read, Revert falls back: the words as found take the
  draft's place, the record is set aside and the song looked up again,
  its words timed again, said; the look-up's answer comes at once and the
  timing's or hearing's after it, wanted or not, and the first answer not
  confirmed by hand lands it (none found or a failure too). Nothing begun for
  the song before its edits are written or forgotten (a look-up, a timing,
  a hearing) settles it or answers for it afterwards: the worker reads the
  song's count of writes as the work is taken and fences what comes of it
  under the same lock. `enter` (and Next's other keys) starts no song in
  Edit Mode, asked or not; `N` and `P` wait for it to be left, a question
  open or not; undo and redo with a question open only call it off. Left
  any other way (the song gone on to another, Karaoke mode left round its
  keys), its edits not saved are saved and said. A run Edit Mode was on in
  is not sung whole (no medal, no best) however its scoring starts over
  (notes made anew, a seek back); only a new run forgets it.
  - `shift_e_turns_edit_mode_on_and_off_and_leaves_the_song_playing`,
    `a_word_is_moved_made_longer_and_its_pitch_set_by_dragging`,
    `words_are_selected_taken_out_and_written_and_lines_written`,
    `save_keeps_the_whole_draft_even_if_a_stale_timing_arrives`,
    `confirm_without_changes_freezes_the_displayed_timing`,
    `a_failed_save_keeps_the_draft_to_save_again`,
    `a_save_back_to_the_audited_lines_is_audited_again`,
    `a_failed_audit_is_offered_again`,
    `the_versions_list_shows_the_draft_or_a_take_read_only`,
    `use_this_makes_the_take_shown_the_draft_in_one_step_kept_by_save`,
    `the_versions_list_waits_while_anything_is_held_written_or_asked`,
    `leaving_with_edits_not_saved_asks_save_discard_or_keep_editing`,
    `edit_mode_keeps_the_keys_that_would_start_or_change_the_song`,
    `a_run_edit_mode_was_on_in_is_not_sung_whole`,
    `a_drag_moves_the_notes_without_starting_the_scoring_over`,
    `a_word_without_a_pitch_scale_still_moves_in_time`,
    `undo_and_redo_put_the_draft_back_a_gesture_at_a_time`,
    `revert_asks_then_shows_the_song_as_detected_in_edit_mode`,
    `revert_without_the_song_as_detected_times_the_words_as_found_again`,
    `a_failed_revert_tells_edit_mode_nothing_was_written`,
    `revert_reads_the_song_as_detected_again_as_it_is_asked`,
    `a_revert_by_answer_lands_on_none_found_and_on_a_failure`,
    `a_revert_over_a_save_not_yet_kept_puts_it_back_where_it_fails`,
    `a_second_revert_failing_puts_back_what_was_before_it`,
    `a_save_kept_while_a_revert_waits_is_what_a_failed_revert_puts_back`,
    `write_answers_land_only_their_own_write`,
    `edit_mode_left_another_way_saves_its_edits`,
    `the_view_counts_words_as_the_stage_does` (`core::karaoke::edit`)
  - `an_audit_needs_every_sung_word_timed`,
    `a_save_after_an_audit_keeps_the_audit` (`work::lyrics::edits`)
  - `a_word_is_timed_by_one_rule` (lyrics)
  - `a_press_takes_a_bubble_s_end_or_middle_or_a_line`,
    `a_short_bubble_keeps_a_middle` (`gui::stage::edit`)
  - `the_strip_stays_over_the_lane_and_goes_out_whole`
    (`gui::screens::karaoke::edit`)
  - `a_word_written_in_edit_mode_is_undone_and_redone` (undo)
- **K27b.** What the speech recogniser heard changes a song's lines in two
  ways: a line put in where it was heard sung (a repeat its text leaves
  out), and a stretch where words were heard that no line has (what was
  heard kept as a hint, never lyrics). Lines put in as the timing put them
  in are no edit (the lyrics as found, not "edited by hand"); edits begun
  before that timing came take it with them, their words unedited since.
  One is taken out as any line (its text written as nothing), an edit even
  where what is left is the text as found (timed as found, it would be put
  back in). The edits keep the others as lines of the text and no mark
  (edited, the song is timed as the edits say). In karaoke a line put in
  is sung as any and a stretch of words missing shows nothing.
  - `lines_put_in_and_marks_of_words_missing_are_written_and_read_back`,
    `a_line_put_in_is_kept_as_any_other_and_a_mark_of_words_missing_not`
    (lyrics)
  - `the_timing_that_puts_a_line_in_is_taken_by_edits_begun_before`
    (`core::lyric_edit`)
  - `karaoke_sings_a_line_put_in_as_any_and_shows_nothing_of_words_missing`
    (karaoke)
- **K27c.** Inspect, in Edit Mode: its button on the band (Inspect, then
  Close inspector) opens comparison rows under the waveform, read only
  (nothing of it changes the draft or writes): the voice's spectrogram,
  the times the text found gives, the raw path of the take shown, each
  aligner's take, the recogniser's letters, windows and phrases (each
  window's or phrase's whole text in its tip), and what was last saved by
  hand (Audited, or Saved). The vocal tracks are read once it opens (a
  read overtaken by a newer one, or another song's, is dropped; none
  read, it says so). The pill lane, the waveform, every row and the label
  lane lie on one time map, the song's own lane as Karaoke mode lays it
  (the same code), zoomed: at 1× following the playhead, every pill is
  where it is in Karaoke mode, as big, and goes by as fast (faster through
  a dense passage); zoomed, the lane is that map as many times as wide
  about the time held at the playhead. A word's pill lies over its marks
  in the rows, the spectrogram and the waveform, which stretch where the
  lane runs faster. The lane runs as the song's script does, and the
  waveform, the spectrogram, the rows and their text with it (a
  right-to-left song's right to left). A word the aligner left out shows
  as a guide laid after the song's words, over the lane they made: it
  moves none of them. With Inspect closed the waveform and the labels'
  palette fit over the lane's glass (in a window tall enough) and the
  lane does not move, the labels' band under the words stopping over
  the lines' felt. Open, the whole lane moves down under Inspect's
  panels, the same lane (no pill resized, nothing laid again, the time
  map as it was), its labels' band stopping over the progress bar; the
  line sung and the next are not shown until it closes; Inspect's rows
  take no more room than leaves the lane over the progress bar (at 500
  points high the lane reaches onto the bar).
  Under a pill its text made longer than the word is sung, a thin rail
  shows the sung time (in Edit Mode only). The panel keeps room for its
  rows whatever is in them: the lane under it keeps its place as rows
  come and go. While a pill is held (a word's or a label's, moved, made
  longer or shorter, or a label carried from the palette over the pill
  box), two dotted guides lie at its start
  and its end down the waveform and every row, by the one time map, until
  it is let go of. On the
  pill lane, the waveform and the rows: the wheel zooms (one scale for
  all, bounded); a right-click on a word or a label listens to it while
  paused (its excerpt, the take shown, at its levels: its stems where kept
  or separated, else the whole mix; `shift` held, the voice alone, as
  Solo vocals plays it, the mix where the song has no voice stem) and
  seeks to it while playing (`shift` or not: the voice alone is heard
  only while paused or stopped); a
  right-click off every word jumps there (only on the song loaded,
  following again); a right-drag pans the view (the time under the
  pointer stays under it). A left-drag on the waveform, the spectrogram
  or any row marks a stretch: a band of the accent across all of them at
  once, on the one time map, kept until `esc` (Edit Mode staying on; one
  pressed while it is drawn ends it for the rest of that drag), a click
  off it or a new mark (zoom and pan keep it); its edges (the arrows
  across showing over them) drag it longer or shorter, kept as far from
  the pointer as pressed, as a pill's; drawn or dragged, it goes by the
  time map as drawn now (the song playing on, the wheel zooming). A new
  mark let go of is heard, and a
  click inside it hears it again (`shift` held: the voice alone), as a
  right-click hears a word (playing, a seek to its start instead). A
  click on a word of the Raw CTC row or an aligner's marks that word's
  stretch as that row timed it (not the draft), and hears it. Pressed
  inside (the open hand, shown only while it can be carried: the draft
  shown and timed) and dragged down onto the pill lane, the word it
  would place shows there exactly over the stretch, the pills it
  overlaps trimmed back to its edges (one covered whole a guide), the
  mark's own edges down the rows where a held pill's guides lie, the
  game's notes following
  without the scoring starting over; let go of there it is placed and
  written at once in the word's field (as a double click writes a word),
  its text selected: the word clicked, else the word of the take shown's
  aligner overlapping the stretch most, else a word left out whose guide
  lies there, else none. A word of the draft the stretch overlaps of the
  same text (case and the punctuation round it aside) is moved there,
  never doubled (shown so while carried), as is a word left out of it
  whose guide lies there; any other text is a new word in the line whose
  span holds the stretch's middle (between two lines, the nearer),
  between its neighbours by time. `enter` places what was written by
  that rule (the text changed, the outcome follows it), the drop and its
  text one step; `esc`, or kept with no text, takes it away, the draft
  exactly as before (the mark kept). Let go of anywhere else, nothing is
  placed and the mark stays. While a take shows in the draft's place,
  marking and hearing work and nothing is dropped; with the Tracks menu
  open a press only closes it. `z` the game's zoom again, `.` the playhead
  followed again, each leaving the other as it is. Solo vocals plays the
  voice alone (Restore mix, or closing Inspect, gives the mix back;
  refused, and said why, where the mixer or the song keeps the voice from
  playing alone). The Tracks menu checks the rows shown (`esc` closes it
  first, and the keys that would change the draft do nothing while it is
  open); on a window too short for every row, Next rows pages round them.
  A take chosen in the band's versions list shows in the draft's place,
  read only (no edit, save or undo), the draft chosen again exactly as it
  was.
  - `inspector_is_read_only_and_rejects_stale_voice_results`,
    `vocal_tracks_arriving_during_a_drag_show_at_once`,
    `inspector_audit_stays_fixed_during_a_drag`,
    `right_click_follows_transport_and_the_visible_take`,
    `audition_stops_on_take_or_interval_change_but_follows_gain`,
    `audition_plays_the_whole_mix_without_stems`,
    `empty_click_keeps_the_view_when_the_edited_song_is_not_seekable`,
    `inspector_zoom_is_continuous_bounded_and_shared_across_takes`,
    `editor_zoom_reset_and_follow_are_independent`,
    `inspector_restores_the_mix_and_discards_preview_evidence`,
    `inspector_tracks_take_escape_before_editor_shortcuts`,
    `next_rows_pages_round_the_rows_shown`,
    `comparing_is_read_only_and_returns_to_the_exact_draft`
    (`core::karaoke::edit`)
  - `a_stretch_s_edges_inside_and_marks_are_found_in_time`,
    `a_stretch_is_marked_drawn_resized_heard_and_cleared`,
    `a_stretch_carried_onto_the_lane_places_a_word_written_at_once`,
    `a_stretch_let_go_of_off_the_lane_places_nothing`,
    `a_take_shown_takes_no_drop`,
    `a_word_dropped_and_left_another_way_is_kept`,
    `esc_while_drawing_sticks_for_the_rest_of_the_drag`,
    `a_word_of_the_same_text_is_moved_not_doubled`
    (`core::karaoke::edit::stretch`)
  - `a_word_placed_joins_the_line_that_holds_it_between_its_neighbours`,
    `the_words_it_overlaps_are_trimmed_back_to_its_edges`,
    `a_word_of_the_same_text_is_moved_and_another_put_in`,
    `a_word_left_out_is_placed_itself`,
    `the_text_is_the_word_clicked_else_the_take_s_else_a_guide_s`
    (`core::lyric_edit::place`)
  - `editor_right_click_seeks_only_the_loaded_song` (karaoke)
  - `an_edit_pan_follows_the_pointer_and_a_click_listens`,
    `a_stretch_is_drawn_resized_carried_and_clicked_by_the_lanes_as_drawn_now`
    (`gui::pointer`)
  - `a_press_takes_a_stretch_s_edge_its_inside_or_an_aligner_s_word`
    (`gui::screens::karaoke::edit::stretch`)
  - `wheel_targets_only_the_waveform_and_rows`,
    `transcript_boxes_clip_at_the_viewport_and_hover_shows_the_whole_clip`,
    `the_first_view_after_opening_shows_the_rows`
    (`gui::screens::karaoke::edit::inspect`)
  - `edit_mode_lays_and_plays_karaoke_mode_s_pills_exactly`,
    `a_guide_for_a_word_left_out_moves_no_pill`,
    `zoomed_the_pills_waveform_and_rows_share_the_one_time_map`,
    `a_right_to_left_song_s_waveform_and_rows_run_as_its_pills`,
    `inspect_moves_the_lane_down_and_hides_the_lines`,
    `inspect_s_lane_fits_over_the_progress_bar`,
    `the_timing_rail_shows_only_in_edit_mode` (`gui::stage::words`)
  - `an_axis_zooms_the_song_s_lane_about_the_time_held` (`gui::stage::axis`)
  - `a_warped_grid_stretches_where_the_lane_runs_faster` (`gui::lanes::paint`)
  - `a_mark_runs_the_way_its_lane_does` (`gui::lanes::inspect`)
  - `a_word_on_a_mapped_lane_is_as_wide_as_the_lane_goes` (`view::lanes`)
  - `no_label_crosses_onto_the_felt_under_the_glass`
    (`gui::stage::edit::labels`)
  - `a_press_takes_a_bubble_s_end_or_middle_or_a_line` (`gui::stage::edit`)
  - `the_tracks_keep_the_frame_clock_and_part_repeated_letters`
    (`work::lyrics::tracks`)
- **K27d.** Labels in the pill box, in a band of rows under the words on
  the words' own time map (so a label's edges are set against the pills'
  by eye): what else is heard over a stretch of the song (a breath,
  backing vocals, extra singing, a vocalise, speech, a shout or a laugh,
  two lead voices, a heavy effect, something unclear, an instrument like
  a voice), for the dataset the audits make. Each is a pill in its kind's
  colour with its kind's name. The labels' palette lies just over the pill
  box, a chip of each kind; a label comes to be only by a chip picked up
  there and dragged onto the pill box (a stretch marked over Inspect,
  K27c, dropped there places a word, never a label). Picked up, the pill box's glass is
  stitched in the accent (it takes the drop); over it the label lies
  where it would land, in the row it would take, laid as the others are,
  as long as the chip is wide at the zoom there and held where it was
  picked up, its dotted guides down Inspect as for a label held; off it a
  faded chip of its kind follows the pointer, which shows nothing takes
  it there. Let go of over the pill box, that label is placed (never
  before the song's start: moved later whole); anywhere else, none. A
  press on the labels' band off every label does what a press on the
  glass off every word does: nothing. A label is taken as a word's pill
  is, anywhere on it as drawn and a little round it (the nearest where
  two are near): by an edge (the arrows across) it is made longer or
  shorter, by its body (the hand) it moves, each by as far as the pointer
  goes from the press (never before the song's start), and it is selected
  (ringed in the accent; one thing is selected at a time, a word or a
  label: `delete` takes it out). A right-click on a label hears its
  stretch (`shift` held: the voice alone; while playing, a seek there), as
  on a word. While a take is shown in the draft's place the labels show
  but take no press. While a label is held, as while a word is, nothing
  else is done (`delete` and a right-click wait for it to be let go of).
  Labels may overlap, of any kind. As the song is opened each label gets
  its row once (in the order they start, the first row where it overlaps
  none before it) and keeps it for the session, in memory only (nothing of
  rows is written). Only a label moved by its body, or one newly dropped,
  looks for a row: the lowest free for it under every other label it
  overlaps, never above one (the top row once clear); one made longer or
  shorter keeps its row while it fits there; moving or stretching a label
  never moves another. Undo and redo put the rows back as they were. The
  words' lanes and every pill on them are Karaoke mode's; in Edit Mode the
  glass reaches down into the room under it (as far with Inspect open as
  closed: opening it only moves the box), never onto the felt there (the
  lyric lines', with Inspect open the progress bar's ring) nor the air
  over it, and the label rows lie there under the words, set apart by a
  groove. Every row is a palette chip high, its name at the chip's size,
  however many there are; two show (one in a window under about 720
  points high; in the smallest windows, with room for no whole row, none
  shows and no chip lands), and past them the rows scroll (the wheel over them, a row
  a step; a slim bar at their right says where), cut clean over the
  glass's stitching, the label held or carried, or the row of the one last
  let go of, kept in view until scrolled (the scroll starting where they
  show then). A chip is picked up only while a label can be placed (the
  labels known, the draft shown); it lands by the lane as it is drawn at
  the moment (moving as the song plays, zooms, Inspect opens; what the
  frame shows is told the core as it changes, never as the user's input:
  no preview ended, no gesture joined), let go of the core places what it
  was last told it carries, or nothing, a chip too
  short at the zoom there as long as a label may be at least. Labels are written in the order they
  start: the order placed is the editing's alone (no edit: placed in
  another order, the same labels are saved). Each change is a step of the
  song's history among its words' (undo and redo as for them); a drag is
  one once let go of. Nothing changes them while a take is shown in the
  draft's place (`delete` included), or while what the record holds is
  not known (not read yet, or it cannot be read: a save then keeps the
  record's). Save and Audit write them with the lyrics (labels only
  changed, Save still saves); a write lands only once that very write is
  kept (the answers to an earlier save of the same words leave a later
  one in flight), and one that fails leaves them not saved, kept with the
  failed write (Save writes them again, leaving asks). A save that takes
  the place of one still waiting to be written carries its labels.
  Discard puts them back as saved; Revert leaves none. Edit Mode on again
  takes them from a write still in flight or failed (none after Revert),
  never from a read of the record that write overtook; an undo before the
  read puts its labels in place, kept over what the read brings.
  - `labels_are_placed_moved_resized_and_taken_out_a_step_each`,
    `labels_save_with_the_lyrics_and_come_back`,
    `labels_not_read_are_left_as_the_record_has_them`,
    `delete_and_listen_wait_while_a_label_is_held`,
    `the_order_placed_is_not_unsaved`,
    `a_label_drag_goes_by_the_pointer_s_move_and_stops_at_the_start`,
    `a_failed_save_of_labels_keeps_them_to_save_again`,
    `labels_known_before_the_read_outlast_it`,
    `an_earlier_write_s_answer_does_not_land_a_later_one`,
    `a_kind_dropped_from_the_palette_places_a_label_there`,
    `rows_are_given_once_and_only_the_label_moved_looks_for_another`,
    `the_rows_scroll_and_keep_the_label_let_go_of`,
    `carrying_is_let_go_of_whatever_the_gates`,
    `the_span_held_follows_the_pill_held`
    (`core::karaoke::edit`)
  - `a_save_in_place_of_one_waiting_carries_its_labels`,
    `a_songs_writes_are_counted_only_while_work_for_it_is_in_flight`,
    `words_owed_to_a_write_are_timed_whatever_is_wanted`
    (`work::lyrics::worker`),
    `a_revert_while_its_song_is_looked_up_drops_what_the_look_up_found`,
    `a_revert_without_the_timing_detected_is_always_answered`,
    `a_revert_while_its_song_is_heard_takes_the_hearing`,
    `the_song_as_detected_is_of_its_text_as_found_now`
    (`work::lyrics`)
  - `the_song_s_labels_lie_wherever_they_fit`,
    `a_label_looking_for_a_row_lies_under_every_one_it_overlaps`,
    `labels_relaid_keep_their_rows`,
    `labels_read_lie_by_start_and_save_in_start_order`,
    `a_read_fills_only_what_is_not_known`,
    `a_stretch_lands_in_order_after_the_start` (`core::karaoke::edit::labels`)
  - `labels_are_kept_with_the_lyrics_and_read_back` (`work::lyrics::edits`)
  - `the_lane_stays_under_the_panels_as_rows_and_labels_come`,
    `guides_follow_the_pill_held` (`gui::screens::karaoke::edit::inspect`)
  - `a_press_anywhere_on_a_label_takes_it_in_crowded_rows`,
    `between_two_rows_the_nearer_label_is_taken`,
    `no_label_crosses_onto_the_felt_under_the_glass`,
    `a_short_window_shows_one_row`,
    `with_room_for_no_row_none_shows`
    (`gui::stage::edit::labels`), `the_label_band_takes_labels_not_words`
    (`gui::stage::edit`)
  - `labels_are_held_and_kinds_carried_by_the_one_time_map`
    (`gui::pointer`)
- **Story Mode** in Settings → Karaoke defaults to on. Switching it off
  cancels queued story work and hides the story, picture and 3D icons.
  The game keeps its notes and scoring over the blurred cover. Switching
  it back on resumes preparation using saved results.
  - `story_mode_cancels_the_queue_without_disabling_the_game_or_losing_facts`
- **Lyrics aligners** in Settings: a row each installed aligner, off, run
  on new songs, or the default (its timing shown; saved audits come
  first), stepped with the keys or a click on a segment like any row. One
  always runs, the default: it is neither turned off nor made only run
  before another is made the default. A row each, by version, as the
  player has them installed.
  - `the_aligners_are_rows_stepped_like_any` (`view::settings`)
- **K28.** The game's theme is a row of the settings (Karaoke theme: its
  value the theme set, a click or `enter` opening the list of every
  theme under it as the device list opens, the one set marked; while it
  is open the keys are the list's: a click on one, or `↑` `↓` and
  `enter`, chooses it and closes the list, `esc` closes it choosing
  nothing; closed, `←` `→` step it either way round;
  saved at once as `karaoke_theme`, a name a theme had before read as
  it: a saved `"spooky"` is Halloween). Classic, the default, is a
  karaoke night: its spotlights sweeping over the backdrop, three disco
  balls coming down at the top, one at most in front of the top words
  and the others behind the lane (their mirrors throwing thin rays out
  from their surface and spots across the screen), a gospel choir, a sad
  trombone, a cash register and a game show's MC; Halloween its
  Halloween; Winter its Christmas: snow falling over the backdrop and
  frost creeping in at its corners as the song goes, a cold fire and the
  line sung frosted in its place, Christmas lights, glass ornaments and
  snowflakes for coins, angels coming down, a diploma with a red medal trimmed
  with holly and snow, sleigh bells, a celesta, carolers and a jolly deep
  voice; Spring its spring: petals and pollen drifting over the backdrop,
  its highlights blooming, butterflies fluttering across
  (solid wings beating, behind the lane; only the first may be in front,
  flying a high band over the lane's top words), buds opening as the
  bulbs are lit, eggs and blossoms for coins, a diploma wreathed in
  flowers, birdsong, wind chimes and a harp;
  Summer a beach party: its shader grading the backdrop orange-teal,
  the sun flaring in its top right corner (brighter on a bar's first beat)
  and the heat shimmering along its bottom, beach balls bouncing in at the
  top (each bounce lower, squashing as they land, spinning as they roll,
  the sun's light coming off their surface; the one that may be in front
  bouncing high over the top words), seashells and starfish for
  coins, rings of neon tube pink and teal in turn with a tube along the row
  lit as the chase runs, a sunset's fire, a sun stamped on the medal and
  palm leaves on the diploma's corners, a ukulele, shells and a marimba,
  steel pans, ice in a glass, a doo-wop "ooh" and a beach radio's host;
  Fall autumn: leaves drifting down through a low sun's haze, crows
  crossing at the top, acorns, chestnuts and golden leaves for coins,
  amber lanterns, a diploma stitched in copper with a wreath of leaves,
  wood, a kalimba, a handbell, a hummed chord and a warm radio DJ.
  Everything that has a
  colour, a look or a sound reads the theme in force now, so a change is
  the next frame's, mid-song too: the tiers' colours and the count-in's
  accent, how the effects are dressed (the fire's colours, the bulbs, the
  coins, what comes down at the top (only how it looks: where its
  figures are drawn is one rule for every theme): the shaders' theme uniform, apart
  from the effects' looks, which no theme changes), what the theme holds
  throughout (Halloween's fog), an effect it draws in another's place, as
  strong as that one would be (Winter's frost for the fire on the line
  sung), its own shader drawn into the backdrop before its look reads it,
  where it has one (Classic's spotlights, Winter's snow, Summer's sun, Fall's leaves;
  in the mode, never on the Shader tab), the backdrop's grade. Its jingles and instruments (its events' jingles,
  its swaps) are put on the synth's slots beside the old theme's, which
  ring on: no new synth, nothing allocated on the mixer thread; the
  conductor plays the new theme's from then on,
  so what rings rings on in the voice it started in without a click, a
  note held is let go of with its key, and what is planned plays in the
  new theme. The menus wear the theme in force too (every
  screen in iced's widgets, the setup screen in the theme the settings
  name): its felt and clay, its inks and threads (Halloween's purple-black
  felt and pumpkin clay), the Transition and Karaoke tabs' lanes painted
  afresh in it (their grounds, words, cursor and playhead); every theme's
  inks stay legible on its felts.
  - `the_karaoke_theme_is_chosen_from_a_list_and_saved`
  - `the_menus_wear_the_theme_in_force` (gui), `the_lanes_wear_the_theme_in_force`
    (gui), `the_canvases_repaint_when_the_theme_changes` (gui),
    `every_themes_menus_are_legible` (`theme`)
  - `a_theme_saved_under_its_old_name_reads_as_it` (`config`)
  - `a_theme_changed_mid_song_is_the_next_frame_s`
  - `a_theme_s_dress_reaches_the_lyric_treatment` (fx_looks)
  - `a_scene_is_graded_by_the_theme_of_its_frame` (`gui::backdrop`)
  - `the_theme_s_shader_is_drawn_in_the_mode_not_on_the_shader_tab`
    (`gui::backdrop`)
  - `the_backdrop_draws_the_plain_ground_on_the_gpu_until_a_scene_is_drawn`
    (`gui::backdrop`)
  - `every_theme_s_shader_is_its_reference` (`gui::shader_check`)
  - `a_flight_comes_every_while_at_the_top_and_at_once_after_a_seek`,
    `each_flight_comes_down_as_its_own_burst`,
    `every_flight_s_figures_fit_and_its_bursts_agree`,
    `a_flight_is_laid_behind_the_stage_and_in_front_figure_by_figure`,
    `at_most_a_third_of_the_figures_are_in_front_and_each_keeps_its_layer`,
    `flights_of_a_time_sought_away_from_count_no_more`,
    `what_a_flight_draws_over_the_stage_stays_under_the_cap`,
    `a_lifting_motion_moves_its_figures_when_lifted`
    (`gui::fx::flight`)
  - `a_ball_in_front_lifts_out_of_a_word_s_way_and_never_covers_it`,
    `the_lift_starts_a_lead_ahead`,
    `a_figure_that_would_stay_over_a_word_goes_behind_one_crossing_stays`,
    `a_figure_found_over_a_word_it_did_not_see_coming_goes_behind`,
    `a_quad_of_a_flight_is_thrown_light_all_its_life_or_never`,
    `deciding_a_flight_over_a_dense_song_takes_under_two_milliseconds`,
    `laid_out_anew_a_lifted_ball_finds_its_way_again`
    (`gui::fx::flight::clear`)
  - `no_two_disco_balls_ever_meet_over_a_whole_song`,
    `a_layer_holds_a_ball_for_each_stretch_of_the_screen`,
    `a_flight_keeps_all_its_balls_where_there_is_room_and_leaves_out_the_rest`,
    `placing_over_a_full_screen_stays_within_a_frame`,
    `a_nudge_back_loses_no_ball_and_a_seek_forgets`
    (`gui::fx::flight::apart`)
  - `a_figure_fades_from_its_moment_and_others_never` (`gui::particles::fade`)
  - `the_disco_balls_keep_off_the_words_all_song`,
    `every_flight_crosses_the_words_only_briefly` (flights_clear)
  - `the_balls_come_down_spin_and_go_up_again`,
    `the_ball_that_may_be_in_front_hangs_inside_the_others_time`,
    `the_rays_leave_the_surface_and_turn_and_the_spots_spread`
    (`gui::fx::disco`)
  - `winter_is_its_own` (`theme`)
  - `a_theme_draws_its_effect_in_another_s_place` (`gui::fx::board`)
  - `the_snow_is_soft_light_and_the_frost_lies_in_the_corners`,
    `the_frost_creeps_in_as_the_song_goes`, `the_flakes_fall`
    (`gui::backdrop::snow`)
  - `winter_s_lights_are_each_their_own_colour_on_a_wire` (`gui::fx::bulbs`)
  - `the_ornaments_move_as_the_coins_and_some_are_snowflakes`
    (`gui::fx::ornaments`), `every_dress_is_its_own_line`,
    `every_theme_s_coins_are_a_dress_of_the_table` (`gui::particles`),
    `every_shape_is_the_line_of_its_code` (`gui::fx::bulbs`)
  - `winter_s_diploma_is_gold_wax_in_holly_and_snow`
    (`gui::stage::result::trim`)
  - `spring_is_its_own` (`theme`)
  - `the_picture_is_bare_between_the_petals`, `the_petals_drift_slowly`,
    `the_highlights_bloom_and_the_motes_kick` (`gui::backdrop::petals`)
  - `the_butterflies_flutter_across_wandering`,
    `the_butterfly_that_may_be_in_front_flies_high_inside_the_others_time`,
    `each_butterfly_is_a_figure_with_its_pollen`, `pollen_falls_off_them`
    (`gui::fx::butterflies`)
  - `the_coins_are_eggs_and_blossoms` (`gui::fx::eggs`)
  - `a_bud_opens_when_lit` (`gui::fx::buds`),
    `they_are_dressed_as_the_theme_has_them` (`gui::fx::bulbs`)
  - `spring_s_diploma_is_wreathed_in_flowers` (`gui::stage::result::trim`)
  - `summer_is_its_own` (`theme`)
  - `the_sun_flares_in_the_top_right_corner`,
    `the_corners_are_teal_above_and_warm_low_down`,
    `the_heat_shimmers_along_the_bottom`,
    `a_bar_s_first_beat_brightens_the_sun` (`gui::backdrop::summer`)
  - `the_balls_bounce_lower_each_time_and_roll_across`,
    `the_ball_that_may_be_in_front_bounces_high_over_the_top_words`,
    `a_ball_squashes_as_it_lands`, `landing_kicks_up_sparkles`
    (`gui::fx::beach`)
  - `the_coins_are_shells_and_starfish_where_the_coins_would_be`
    (`gui::fx::shells`)
  - `a_neon_ring_is_lit_pink_and_teal_in_turn` (`gui::fx::neon`)
  - `a_summer_diploma_has_a_sun_and_palms_on_its_corners`
    (`gui::stage::result::trim`)
  - `fall_is_its_own` (`theme`)
  - `the_leaves_drift_down_and_tumble`, `a_warm_haze_glows_round_the_low_sun`,
    `leaves_are_scattered_over_the_screen` (`gui::backdrop::leaves`)
  - `the_crows_cross_the_screen_one_way`, `the_wings_flap_then_glide`
    (`gui::fx::crows`)
  - `the_harvest_moves_as_the_coins_a_third_of_each` (`gui::fx::harvest`)
  - `a_lantern_glows_amber_round_its_candle` (`gui::fx::lanterns`)
  - `a_wreath_of_leaves_rings_the_seal_open_at_the_top`,
    `fall_s_diploma_is_copper_with_a_leaf_wreath` (`gui::stage::result::trim`)
  - `a_theme_switched_as_it_sounds_plays_its_patches_and_allocates_nothing`
    (conductor)
- **K29.** Where the GPU has the story's models and the scenes' depth
  model, every song of the queue (and the song playing) gets
  its story made in the background as a step of its preparation, like
  its analysis and its lyrics, wherever the player is (never tied to the
  Karaoke tab or mode, which only read whether a song's story is made):
  wanted once its lyrics are settled, in the order the queue is got ready
  (from the song playing to the end, then from the start), in rounds by
  model, each turn a job of the GPU's stages (P6). A round starts once
  the queue has settled, no song asked for in two seconds (`SETTLE`: the
  songs' lyrics come one after another as the queue is got ready, and
  each model takes its turns for them all together, loaded once where a
  round begun with the first song alone would load it twice); a song
  wanted while a round is under way waits for the next (the wait needs
  no cap: a new ask comes only when the songs wanted or their lyrics
  change, so it ends once the queue's lyrics are in), but for the song
  held to play (P8): a round that did not begin with it gives way to it
  where it gives up a song no longer wanted (before each turn, between
  pictures), what it made kept, and the next round begins with it;
  another order of the queue cuts no round short. A round first
  looks at every song wanted, no model run (one whose story is made, or that
  has none for good, is told ready at once); then the language model
  plans the songs still to plan, in order, as many as their prompts would
  hold `ENCODED_AHEAD_MB` once encoded, then the image model's text
  encoder encodes their prompts (while those held are less), then the
  image model draws them (a picture of each scene), each picture kept in
  the song's folder as it lands and the scenes described last, then the
  depth model takes its scenes apart, then SHARP and InfiniSplat each
  make every scene's 3D Gaussians in a turn of their own (each scene's
  limits measured as they are made), then the limits still owed are
  measured in a turn that loads no model; the songs left wait for
  the next round, at once, so the song wanted first is made first. Each
  song is told working in each of its turns, with the step it is at (Q5,
  P2), and ready (made) only once its scenes are taken apart and every
  camera model's Gaussians and their limits are kept; its pictures are
  told to the queue as soon as they are taken apart. A camera model or
  the limits' measure that fails on a song, or is not there (setup did
  not get it), leaves it not made now, said why, tried again later (a
  model that failed is held off for the rest of its round). A song
  drawn before whose 3D is owed is not made until it is: it gets its 3D
  alone, nothing drawn again. A song no longer wanted (out of the queue, or other lyrics of it settled: the same lyrics told
  settled again, as every track change has them, change nothing) is
  given up before its turns and between its pictures, what is drawn
  kept; nothing runs while Karaoke mode holds the card (a drawing stopped
  there keeps its pictures, P6). As a song plays, its story is made ready
  for the game's backdrop from what was kept only while that backdrop
  shows (on the processor alone; at once if it is finished while the
  song plays). A plan kept is not asked again, a song made is not made
  again (told ready, and not looked at again while its lyrics stay), a
  picture kept is not drawn again (a new plan draws only what it
  changed). A plan is two plain steps, each a chat of its own with
  Gemma, thinking first, in the owner's words: the sung lines, numbered,
  split into scenes, one a verse (each scene's first line), then a
  diffusion model's prompt for each scene given its lines; each picture
  is the house style's word and Gemma's prompt, nothing else. Each
  answer's JSON is read forgivingly (fences, words around it, slips of
  its syntax), then checked: step 1 fails with no scenes, a first line
  out of range or not after the one before, or more than 16 scenes; step
  2 with not as many prompts as scenes; an answer cut off fails. A failed
  try is asked again with another seed, three tries in all, and a step
  whose tries all fail leaves the song with no story for good, said why.
  Every try's words, seed, thought and answer, and every picture's
  prompt and seed, are kept in the song's model log beside its plan. A
  scene spans from its first line's start (the first from the song's
  start) to the next one's. A song with no lyrics or no timed sung lines,
  or whose plan's tries all failed, has no story for good: the game
  refuses it (K1b). A model
  that fails, or a file not read now, leaves the song without its story
  now: told so (its step says why, "not made now"), and the round after
  a minute tries it again, twice as long each time again for the same
  lyrics up to a quarter of an hour (other lyrics, or the song made,
  start afresh); a song resting holds no other off, and a new ask
  meanwhile is taken up once the queue has settled, the rest not waited
  out.
  - `every_queued_song_is_wanted_for_its_story_once_its_lyrics_are_settled`
  - `a_round_plans_every_song_then_encodes_then_draws_then_takes_apart`,
    `a_round_plans_no_more_songs_than_it_can_draw`,
    `a_song_made_is_not_made_again`,
    `a_song_drawn_before_is_made_only_once_its_3d_is`,
    `a_camera_model_failing_leaves_the_story_not_made_now`,
    `each_scene_s_limits_are_measured_with_its_gaussians_and_again_alone`,
    `a_song_no_longer_wanted_is_given_up_between_its_pictures`,
    `without_models_or_timed_lines_there_is_no_story`,
    `a_song_is_still_wanted_with_its_very_lyrics`,
    `the_worker_takes_up_the_songs_wanted_in_order_and_their_new_lyrics`,
    `the_worker_gives_up_a_song_no_longer_wanted`,
    `a_round_gives_way_only_to_the_song_held_to_play`,
    `the_worker_gives_way_to_the_song_held_to_play`,
    `a_song_not_made_now_rests_and_holds_no_other_off`,
    `a_song_not_made_now_waits_longer_each_time_again`,
    `the_worker_takes_up_a_new_ask_while_a_song_rests`,
    `a_round_is_due_once_the_queue_has_settled`,
    `a_round_starts_once_the_queue_has_settled`,
    `a_plan_whose_tries_all_fail_is_refused_once_and_not_tried_again`
    (`work::story::worker`)
  - `two_steps_make_a_plan`, `a_failed_try_is_asked_again_with_another_seed`,
    `three_failed_tries_are_no_story`, `a_model_s_failure_is_not_the_song_s`,
    `what_is_kept_reads_back_with_its_lines`,
    `the_model_s_log_is_kept_beside_the_plan_with_its_result` (`work::story`)
  - `step_one_numbers_the_sung_lines`, `step_two_gives_each_scene_its_lines`,
    `answers_are_read_through_fences_and_junk`,
    `a_split_that_fails_a_check_is_refused`,
    `a_board_with_the_wrong_count_is_refused`, `first_lines_map_to_times`,
    `a_picture_is_the_trigger_and_the_prompt` (`core::story`)
  - `containers_nested_too_deep_are_left_out`, `slips_are_mended_and_said`
    (`core::story::repair`)
  - `a_song_s_scenes_are_taken_apart_once_and_made_ready_from_what_is_kept`
    (`work::scenes`)
  - `the_song_playing_s_story_is_held_once_it_is_finished_and_wanted`
    (`work::scenes`)
  - `the_story_held_follows_the_track_heard` (`app`)
  - `queued_songs_get_their_stories_made_in_the_background` (on the real
    models and songs of the player's data folder, under `make test`)

## Mixer

- **M1.** The file as it is is the default: every start has each strip
  at 0 dB, unmuted, nothing soloed, the player's volume at 0 dB, and
  nothing of the desk is kept between runs. The desk adds no gain until
  a fader is moved; the master never adds any above unity: its VOLUME is
  the player's own (a gain over every strip, 0 dB at most), which
  `alt+↑` `alt+↓`, and `↑` `↓` or the wheel on the master, move a dB at a
  time on every system. The system's volume is the system's.
  - `every_control_sends_its_change`
  - `the_volume_keys_step_the_players_own_volume`
  - `a_ramp_lands_on_its_frame_and_unity_solo_is_bit_exact` (output)
- **M2.** A new mixer (another device, an engine restarted) gets the faders, mutes and solos as they were set this run.
  - `the_faders_are_set_on_the_mixer_and_again_on_a_new_one`
- **M8.** The output device is opened once, as the player starts,
  shared (through the system's mixer, beside every other application), at
  the rate the system runs it at (its sound settings set it, not the
  player), and stays open until the player quits: songs at any rate, the
  preview, the stems and the game's sounds all play at it (resampled
  where theirs is another; a mono file doubled, one of more channels
  folded down to stereo), the result's sounds after the song too. Only
  another device chosen in the settings opens it again, once, the queue
  and the place carried over; a device not there at the start, or one that failed, is
  opened by the next song. One the system starts running at another rate
  (its format changed in the sound settings, Audio MIDI Setup or another
  application on macOS) fails as lost, and the next song is routed to its
  new rate, the engine asking the desk what it takes for each route.
  - `the_device_opens_once_for_songs_at_any_rate`
  - `a_preview_right_after_start_reaches_the_mixer`
  - `a_device_not_there_at_the_start_is_opened_once_it_is` (output)
  - `a_device_that_fails_is_opened_again_by_the_next_output` (output)
  - `a_device_back_at_another_rate_routes_the_next_track_there` (engine)
  - `mono_and_5_1_files_play_as_stereo` (engine)
  - `the_targets_one_rate_in_its_best_format` (output)
  - `every_input_is_offered_the_desks_one_format` (output)
  - `every_track_plays_at_the_desks_one_rate` (engine)
  - `the_result_is_heard_after_the_song`
- **M3.** A fader, mute or solo never moves playback and never clicks: it
  is a 20 ms ramp in the mixer; the preview's crossfades go on under it
  (they are its players' own faders, times the strip's).
  - `mute_and_solo_silence_strips_without_a_click` (output)
- **M4.** A fader held follows the pointer anywhere until it is let go
  of, to the point; within 5 points of 0 dB it is at exactly 0 dB (the
  detent), and a key step across 0 dB stops there; a
  double click is 0 dB (a fader moved since its press is no first click
  of one); the wheel is 1 dB a step. The taper is weighted to what is
  heard: +6 dB at the top, 0 dB at 0.80 of the travel, −6 at 0.65, −12 at
  0.50, −20 at 0.35, −30 at 0.20, −45 at 0.08, linear in dB between them
  and linear in the gain below −45 dB down to −∞ at the bottom. The keys
  step 1 dB (the page keys 6 dB), from −∞ up to −45 dB, and at −45 dB or
  below down to −∞.
  - `a_held_fader_follows_the_pointer_to_unity_exactly`,
    `the_cap_is_where_the_pointer_puts_it_with_a_detent_at_unity`
  - `a_fader_held_while_the_strips_change_is_let_go_of_on_any_release`
  - `a_press_on_the_track_brings_the_cap_and_a_double_click_is_unity`
  - `the_wheel_moves_a_fader_by_a_db_and_the_buttons_toggle`
  - `a_fader_flicked_and_taken_again_soon_is_no_double_click`
  - `keys_step_through_the_scale_to_off_and_back_and_stop_at_unity`
- **M6.** The player's stems have strips of their own beside it while its
  input has lanes; the keys and the mouse act on them as on any strip (the
  arrows through the strips drawn, the one rule deciding both), and where
  the desk is narrow the strips narrow, then the microphone's strip goes
  first, then the preview's, then the stems': every strip on a desk 944
  points wide (a window 960 wide, the old 120 columns), all but the
  microphone's on one 624 wide (640, the old 80).
  - `the_arrows_go_through_the_stems_only_while_the_player_has_them`
  - `a_stems_strip_takes_its_fader_and_its_buttons`
  - `the_stems_sit_beside_the_player_under_their_bracket`
  - `the_mixer_tab_is_a_desk` (view)
- **M5.** The meters are read once a drawn frame, by the app alone, and
  only while the tab shows; a look long after the last takes no peaks (nor
  the limiter). While something on the tab moves by itself (a meter lit,
  falling or its tick or clip lamp to go out, the LIMIT lamp, a head's
  automation playing, the microphone's strip listening) the window draws
  30 frames a second, a cap gliding too (the window's cap for the tab);
  while a fader is dragged, every refresh; otherwise it rests as on any
  tab. A strip's meter is on its
  fader's ruler, so its marks read both.
  - `the_faders_are_set_on_the_mixer_and_again_on_a_new_one`
  - `a_meter_rises_at_once_and_falls_at_its_rate`
  - `a_meter_is_lit_until_bar_tick_and_lamp_are_out`
  - `strips_are_found_by_id_and_a_stale_look_takes_no_peaks`
  - `the_tab_moves_only_while_something_on_it_does`
  - `an_idle_mixer_tab_rests`,
    `a_mixer_tab_with_something_moving_keeps_its_pace` (`gui::paint`)
- **M7.** A transition's next track plays on a second input of the player
  (its second head), on the same strips: the player's fader, its stems'
  strips, the Karaoke voice (both heads' vocals lanes) and the preview's
  duck act on both. The PLAYER strip shows the head on air (LEAD) and,
  while a mix runs or the head handed over from plays out, the other
  (NEXT), each with the gain the transition's fade puts on it, and the
  frames the next track dropped where it fell behind; they are read only.
  At the hand-over the next track's head becomes the desk's Lead, and the
  microphone's tap moves with it; the singing kept around it is timed on
  the head it was sung to.
  - `the_player_strip_shows_both_heads_during_a_mix`
  - `the_voice_and_the_mixer_tab_follow_a_transition_on_the_desk`
  - `a_preview_ducks_both_heads_of_the_song`
  - `voice_blocks_are_timed_through_their_head_around_a_hand_over`
  - `two_hand_overs_in_a_row_swap_the_heads_roles` (engine)

## Synth

- **Y1.** The Synth tab is the sixth tab, after the Mixer (`tab` goes
  round to it; the Sequencer, the Themes and the Shader tabs follow it),
  the window drawing it whole: a synth and nothing else, knowing nothing
  of themes, jingles or the game; it makes instruments. The instrument
  library down the left (one list), the instrument selected's patch in
  the middle, its name and actions across the header (the header the
  Sequencer tab's too, one flow: `core::header`), the keyboard across the
  foot. Its keys: `↑` `↓` the instruments (`pgup` `pgdn` ten at a time,
  `home` `end`), `enter` plays the instrument once (middle C), `/`
  searches them by name (`esc` clears the search), `←` `→` the
  instrument's layers, `a` to `'` the keyboard (`z` `x` an octave down
  and up), `C` a new instrument, `K` saves, `A` saves as, `E` renames,
  `U` (or `ctrl+z`) undoes the edits, `del` deletes the user's own
  instrument or sets an edited built-in one back as built, `+` adds a
  layer, `L` swaps the layer shown, `-` takes it out (Y7). None of the
  Synth, Sequencer and Themes tabs' keys hides a key bound anywhere (`N`
  skips, `R` goes to the artist, `ctrl+s` saves the queue, as on every
  tab) but `←` `→`, meant so (the layers; the grid's steps). The header's
  buttons say the keys the keymap binds.
  - `the_synth_tab_is_in_the_tab_cycle_and_its_keys_step`
  - `the_synth_tab_opens_and_a_click_loads_an_instrument`
  - `the_tabs_keys_hide_none_bound_anywhere` (`core::synth_tab`)
- **Y2.** The list is every instrument of the library: the built-in ones
  in their files' order, then the user's own; one of several layers
  ("layered"), a built-in one with the user's edit over it ("edited") and the user's own
  ("yours") each marked, one with edits not saved with the accent's dot,
  each with a ▶ that plays it once (nothing selected). A click or the
  arrows select one and load it into the editor. The search (`/`, or a
  click on its field) lists the instruments whose names hold what is
  typed, case aside, the selection on the first of them unless the one
  selected is among them; `enter` keeps it and the keys are the list's
  again, `esc` clears it. The library is read off the window's thread, at
  the start and again after each change is written, so the list never
  reads a file as it is drawn.
  - `the_synth_tab_opens_and_a_click_loads_an_instrument`
  - `the_search_lists_the_instruments_it_finds` (`core::synth_tab`)
  - `the_keyboard_plays_the_selected_instrument` (`core::synth_tab`)
- **Y3.** The patch of the layer shown is edited by its sliders, choices
  and switches, each parameter's range from the patch's tables, a value
  off the layer of its label beneath (as built; the user's own: as saved)
  in the accent; each layer is edited on its own. The edits live in
  the state's book of instruments, by name, until they are saved or
  discarded (each a step of the tab's history: Z1); the game's synth is told an edit once, the patch changed alone
  (with nothing edited nothing is sent: the game sounds as it is made,
  bit for bit); a patch moved to another engine fades its sounding voices
  out first.
  - `a_synth_slider_edits_the_patch_saved_then_set_back`
  - `every_engine_shows_whole_and_is_pressed`
  - `the_synth_is_told_a_patch_once_when_it_changes`
  - `an_instrument_is_edited_kept_and_reverted` (`core::book`)
- **Y4.** The header names the instrument (its marks beside it) and holds
  its actions, each faded where it does nothing to it: New (an instrument
  on the engine shown at its defaults), Save, Save as (the instrument
  whole, every layer, one file; the original's edits dropped as it is
  asked), As built (lit whenever a built-in instrument is not as built:
  Z6), Discard edits (nothing written), Rename and Delete (the user's own
  alone; a rename waits until its edits are saved or discarded; no delete
  while a jingle or a theme's swap plays it, which a rename takes along).
  Each acts on the instrument as a whole, its layers and their patches
  together. Save asks first where it would update copies of its sounds or
  a copied sound's original (Y8). A name is asked in the header's
  place (`enter` does it, `esc` or Cancel leaves it) and checked as it is
  written as the library checks it, case aside; Delete and As built are
  asked to be confirmed. What is made, copied or renamed is selected once
  the library's writer says it is written (one it fails is given up, and
  said). Every change is written in the user's instruments in the data
  folder, whole or not at all. While the user's older data is not all
  taken in, every action that writes is refused up front with a notice
  (Discard edits is not).
  - `save_as_asks_a_name_and_checks_it`
  - `a_built_in_instrument_is_edited_saved_and_set_back` (`core::synth_tab`)
  - `a_new_instrument_is_named_renamed_and_deleted` (`core::synth_tab`)
  - `an_instrument_is_saved_as_a_copy_of_all_its_layers` (`core::synth_tab`)
  - `an_instrument_a_jingle_or_a_swap_plays_is_renamed_with_them_not_deleted` (`core::synth_tab`)
  - `a_read_only_library_refuses_every_write` (`core::synth_tab`)
  - `a_failed_write_gives_up_the_wait` (`core::synth_tab`)
  - `a_rename_to_its_own_name_is_refused_and_copies_wait_apart` (`core::synth_tab`)
  - `a_file_that_cannot_be_read_refuses_the_change` (`instruments`)
  - `an_edit_stands_over_the_built_in_instrument` (`instruments`)
  - `the_user_s_own_instruments_are_made_renamed_and_deleted` (`instruments`)
  - `instruments_are_kept_and_found_while_the_data_folder_moves` (`instruments`)
  - `the_old_instruments_are_taken_into_the_instruments` (`themes::migrate`)
  - `an_interrupted_migration_ends_the_same` (`themes::migrate`)
- **Y5.** The keyboard plays the instrument selected, as edited (a note
  struck on every layer), on slots of the game's synth
  of the bench's own: a press holds the key under the pointer, sliding
  from key to key; a computer key holds its note as long as it is held;
  every note held is let go of as another instrument is selected, as the
  tab is left or the window loses the keys.
  - `the_synth_keyboard_plays_a_note`
  - `the_synth_tab_plays_the_instrument_selected` (sfx)
  - `a_key_holds_its_note_until_it_is_let_go_of` (`sfx::bench`)
  - `the_slots_are_told_each_patch_once` (`sfx::bench`)
- **Y6.** Nothing allocates or locks on the mixer thread as the patches
  are edited and the keys played: a patch goes to the synth whole
  through a queue of its own of fixed size, and is the synth's from that
  chunk on.
  - `rendering_allocates_nothing` (synth)
  - `playing_live_allocates_nothing_on_the_mixer_thread` (output)
- **Y7.** An instrument is one to eight layers struck together, each a
  short label and a patch, all in the instrument's own file
  (`<name>.txt`: a section a layer, a plain one's too, each starting
  `layer <label>`, then the sound's id and, for a copy, its link: Y8; a
  plain file of a patch alone, an older player's, still reads); no
  instrument names another. The instrument
  selected's layers show in the editor (a plain one's one), one not as
  saved marked, under them their actions, each faded where it does
  nothing, its key beside it, and a ▶ that plays the layer shown alone;
  they work on every instrument, built in or the user's own. Add layer
  (`+`) opens a list over the patch (its keys alone: typed, it searches;
  `enter` chooses, `esc` clears the search, then closes it): New layer (a
  patch on the engine shown at its defaults, labelled after its engine)
  and every other instrument of the library, whose layers are copied in
  as they are then (a plain one's labelled after it; a label taken
  numbered), each linked to its original (Y8: an edit reaches the other
  only through a save asked so), and no instrument is made for a layer.
  The first added is shown; the layers all sound
  together, so they are kept in order by label; an instrument has 8
  layers at most (Add layer refused there, and a choice that would take it
  past refused, nothing changed; why said). Swap (`L`) puts a choice of
  the same list in the place of the layer shown; Take out (`-`) takes it
  out (the last layer stays; one left, the instrument is plain again).
  Each is one step of the tab's history (Z1), saved, set back (As built)
  and dropped (Discard edits) with the instrument's other edits; Save
  writes the instrument, one file. Every change of a library's files goes
  through one journal: every write before every removal, each durable; a
  failure put back (a put-back that fails is finished at the next start);
  a change a crash cut short is finished at the start before anything
  reads the library; a new change never starts over one not finished;
  one that does not read is set aside and said. A file that does not read
  whole (no layer, more than eight, two labelled alike, a line before
  the first layer's) is as if it were not there. The list marks an
  instrument of several layers. The keyboard plays the layers as edited,
  the game as saved. The list closes as another instrument is selected or
  the tab is left.
  - `the_layer_strip_adds_takes_out_and_swaps_layers`
  - `a_layer_is_added_to_a_built_in_instrument_and_set_back_as_built` (`core::synth_tab::layers`)
  - `a_layer_added_from_another_instrument_is_a_copy` (`core::synth_tab::layers`)
  - `layers_are_taken_out_and_swapped_one_undo_step_each` (`core::synth_tab::layers`)
  - `an_instrument_has_eight_layers_at_most_kept_in_order_by_label` (`core::synth_tab::layers`)
  - `a_plain_instrument_of_the_user_s_takes_layers_and_choices_are_checked` (`core::synth_tab::layers`)
  - `a_layered_instrument_is_listed_as_layered` (`core::synth_tab::layers`)
  - `an_instrument_reads_back_as_it_was_written` (`instruments`)
  - `an_instrument_is_one_to_eight_layers_labelled_apart` (`instruments`)
  - `the_keys_move_search_choose_and_close` (`core::pick`)
  - `a_journal_reads_back_whole_or_not_at_all` (`library::journal`)
  - `a_change_cut_short_is_finished` (`library::journal`)
  - `an_unfinished_journal_is_finished_before_a_new_change` (`library::journal`)
  - `writes_come_before_removals_and_a_failure_puts_back` (`library::journal`)
  - `a_failed_put_back_is_finished_at_the_next_start` (`library::journal`)
  - `a_journal_that_does_not_read_is_set_aside` (`library::journal`)
  - `a_change_cut_short_is_finished_before_the_library_is_read` (`app`)
  - `a_file_is_removed_durably_and_one_not_there_is_no_error` (durable)
- **Y8.** Every sound (layer) has an id of its own, 128 random bits
  written as 32 hex characters on its `id` line between its `layer` line
  and its `engine` line, minted when it is made (New, New layer, a layer
  copied in, Save as) and never changed (a rename or a relabel keeps it);
  the built-in ones' are in their files, no two alike. A file without
  ids (an older player's) reads with ids worked out from the instrument's
  name and each layer's label (a layer over a built-in one: the built-in
  layer's). Two sounds read with one id (a file copied by hand): the one
  that held it keeps it and its links (the library remembers who held each
  id from pass to pass, a file changed since keeping what it held; between
  two files new to it, as at the start, the older by when it was made,
  then by name; the book applies the same), the other is given another. Every id worked out so is
  written into its file once, as the library is read (at the start, and
  after each change, files new or changed since alone), in one change
  through the journal, only the files that need it, their remarks kept;
  one whose ids cannot be written in so that it reads back the same is
  left as it is (never written whole), a name the library refuses passed
  over, each noted in the trace; read again, nothing is written,
  so no id depends on a name or the list's order again (a rename writes
  the ids it had under its old name, and a theme migration over a built-in
  instrument takes the built-in layer's). A copy
  stores `from <id>`, always an original's: copying a linked copy links
  to that copy's original; a copy kept as its own (`own`), or one linked
  to its own id, counts as an original. The layer strip says where the
  layer shown comes from ("copy of Chime · Chime", "own, copied from
  Chime", "original of 2 copies"). Save of an instrument whose layers,
  changed by this save, reach other instruments asks first, in the
  header, one question for all of its layers: a sound with copies
  elsewhere, Update copies (`enter`) or Only this one (`shift+enter`,
  the copies left as they are); a linked copy whose original is there,
  Update original (the original and its other copies) or Keep as own
  (the copy marked `own`, its link kept, passed over by every later
  sync); both, Update all or Only this one; `esc` or Cancel saves
  nothing. A sync goes one hop and stops (a sound's direct copies; a
  copy's original and the original's direct copies), so links a hand
  edit made into a ring end there too; it writes each instrument at most
  once, every file or none, through the library's journal; an instrument
  with edits not saved yet is passed over, and the notice after the save
  says so (nothing else left to update: nothing is asked); where it holds
  the original, the original's other copies are left too. The question
  names at most two instruments in a list, each name cut short (it fits
  the header's three lines; past them it is clipped), and is kept as it
  was asked, its choice first and what it is about after (a clip cuts
  names, never the choice); the answer plans the save afresh. Two layers
  of the instrument copying one original, edited apart, withhold the
  update: it is saved alone, and the notice says why. A built-in instrument a sync reaches is written as the user's
  file over it.
  A copy whose original was deleted keeps its link and stands alone. Save
  as makes every layer a copy linked to its original.
  - `ids_links_and_own_are_written_and_read_back` (`instruments::links`)
  - `an_old_file_reads_with_stable_ids` (`instruments::links`)
  - `copies_link_to_an_original_one_step_deep` (`instruments::links`)
  - `every_built_in_sound_has_an_id_of_its_own` (`instruments::links`)
  - `a_sound_read_second_under_a_taken_id_is_given_another` (`instruments::links`)
  - `a_save_reaches_copies_and_originals_one_hop` (`instruments::links`)
  - `a_copy_of_a_deleted_original_stands_alone` (`instruments::links`)
  - `a_ring_of_links_ends_after_one_hop` (`instruments::links`)
  - `several_instruments_are_kept_whole_or_not_at_all` (`instruments::links`)
  - `two_saved_layers_of_one_family_edited_apart_clash` (`instruments::links`)
  - `an_original_with_unsaved_edits_leaves_its_family_and_is_named_only_where_written` (`instruments::links`)
  - `ids_are_written_into_a_file_keeping_its_remarks` (`instruments::links`)
  - `a_renamed_older_file_keeps_its_ids` (`instruments::links`)
  - `ids_worked_out_on_read_are_written_once_and_kept_through_renames` (`instruments::links`)
  - `a_partial_file_over_a_built_in_is_never_written_whole` (`instruments::links`)
  - `a_hand_copy_gives_way_to_its_source` (`instruments::links`)
  - `a_source_saved_after_its_hand_copy_keeps_its_id` (`instruments::links`)
  - `copies_of_copies_link_to_the_originals_and_sync_both_ways` (`core::synth_tab::sync`)
  - `copies_with_unsaved_edits_and_own_copies_are_passed_over` (`core::synth_tab::sync`)
  - `a_copy_of_a_deleted_original_is_saved_alone` (`core::synth_tab::sync`)
  - `a_copy_in_a_built_in_instrument_is_written_over_it` (`core::synth_tab::sync`)
  - `the_question_at_its_longest_fits_the_header` (`core::synth_tab::sync`)
  - `two_copies_of_one_original_edited_apart_save_alone` (`core::synth_tab::sync`)
  - `the_prompt_keeps_its_question` (`core::synth_tab::sync`)
  - `the_old_instruments_are_taken_into_the_instruments` (`themes::migrate`)
  - `an_instrument_is_saved_as_a_copy_of_all_its_layers` (`core::synth_tab`)

## Sequencer

- **S1.** The Sequencer tab is the seventh tab, after the Synth tab: it
  makes jingles (`docs/jingles.md`), one library as the instruments are
  (built in, then the user's own, marked and searched as the Synth tab's;
  a ▶ on each plays it), its header the Synth tab's (New: one empty track
  of notes; Save as: the copy keeps its seed and sounds as the original;
  Rename and Delete the user's own alone, neither while another jingle
  plays it inside it, no delete while a theme's event plays it, a rename
  taking the themes' lines along; a rename in case alone writes the seed
  into the file before it is renamed). Nothing of the game is in it. Its
  keys: `↑` `↓` the jingles, `enter` the keys to the grid, `/` the
  search, `h` plays the jingle, `H` the track chosen alone, `m` `s` mute
  and solo it, `[` `]` the transpose, the header's letters as the Synth
  tab's.
  - `the_tab_lists_the_jingles_and_gives_the_grid_its_keys` (`core::sequencer`)
  - `the_search_lists_the_jingles_it_finds` (`core::sequencer`)
  - `a_built_in_jingle_is_edited_saved_and_set_back` (`core::sequencer`)
  - `a_new_jingle_is_named_copied_renamed_and_deleted` (`core::sequencer`)
  - `a_jingle_a_jingle_or_an_event_plays_is_not_deleted` (`core::sequencer`)
  - `a_read_only_library_refuses_every_write` (`core::sequencer`)
  - `a_jingle_renamed_in_the_library_sounds_as_it_did` (`jingle::rename`)
- **S2.** The jingle selected is shown as its tracks over its grid (a
  track of notes as steps, as fine as its notes need; the other kinds as
  words), a row each, every row's steps on the same columns, each row
  with its `M` and `S`; a press on an empty step adds a note at the
  track's pitch, on a note chooses it (neither unfolds anything), a
  track's name chooses the track: its row unfolds in its place, eased, the
  one unfolded before folding (one at a time; its name again folds it),
  kept in view as it will stand unfolded: its head its name, `M`, `S`,
  level and its controls (its instrument a step either way; Rename, the
  keys writing its name; Alone; From cursor), under it its piano roll on
  the rows' columns (a note's body dragged moves it, its end makes it
  longer or shorter; a press that does not move changes nothing; a press
  on or just beside a note never takes it away), the note's panel; then
  every track's settings (S5). A track added and the one chosen
  taken away are the head's. Every edit is a
  draft of the jingle, checked as its file is (one refused changes
  nothing and says why); the game plays a jingle as kept or as built.
  - `the_sequencer_edits_plays_and_saves_a_jingle`
  - `choosing_a_track_by_pointer_keeps_its_row_in_view`
  - `the_chosen_track_and_the_muted_follow_the_tracks_taken_away` (`core::sequencer`)
  - `a_setting_s_slider_drags_its_value` (`core::sequencer`)
  - `an_instrument_renamed_is_renamed_in_the_jingles_edits` (`core::sequencer`)
  - `edits_keep_notes_apart` (`jingle::edit`)
  - `a_note_moves_to_a_step_and_a_row` (`jingle::edit`)
  - `the_grid_spans_every_note_as_finely_as_they_need` (`jingle::cursor`)
  - `a_row_lays_notes_and_says_what_is_pressed` (`gui::widgets::sequencer`)
  - `the_roll_lays_notes_on_their_rows_and_says_what_is_pressed` (`gui::widgets::sequencer`)
  - `a_note_s_end_drags_on_the_finest_steps_and_back_to_a_one_shot` (`gui::widgets::sequencer`)
  - `a_note_s_body_drags_it_over_steps_and_rows` (`gui::widgets::sequencer`)
  - `a_drag_ends_as_its_roll_folds` (`gui::widgets::sequencer`)
  - `a_press_on_or_beside_a_note_never_takes_it_away` (`gui::widgets::sequencer`)
  - `the_overview_chooses_notes_and_snaps_the_level` (`gui::widgets::sequencer`)
- **S3.** Everything is heard where it is made, by the bench's player on
  the game's synth, as the game plays it (its landing rule, the song's
  tempo), all in one key: the song's, else C major (the head says "key: C
  major (no song)"). The jingle (`h`, Play, a list row's ▶: its muted
  tracks left out, its soloed alone), a track alone (`H`, Alone), from
  the cursor on (`p` on the grid, From cursor), a note pressed or placed
  (struck once on its track's instrument at its pitch) and moved to
  another pitch (once a pitch, not a step). The tracks muted and soloed,
  the transpose and the theme heard through ("heard in": its swaps) are
  the tab's, never saved; the head says how many tracks are silent and
  why. A preview cues the event early enough for the lead-ins it plays
  (a track before the hit, one counted from the event), so every track
  heard alone sounds (the payout's whoosh too).
  - `the_previews_play_what_is_asked_with_the_tracks_heard` (`core::sequencer`)
  - `every_built_in_track_heard_alone_strikes_a_note` (`sfx::bench`)
  - `a_lead_in_heard_alone_leads_into_the_hit` (`sfx::conductor`)
  - `a_note_is_heard_as_it_is_pressed_placed_or_moved_to_a_pitch` (`core::sequencer`)
  - `a_track_follows_the_transpose_or_not` (`jingle::edit`)
- **S4.** The keys are the grid's while it has them (`enter` on the
  list, or a press on the grid; its cursor a note's glow, or on an empty
  cell a patch sunk into the felt and sewn round in the accent, shown
  only while it has them; in the roll on the track unfolded, on a row
  else): `←` `→` a step, `↑` `↓` a track (the roll: a row, off its top or
  bottom row the track above or below; into the roll by the edge it comes
  in by, so one key goes back), the reveal keeping the row unfolded in
  view where it fits, else the cursor's line, `enter` a note added or taken
  away, shift with `↑` `↓` the note a degree, `+` `-` (shift with `→`
  `←`) a step longer or shorter, alt with `←` `→` a step earlier or
  later, `del` the note taken away, `r` the cursor's track unfolded or
  folded, `p` play from the cursor, `esc` folds the track unfolded, then
  gives them back. A track's name is written by the keys after its
  Rename is pressed (`enter` keeps it, `esc` leaves it; the tab left, it
  is let go of).
  - `a_track_unfolds_and_folds_by_its_name_and_the_keys` (`core::sequencer`)
  - `taking_a_track_away_moves_no_row`
  - `the_rows_lie_where_the_reveal_reckons_them`
  - `a_place_shows_whole_where_it_fits_else_what_must` (`gui::widgets::reveal`)
  - `a_name_lands_on_the_track_it_was_begun_on` (`core::sequencer`)
  - `a_name_written_goes_with_the_tab` (`core::sequencer`)
  - `the_keys_move_and_delete_the_note_there` (`core::sequencer`)
  - `keys_move_the_cursor_and_edit_where_it_is` (`jingle::cursor`)
  - `keys_move_and_delete_the_note_there` (`jingle::cursor`)
- **S5.** Every key a track's file holds is edited in its row unfolded,
  whatever its kind. A track of notes timed by seconds (the reels'
  ticks) unfolds into a piano roll as one on the grid does, on columns of
  its own: its seconds from its start in steps of 5 ms, a ruler in
  tenths of a second; a press on an empty cell adds a note at its
  milliseconds (heard), a note's body dragged moves it, its end holds it
  longer or shorter, the keys as on the grid (a step 5 ms), `del` takes
  it away, each edit undone as any. From cursor plays what starts at the
  cursor's instant or after, on every track: on the grid its tick, in a
  seconds' roll its milliseconds into that track, each note held to it by
  its own frame. Under a roll the note's pitch, length (in ticks or bars
  on the grid, milliseconds by seconds), velocity, pan, detune and voice.
  Then the track's lines, each its choices, items a step either way and
  a list's `+` and `−`: a track of notes' timing (the grid or seconds:
  changed, its notes retimed as at 120 beats a minute, so it sounds as
  before at that tempo only, and a length in bars comes back in ticks),
  degrees or a drum, scale, whether it follows the transpose, a shower's
  bars or beats, a coin's instruments and degrees, keyless notes
  (nothing, the chord, a note, notes in turn), the jingle a jingle inside
  plays (none that plays this one). Then its settings, two a line (a
  number a slider, a choice its segments; what a file may leave out "off"
  or "on" first, its own settings shown while it is on): when a track of
  notes plays, what its start counts from, its start in bars, ticks and
  seconds, register, its drum's note, spread, echo, level by size,
  brightness, what calls it off and whether the jingle lasts to its last
  note; each other kind's numbers and choices. A track's kind is what it
  is; a drum plays its one note (no scale, no keyless notes); a climb's
  scale and keyless notes are the chord's.  - `every_key_of_every_track_is_edited_by_the_sequencer` (`jingle::reach`)
  - `every_key_s_tracks_write_every_field` (`jingle::reach`)
  - `a_roll_timed_by_seconds_edits_its_notes_on_its_own_seconds` (`gui::widgets::sequencer`)
  - `a_track_timed_by_seconds_is_edited_in_its_roll` (`core::sequencer`)
  - `a_preview_plays_a_track_timed_by_seconds_from_its_milliseconds` (`sfx::conductor`)
  - `a_track_retimes_and_takes_every_list` (`jingle::edit`)
  - `a_jingle_inside_never_plays_itself` (`core::sequencer`)

## Themes

- **H1.** The Themes tab is the eighth tab, after the Sequencer (`tab`
  goes round to it): the one place that knows the game. On the left the
  themes, built in and the user's (each its title, its name and base; the
  one selected the theme in force until one is chosen, a theme gone the
  one in force again); across the top a switch between its Events and its
  Swaps and the theme's title, base and what it is. Its keys: `↑` `↓`
  the rows, `[` `]` the theme before or after, `m` the other table,
  `enter` the row's list, `h` hears the row, `del` sets it back.
  - `the_themes_tab_opens_and_selects_a_theme`
  - `the_theme_in_force_is_selected_until_one_is_chosen` (`core::themes_tab`)
  - `the_keys_follow_the_table_and_the_list_takes_them` (`core::themes_tab`)
  - `the_built_in_catalog_lists_every_theme_its_swaps_and_events` (`themes::catalog`)
- **H2.** Events: every event of the game with the jingle it plays in the
  theme (by default the jingle named like the event; none such: silent),
  where that comes from (own, own and yours, a base's, the default; a
  broken line's fallback in the accent's); ▶ plays the jingle as the
  theme plays it (its swaps, the previews' key). A jingle chosen from the
  list (searched as it is typed) is written as the theme's line in the
  user's theme and read again; Set back takes it away.
  - `an_event_s_jingle_is_chosen_and_set_back_through_the_window`
  - `an_event_s_jingle_is_chosen_searched_and_set_back` (`core::themes_tab`)
  - `an_event_is_heard_as_the_theme_plays_its_jingle` (`core::themes_tab`)
  - `every_built_in_event_plays_a_jingle_there_is` (`themes::events`)
  - `a_user_s_line_maps_an_event_and_follows_a_rename` (`themes::events`)
- **H3.** Swaps: every instrument the theme swaps for another, its own
  lines and its bases', the last row adding one (the instruments the game
  plays that it does not swap, listed first); what it is swapped for is
  chosen from every instrument (a swap swaps a whole instrument, every layer of it); ▶ plays the instrument, then
  what it is swapped for (the second called off by the next compare).
  Set back (or Delete, a swap of the user's own over none) takes the
  user's line away. A swap's key follows its instrument renamed, and a
  rename onto a key a theme swaps already is refused there.
  - `a_swap_is_added_and_deleted_through_the_window`
  - `a_swap_is_added_heard_and_deleted` (`core::themes_tab`)
  - `two_compared_are_heard_one_after_the_other` (`sfx::bench`)
  - `a_compare_s_second_note_is_called_off_by_the_next` (`sfx::bench`)
  - `a_user_s_swap_plays_an_instrument_of_their_own` (`themes::swaps`)
  - `a_rename_onto_a_key_swapped_already_is_refused` (`themes::swaps`)
- **H4.** While the library is not written this session, choosing and
  setting back are refused up front and said; a list open takes the keys
  (the arrows, typing searches it, `enter` chooses, `esc` clears the
  search or closes it) and closes as the tab is left.
  - `a_mapping_is_refused_while_the_library_is_not_written`
  - `nothing_is_written_while_the_library_is_not` (`core::themes_tab`)
  - `the_keys_follow_the_table_and_the_list_takes_them` (`core::themes_tab`)

## Shader

- **L1.** The Shader tab is the ninth tab, after the Themes tab (`tab`
  goes round to it). It shows the song's pictures, its stage over them:
  its story's scenes as Karaoke mode draws them wherever it has them (the
  game on or off), else its cover sharp and still, else a built-in
  picture (never the dark ground), with the tab's look in force
  while it shows; elsewhere the look in force is the theme's (none in
  Classic and Halloween: a song has no look of its own). Its
  keys: `↑` `↓` the looks (drawn at once: every preset by family, then
  every pass as a look of its own under its pass family), `pgup` `pgdn` the families,
  `/` searches them as it is typed (`enter` keeps the search, `esc`
  clears it), `[` `]` the stack's passes, `,` `.` move the selected one,
  `backspace` takes it out, `K` keeps the look's edits, `U` discards
  them, `del` sets a preset back as built or deletes one of the user's
  own, asked first (L6). An edit is the look's own: it stays while
  another look is picked (the list marks it `•`) until it is kept or
  dropped, and `ctrl+z` undoes it (Z1). The list's cursor is always on
  the look selected; a search that would hide it is cleared.
  - `the_shader_tab_is_in_the_tab_cycle_and_its_keys_edit_the_stack`
  - `the_shader_tab_shows_the_story_else_the_cover_else_a_picture` (`backdrop`)
  - `the_backdrop_shows_by_the_mode_s_setting_and_by_the_tab` (`backdrop`)
  - `every_theme_overrides_what_there_is_once` (`theme`)
- **L2.** A knob's slider takes a press and follows the pointer from
  anywhere until it is let go of; its range, unit and meaning are the
  pass's. Each knob's driver steps round (still, then every driver), its
  amount on a slider of its own from -1 to 1; with none chosen the pass
  moves as it moves itself. A pass added goes after the one selected.
  - `a_shader_slider_moves_its_knob`
  - `a_knob_s_driver_is_chosen_and_a_pass_added`
- **L3.** Whatever the stack asks is made safe before it draws: every
  number held to its range, the music's swing to its limits, the light
  the fast and the slow drivers move under the flash limits, at most six
  passes within the budget (the dearest optional one dropped, always the
  same); what the guards measure on the frames drawn shows under the
  picture (flashes a second, the lyrics' contrast, the cost, the
  exposure and the strength). A look never washes the frame out or
  blacks it out: over the song's picture it is drawn at the strongest
  strength that keeps its frames within the exposure guard (each
  measured as the window draws it, the feedback's echoes built up), found
  once for the look, the song and the picture on a thread of its own
  (until it is, the picture as it is, or for the same look or an edit of
  it, its id the same, over the same picture the strength found for it
  there; the strength drawn rises to the one found over half a second
  and falls in a tenth; kept across leaving the mode or the tab); the
  feedback's
  echoes pass a
  soft knee, never piling up to white. Every preset and every pass keeps
  every guard through a whole song, frame by frame; every preset over
  real songs' curves too, where the machine keeps them. Every preset and
  every pass is seen doing its thing as the tab draws it with nothing
  queued (a pass alone at its defaults, or at the knobs it is shown at
  where those would show next to nothing), at the strength the guards
  give it, over a synthetic textured picture: its frames change the picture by 0.02
  on average, or a fiftieth of its pixels by a tenth, or move by 0.01 from
  frame to frame. The stage's text
  (the lines set in the middle, the count-in, the score's) is outlined
  dark as the lyrics are, so it reads over any look.
  - `every_look_keeps_the_guards_over_a_whole_song` (looks)
  - `every_look_visibly_changes_the_picture_under_the_made_up_song` (looks)
  - `every_preset_keeps_the_guards_over_real_songs`
  - `a_strength_is_kept_only_for_the_look_it_was_found_for` (`gui::backdrop::song_look`)
  - `the_strength_drawn_eases_to_the_one_found` (`gui::backdrop::song_look`)
  - `new_curves_for_the_same_look_and_picture_keep_its_strength_meanwhile` (`gui::backdrop::song_look`)
  - `a_look_measured_is_kept_across_leaving_and_coming_back` (`gui::backdrop::song_look`)
  - `the_lines_are_set_in_the_middle_crisp_and_filled` (`gui::stage::lyrics`)
  - `every_number_is_held_to_its_range` (looks)
  - `over_the_budget_the_dearest_optional_pass_goes` (looks)
  - `the_music_moves_the_light_only_so_far` (looks)
  - `the_lyric_band_stays_readable_under_every_pass` (looks)
  - `every_knob_moves_no_more_light_than_it_says` (looks)
- **L4.** The look draws over the backdrop and under the stage: the same
  look, song and time give the same bytes, and no look leaves the
  backdrop as it was, byte for byte. Each pass's shader is its maths on
  the processor (the shader check).
  - `a_look_draws_over_the_backdrop_and_none_leaves_it_as_it_was`
  - `a_look_goes_to_json_and_back_and_draws_the_same` (looks)
  - `every_look_pass_is_its_reference` (looks)
  - `every_look_pass_s_pipeline_compiles` (looks)
  - `every_look_shader_is_valid_wgsl` (looks)
- **L5.** The music is read at the song's time as heard, the same time
  the stage and the lyrics draw at: the song's curves worked out once
  before it plays, a moment's pulse peaking on it; the singing's live
  signals on its own clock (the voice's lag taken off). Every bar's first
  beat and every kick peaks on the frame whose heard time is nearest it,
  through a pause (the look holding still) and a seek. That time, as each
  frame draws it, moves on by a frame's time each frame (no step where
  the position is told, every 100 ms of frames played) and stays within
  two frames of the song the device plays, at 60 and at 120 frames a
  second. With nothing queued, the Shader tab's look moves with a made-up song
  at 120 a minute (its beat, its stems, its choruses) on a clock of its
  own, running a frame's time each frame; its strength is found over that
  song, and the frames keep coming while it moves.
  - `the_looks_land_on_the_heard_beats_across_a_seek_and_a_pause`,
    `the_song_s_time_as_drawn_moves_by_the_frame_with_the_device`
  - `the_shader_tab_without_a_song_moves_its_look_with_a_made_up_beat` (`backdrop`)
  - `a_pulse_peaks_on_its_moment` (looks)
  - `the_same_time_reads_the_same` (looks)
  - `the_curves_find_what_the_song_has` (looks)
- **L6.** The looks are kept as the Synth tab keeps instruments, a file
  an id in the data folder, whole or not at all, where the folder is while
  it moves (no two ids share one, whatever their case). `K` (Keep) writes
  the look's edits under its id: a preset's as the user's edit over it,
  listed once in its family as kept; one of the user's own (listed first,
  by id; the `my-…` copies kept before stay so) in its file. `U` (Discard
  edits) drops what is not kept, a step. `del` asks first (enter does it,
  esc leaves it): on a preset that is not as built, As built deletes the
  file over it and drops its edits, a step (undone, the edits come back,
  the file stays gone); on one of the user's own, Delete deletes its file
  (every file holding it, durably), the next look listed selected. The
  writer answers each job with the looks read again: a keep that did not
  land is said and is an edit again; a look deleted leaves the book and
  the history (Z1). Each button is lit only where it does something. Off
  the tab, the game draws its theme's preset as kept (the user's keep over
  it), or as built; an edit not kept is the tab's alone.
  - `the_game_draws_the_theme_s_preset_as_kept`
  - `the_shader_tab_is_in_the_tab_cycle_and_its_keys_edit_the_stack`
  - `as_built_sets_a_preset_back_and_discard_drops_its_edits`
  - `a_look_of_your_own_is_kept_and_deleted`
  - `a_preset_kept_over_is_listed_once`
  - `looks_load_edit_keep_and_revert` (`core::book`)
  - `looks_are_kept_and_found_while_the_data_folder_moves` (`store::looks`)
  - `a_look_forgotten_is_gone_and_the_others_stay` (`store::looks`)
  - `distinct_looks_are_kept_in_distinct_files` (`store::looks`)

## Story

- **ST1.** The Story tab is the tenth tab, after the Shader tab (`tab`
  goes round to it). It is about the song the queue is about (the one
  held, playing, current or selected), or another queued song whose
  story is made (`pgup` `pgdn` go round those). It only reads the song's
  files: its story is read whole once as the tab shows it (again once
  its story is made); a story not made yet, or a song not known, says
  why. On the left its scenes as thumbnails, the first at the top
  (`↑` `↓` `home` `end`, or a click); on the right the scene selected's
  span, the lyric lines it covers (from its first line to the next
  scene's), the story model's prompt for it and the picture's prompt as
  FLUX.2 klein was given it; under them its views as tabs, one each for
  the picture, its depth and every maker's Gaussians (a maker added is a
  tab more; `[` `]` go round them).
  - `the_story_tab_is_last_in_the_cycle_and_its_views_follow_the_makers`
  - `its_keys_step_scenes_and_views_and_set_the_camera`
  - `the_songs_story_is_read_once_again_once_made_and_only_its_own_shown`
  - `page_keys_go_through_the_songs_whose_story_is_made`
  - `each_scene_covers_its_lines_and_says_its_prompts` (`work::story::inspect`)
  - `a_real_story_is_read_whole` (a story in the player's data folder, or
    `JODEL_STORY_SONG`'s)
- **ST2.** A maker's view is the karaoke backdrop's scene drawing (the
  same passes, the Gaussians read as the backdrop reads them, the picture
  until they are on the GPU), its camera the tab's instead of the 3D Ken
  Burns: at rest the picture's own, the picture filling the
  viewer. The main button's drag turns it about the scene's middle depth
  (across the viewer 30°, down it 20°), the secondary's moves it across,
  the wheel moves it in and out; `0` puts it back, `-` `=` set it at the
  game's widest turn (±5°). It is never held to it: under the viewer it
  says the turn against it (±1 the widest), green within what the game
  shows. `h` shows where the Gaussians leave a hole
  in magenta. It says how many Gaussians, how long they took to read and
  the time between frames.
  - `drags_turn_and_move_the_camera_and_the_wheel_moves_it_in_unheld`
  - `the_free_camera_at_rest_is_the_pictures_own` (`gui::backdrop::splats`)
## Undo

- **Z1.** One history for the player, a timeline per tab: each tab's
  steps in order across every item it edits (Bell, then Pluck: the first
  undo takes Pluck's edit back, the second Bell's), linear (an edit after
  an undo drops what could be redone), at most 200 steps a tab (the
  oldest forgotten), in memory only. The Synth tab (the instruments'
  patches and their layers), the Sequencer tab (the jingles), the Shader tab (the looks)
  the queue (its order, from the Queue tab and the Browser alike: they
  share the pane, Z7) and Karaoke mode's Edit Mode (the songs' lyrics, Z9) keep
  one. It follows the library: an item renamed is
  renamed in it (an instrument in the jingles it holds too), one deleted
  is forgotten (a look of the user's own deleted too, once its file is), so
  another made under its name is never touched.
  - `steps_undo_and_redo_in_order_and_an_edit_drops_the_redo` (`core::history`)
  - `a_timeline_keeps_its_last_steps` (`core::history`)
  - `the_history_follows_the_library` (`core::history`)
  - `undo_follows_renames_and_deletes` (`core::history`)
  - `undo_of_a_jingle_follows_its_instrument_renamed` (`core::history`)
  - `each_tab_undoes_its_own`
- **Z2.** What is edited is recorded where it is kept, not by the tabs:
  every edit of a book (an edit, an edit set, one discarded, one set back
  as built) notes the item before and after, and an action's changes are
  one step. A save, and a change that ends where it began (a slider
  dragged away and back), are no step; selecting, the cursor and
  scrolling never are. Save as drops the edits it takes as it is
  confirmed, one step with it.
  - `each_edit_of_a_book_is_one_step` (`core::history`)
  - `what_changes_nothing_is_no_step` (`core::history`)
  - `save_as_drops_the_edits_as_it_is_asked` (`core::history`)
- **Z3.** A gesture is one step: a press of the pointer until it is let
  go of (a slider's drag, a note's drag or its end, a level dragged along
  its LEDs, whatever it edits), a key until it is let go of (its
  repeats); a widget whose press edits at once begins the gesture itself,
  ahead of what it says. What is not the user's input (the library's
  writer answering) is a step of its own, joining no gesture.
  - `a_gesture_is_one_step` (`core::history`)
  - `what_is_not_input_joins_no_gesture` (`core::history`)
  - `a_synth_slider_drag_is_one_step_undone_and_redone`
  - `a_sequencer_note_and_a_level_drag_are_a_step_each`
  - `a_shader_knob_drag_is_one_step_undone_and_redone`
  - `each_shader_edit_is_one_step`
- **Z4.** An undo or a redo puts each item of its step back as an edit
  not saved (heard and drawn as any edit) and selects it so the change
  shows: an instrument selected, its first layer whose patch it did not
  have shown (none: the one shown stays); a jingle selected, its
  cursor kept within it, and where its tracks are others than they were
  (one added or taken away) the tracks muted, soloed and chosen let go
  of; a look selected, the list's cursor on it, and the first pass that
  changed (one added, taken out, moved or turned) selected, the look drawn
  with it at once. The status line says what was undone or redone; an
  item gone meanwhile is passed over, and said.
  - `an_undo_selects_what_it_puts_back` (`core::history`)
  - `an_undo_on_the_sequencer_selects_the_jingle` (`core::history`)
  - `undoing_tracks_lets_go_of_the_mutes_and_solos` (`core::history`)
  - `undo_and_redo_restore_the_look_and_select_it`
  - `a_pass_added_or_taken_out_is_undone`
- **Z5.** `ctrl+z` undoes, `ctrl+shift+z` or `ctrl+y` redoes (`cmd` on a
  Mac), anywhere's keys acting on the tab shown; a tab with no history
  says so; while a widget holds the pointer's press (a slider, a note in
  the roll or a row) they wait for it to be let go of ("Let go first"),
  so a drag never goes on in what an undo put back. While a text is typed (a search,
  a name, the palette, the filter) they are the field's: nothing is
  undone. In Karaoke mode's Edit Mode they are its history's (Z9); while
  its field has the keys, the field's.
  - `undo_keys_hold_on_a_tab_but_not_while_typing` (`core::history`)
  - `undo_waits_for_a_drag_to_be_let_go_of` (`core::history`)
  - `undo_waits_while_a_note_is_held`
  - `undo_and_redo_keys_are_the_letter_with_its_modifiers` (`gui::keys`)
  - `the_tabs_keys_hide_none_bound_anywhere` (`core::synth_tab`)
- **Z6.** As built is lit for a built-in item whenever it is not as built
  (edits not saved, the user's file over it, or both): it drops the
  edits and takes the file away (written only where there is one), its
  question saying what goes. Discard edits and As built are steps: undone,
  the edits come back as edits; a file taken away stays away until it is
  saved.
  - `as_built_sets_back_any_change_and_is_undone` (`core::history`)
  - `as_built_takes_the_edits_the_file_or_both` (`core::book`)
- **Z7.** Every change the user makes to the queue is a step of the
  queue's history, noted where every one passes (`core::queue::edit`): a
  track taken out, moved (a key held or a row dragged is one step),
  queued from the browser (a right click, `enter`, `shift+enter`; a folder
  once it is walked, a playlist once it is read) and the queue replaced
  (`alt+enter`, a file played with its folder). What playback does (a song
  started or ended, the song heard moving, next and previous, a row
  played, the engine's queues) is never a step. `ctrl+z` and
  `ctrl+shift+z` act on it while the Queue tab or the Browser shows.
  - `every_queue_edit_is_one_step`
  - `playback_is_no_step`
  - `a_queue_row_drag_is_one_step_undone`
- **Z8.** An undo or a redo of the queue never touches playback: it asks
  the engine for a queue (`Command::Arrange`) built from the step's and the
  queue as it plays now (`core::queue::undo::put_back`): with nothing
  played since, the queue as it was; else the songs played stay before
  the song heard (one taken out since back at its place among them), the
  song heard stays (kept by the engine even where the old queue lacks it),
  and every song that was to come is to come, right after the song heard
  where its place has been played since; songs the step put before the
  song heard that were never heard go (undoing `alt+enter` on a folder's
  5th file drops the first four). The rows show the list at once, and the
  engine's answer is the queue (counted as pending, as the edits are); an
  edit before it is made on the rows put back. The cursor goes to the
  first row that changes. Consecutive steps share their songs. A new
  engine loads the rows (a queue change lost with a failed engine is not
  sent again), and the session's queue is the rows from the start.
  - `an_edit_changes_the_rows_and_says_where_they_went` (`core::queue::edit`)
  - `a_folder_played_in_place_of_the_queue_is_undone_and_redone`
  - `a_folder_played_from_stopped_is_undone_without_its_unheard_files`
  - `an_undone_removal_of_the_song_heard_puts_it_back_in_its_place`
  - `a_song_started_before_an_answer_is_found_by_its_path`
  - `consecutive_queue_steps_share_their_songs`
  - `a_queue_change_sent_to_a_lost_engine_is_not_made_twice` (`app`)
  - `an_enqueue_before_the_session_is_loaded_starts_from_it`
  - `put_back` (`core::queue::undo`): `nothing_heard_puts_the_queue_back_as_it_was`,
    `nothing_played_since_puts_the_queue_back_as_it_was`,
    `a_song_to_come_whose_place_was_played_comes_right_after_the_one_heard`,
    `songs_played_since_stay_before_the_one_heard`,
    `a_played_song_taken_out_comes_back_where_it_was`,
    `the_song_heard_stays_when_the_old_queue_lacks_it`,
    `copies_of_a_song_are_told_apart`
  - `undo_and_redo_ask_the_engine_and_take_its_answer`
  - `an_undone_removal_is_to_come_after_the_song_heard`
  - `an_undone_removal_is_heard_and_the_song_plays_on`
- **Z9.** Edit Mode's changes (Karaoke mode's, K27) are a timeline of the
  one history (no undo of its own), one a song (undo steps through the
  song being edited only, its buttons lit by that song's), noted where
  every change of the lyrics passes (`core::karaoke::edit`'s `changed`). A
  change is a step: a word's drag once let go of, a word's or a line's text
  once kept with enter (what is typed in the field is the field's, never a
  step), a word taken out, Discard (the lyrics as saved put back) and
  Revert (every edit forgotten); selecting and playing are none.
  Neighbouring steps share their lyrics. An undo or a redo puts the song's
  draft back, not saved, and selects the first word whose text or what is set on it it
  changes (not its times alone). While a text is written they are the
  field's, so nothing written is lost; while a word is held they wait for
  it to be let go of. Save and the automatic save on a song change keep
  the entire draft as it is, saved (never audited; the last audit kept).
  A late timing result leaves the saved or audited record and unsaved
  changes intact. Previewing a take leaves undo history alone.
  Revert without the song's timing as detected at hand puts the words as
  found in place, a step as with it. Out of Edit Mode its history is not
  undone.
  - `undo_and_redo_put_the_draft_back_a_gesture_at_a_time`,
    `leaving_with_edits_not_saved_asks_save_discard_or_keep_editing`,
    `edit_mode_keeps_the_keys_that_would_start_or_change_the_song`,
    `a_run_edit_mode_was_on_in_is_not_sung_whole`,
    `a_drag_moves_the_notes_without_starting_the_scoring_over`,
    `a_word_without_a_pitch_scale_still_moves_in_time`,
    `save_keeps_the_whole_draft_even_if_a_stale_timing_arrives`,
    `revert_asks_then_shows_the_song_as_detected_in_edit_mode`,
    `revert_without_the_song_as_detected_times_the_words_as_found_again`
    (`core::karaoke::edit`)
  - `lyrics_put_back_select_the_word_they_change`,
    `what_is_unsaved_is_what_differs_from_what_was_saved`,
    `as_found_is_the_text_found_with_nothing_set` (`core::lyric_edit`)
  - `a_word_written_in_edit_mode_is_undone_and_redone` (undo)
## Menus

- **U1.** What the menus are made of answers the pointer: clay is only
  what is pressed (every real button and chip, the one to take in the
  accent's clay, the others in the muted clay; a track's thumb), felt what
  holds things and what is only words (the ground, the panels, the rows
  and the selected row's bead, the tabs and the shown tab's stitched
  patch, the tabs' counts, the tags), never both in one piece. A ghost
  button (Settings and Help on the bottom bar, an icon alone) is its words
  on the felt; under the pointer, and while its screen is shown, a raised
  felt patch stitched in the accent comes up under it, as the shown
  tab's. A row under the pointer eases to the raised felt as a Queue
  row does (the Shader, Synth, Sequencer and Themes tabs' lists are on panels as the Queue
  is; on a card or the palette, already raised, a step into its shade),
  and a list keeps clear of its panel's stitches. Under the
  pointer clay rises 3 points, grows 4 % and casts a longer shade;
  pressed, it squashes (5 % wider, 10 % lower, its foot where it rested),
  keeping its hand-made shape as it lifts and gives. Felt does not move: a
  row or a tab under the pointer eases to the raised felt.
  What lies on a piece (its words, icons, a key's cap, the focus ring)
  shows over it, and a piece in a scrolled list is cut where the list is.
  The selected row is light felt (Classic's cream), its words (and their
  status colours) in its dark inks, legible on it, easing in with it.
  Buttons and tabs are as large as the felt-and-clay pictures'; a window
  under 560 points high takes the chips' height for its tabs and its
  bottom bar's buttons, so its panes keep their room.
  - `clay_lifts_and_squashes_onto_its_foot`,
    `a_piece_is_made_as_its_material_and_state_say`,
    `a_piece_reaches_past_its_body_by_its_shade` (`gui::widgets::plate`)
  - `the_plates_material_is_its_reference_in_both_pipelines` (`gui::shader_check`)
  - `a_piece_is_packed_as_the_menus_make_it` (`gui::stage::shapes::made`)
  - `the_menus_wear_the_theme_in_force` (gui)
  - `every_themes_menus_are_legible` (`theme`)
  - `a_short_window_takes_compact_tabs_and_bar` (`gui::metrics`)
  - `a_rows_hover_shows_and_keeps_its_panels_edge` (screens)
