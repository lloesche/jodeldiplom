# The player for the platform make runs on, from this folder:
#
#   make jodeldiplom   (or just make)   the player, jodeldiplom; on macOS
#                                      as the app "Jodeldiplom.app" (signed
#                                      ad hoc). The speech models are not
#                                      part of the build: the player gets
#                                      and checks them itself on its first
#                                      start (its setup screen), into its
#                                      data folder
#   make diag                          builds the player and runs its
#                                      --diag: what the player finds on
#                                      this system, for a bug report
#   make clean-cache                   forgets the beat analyses, the kept
#                                      stems and the lyrics (the words
#                                      found and our timings of them): each
#                                      track is analysed, separated, its
#                                      lyrics looked up and timed again
#                                      when it is wanted (the player's
#                                      --clean-cache: it knows where its
#                                      data folder is)
#   make clean-diag                    forgets the record of the last
#                                      analyses that --diag shows
#   make clean                         removes the build output, and does
#                                      clean-cache and clean-diag; the
#                                      models and the settings stay
#   make test                          every fast test of every crate,
#                                      release: pure-CPU crates in parallel,
#                                      GPU-touching crates one test at a time
#                                      (a missing GPU is a failure; heavy
#                                      real-checkpoint tests are #[ignore]d)
#   make test-models                   the slow real-checkpoint tests on the
#                                      models and songs in the player's data
#                                      folder (one test at a time; missing
#                                      models or songs fail)
#   make bench-checks                  the timing measurements (#[ignore]),
#                                      release, on an idle machine, one at a
#                                      time
#
# Everything lands in target/release (or $CARGO_TARGET_DIR/release). The
# player's fonts come from player/fonts. rust-toolchain.toml picks Rust;
# CARGO picks another cargo, e.g. make CARGO="cargo +1.100.0".
#
# On Windows without MSYS2 `make` (`C:\msys64\usr\bin\make.exe`), run
# `scripts/test.ps1` from PowerShell instead.
#
# The jobs print to the terminal make runs in on every system: the
# release player on Windows has no console of its own and attaches to
# that one.

CARGO ?= cargo
TARGET_DIR := $(or $(CARGO_TARGET_DIR),target)
RELEASE := $(TARGET_DIR)/release

ifeq ($(OS),Windows_NT)
PLATFORM := Windows
EXE := .exe
else
PLATFORM := $(shell uname -s)
EXE :=
endif

PLAYER := $(CARGO) run --release --locked -q -p jodeldiplom --

.PHONY: all jodeldiplom diag clean-cache clean-diag clean test test-models bench-checks

# The player needs a GPU: a test that finds none fails (0 lets it skip).
JODEL_REQUIRE_GPU ?= 1
export JODEL_REQUIRE_GPU

# The models the player's setup fetched, and the songs it has prepared,
# are tested on: they are read from the player's data folder, which make
# test asks the player for (--data-folder: the folder its settings choose,
# else the system's place); JODEL_DATA names another. The tests only read
# there. A test whose model or song is not there skips; each skip is
# written to $(SKIPS) (JODEL_SKIPS) and listed after the run, the test and
# the file it wanted. JODEL_REQUIRE_MODELS=1 (make test
# JODEL_REQUIRE_MODELS=1) makes those skips failures, for a run that must
# cover everything.
SKIPS := $(CURDIR)/target/test-skips.txt

# The tests left out of make test (#[ignore]) fall into two groups:
#
# - real-checkpoint tests (make test-models): slow end-to-end runs over the
#   downloaded models (Gemma, FLUX.2, Qwen3-ASR, SHARP, InfiniSplat, DA3,
#   CLAP, footprints, and player/tests/story.rs);
# - timing measurements (make bench-checks): on a busy machine they would
#   fail for the load, and each wants a release build on an idle machine,
#   alone (jodel-gpu's vision::tests::matmul_rates, image::tests::matmul_rates,
#   separator::a_full_chunk_is_quick, jodel-playback's
#   warping::tests::eight_channels_along_a_map and
#   shift::tests::six_channels_shifted_and_two_read_along, and jodeldiplom's
#   deciding_a_flight_over_a_dense_song_takes_under_two_milliseconds and
#   the_dough_keeps_its_budget; PERFORMANCE.md has their numbers).

CPU_CRATES := -p durable -p jodel-dsp -p jodel-tensors -p jodel-lyrics \
	-p jodel-synth -p jodel-rhythm -p jodel-rhythm-tools -p jodel-output \
	-p jodel-playback -p jodel-testkit

all: jodeldiplom

jodeldiplom:
	$(CARGO) build --release --locked -p jodeldiplom
ifeq ($(PLATFORM),Darwin)
	bash player/macos/make-app.sh "$(RELEASE)/jodeldiplom" player/fonts \
		"$$($(CARGO) pkgid -p jodeldiplom | sed 's/.*[#@]//')" "$(RELEASE)"
	@echo "Built $(RELEASE)/Jodeldiplom.app (and $(RELEASE)/jodeldiplom)"
else
	@echo "Built $(RELEASE)/jodeldiplom$(EXE)"
endif

diag:
	$(PLAYER) --diag

clean-cache:
	$(PLAYER) --clean-cache

clean-diag:
	$(PLAYER) --clean-diag

clean: clean-cache clean-diag
	$(CARGO) clean

# Fast everyday suite: pure-CPU crates run in parallel, GPU-touching targets
# run one test at a time so GPU devices never overlap.
test:
	data="$${JODEL_DATA:-$$($(PLAYER) --data-folder)}" && \
	if [ -z "$$data" ]; then echo "no data folder from the player"; exit 1; fi && \
	echo "The player's data folder: $$data" && \
	mkdir -p "$(CURDIR)/target" && rm -f "$(SKIPS)" && \
	export JODEL_DATA="$$data" JODEL_SKIPS="$(SKIPS)" && \
	failed=0 && \
	{ $(CARGO) test --release --locked --no-fail-fast $(CPU_CRATES) || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-looks --lib || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodeldiplom --lib --test fast || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-looks --test main -- --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-gpu --features dev-tools -- --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodeldiplom --test gpu --test gpu_fonts -- --test-threads=1 || failed=1; } && \
	echo && \
	if [ -s "$(SKIPS)" ]; then \
		echo "Skipped, for what is not in the data folder (the player's setup"; \
		echo "fetches the models, the player prepares the songs it queues):"; \
		awk '!seen[$$0]++ { print "  " $$0 }' "$(SKIPS)"; \
	else echo "No test skipped."; fi && \
	exit $$failed

# Slow real-checkpoint tests (one test at a time; missing models fail).
test-models:
	data="$${JODEL_DATA:-$$($(PLAYER) --data-folder)}" && \
	if [ -z "$$data" ]; then echo "no data folder from the player"; exit 1; fi && \
	echo "The player's data folder: $$data" && \
	mkdir -p "$(CURDIR)/target" && rm -f "$(SKIPS)" && \
	export JODEL_DATA="$$data" JODEL_SKIPS="$(SKIPS)" JODEL_REQUIRE_MODELS=1 && \
	failed=0 && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-gpu \
		--lib -- asr::tests:: --ignored --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-gpu --features dev-tools \
		--test main --test footprints \
		-- --ignored --skip the_tokens_are_the_references --skip a_full_chunk_is_quick --test-threads=1 || failed=1; } && \
	{ JODEL_VISION_PRECISION=full $(CARGO) test --release --locked --no-fail-fast -p jodel-gpu \
		--test main -- vision:: sharp:: infinisplat:: clap::the_audio_embeddings_are_the_references --ignored --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodeldiplom \
		--test fast -- looks_songs:: --ignored --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodeldiplom \
		--test gpu -- story:: --ignored --test-threads=1 || failed=1; } && \
	exit $$failed

# Timing measurements: run on an idle machine, one test at a time.
bench-checks:
	failed=0 && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-gpu --lib \
		-- matmul_rates --ignored --nocapture --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-gpu --test main \
		-- a_full_chunk_is_quick --ignored --nocapture --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodel-playback --lib \
		-- --ignored --nocapture --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodeldiplom --lib \
		-- deciding_a_flight_over_a_dense_song_takes_under_two_milliseconds --ignored --nocapture --test-threads=1 || failed=1; } && \
	{ $(CARGO) test --release --locked --no-fail-fast -p jodeldiplom \
		--test gpu_fonts -- the_dough_keeps_its_budget --ignored --nocapture --test-threads=1 || failed=1; } && \
	exit $$failed
