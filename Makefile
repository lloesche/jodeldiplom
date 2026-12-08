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
#   make test                          every test of every crate, release,
#                                      one at a time (the GPU's tests may
#                                      not share it), on the models and the
#                                      songs in the player's data folder (a
#                                      missing GPU a failure, a missing
#                                      model or song a skip, listed at the
#                                      end); then the vision networks'
#                                      again in full precision
#
# Everything lands in target/release (or $CARGO_TARGET_DIR/release). The
# player's fonts come from player/fonts. rust-toolchain.toml picks Rust;
# CARGO picks another cargo, e.g. make CARGO="cargo +1.100.0".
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

.PHONY: all jodeldiplom diag clean-cache clean-diag clean test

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

# The tests left out of make test (#[ignore]) are timings, not checks: on
# a busy machine they would fail for the load, and each wants a release
# build on an idle machine, alone (cargo test --release ... -- --ignored
# --nocapture): the vision networks' and klein's matrix multiplies' rates
# (jodel-gpu's vision::tests::matmul_rates, image::tests::matmul_rates),
# and the stems' reading along a map and key shift (jodel-playback's
# warping::tests::eight_channels_along_a_map,
# shift::tests::six_channels_shifted_and_two_read_along; PERFORMANCE.md
# has their numbers).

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

# Both runs go on after a failure; the skips are listed either way (each
# once: the second run's are the first's again), and make test fails where
# a test failed.
test:
	data="$${JODEL_DATA:-$$($(PLAYER) --data-folder)}" && \
	if [ -z "$$data" ]; then echo "no data folder from the player"; exit 1; fi && \
	echo "The player's data folder: $$data" && \
	mkdir -p "$(CURDIR)/target" && rm -f "$(SKIPS)" && \
	export JODEL_DATA="$$data" JODEL_SKIPS="$(SKIPS)" && \
	failed=0 && \
	{ $(CARGO) test --workspace --release --locked --no-fail-fast -- --test-threads=1 \
		|| failed=1; } && \
	{ JODEL_VISION_PRECISION=full $(CARGO) test --release --locked -p jodel-gpu \
		--lib --test vision --test sharp --test infinisplat --test flash3d \
		-- --test-threads=1 || failed=1; } && \
	echo && \
	if [ -s "$(SKIPS)" ]; then \
		echo "Skipped, for what is not in the data folder (the player's setup"; \
		echo "fetches the models, the player prepares the songs it queues):"; \
		awk '!seen[$$0]++ { print "  " $$0 }' "$(SKIPS)"; \
	else echo "No test skipped."; fi && \
	exit $$failed
