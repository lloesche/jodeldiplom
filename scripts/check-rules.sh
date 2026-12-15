#!/usr/bin/env bash
# The project's rules that the compiler does not hold, checked over the
# tracked files:
#
# - the player is a single executable: no runtime source (`*/src/*.rs`)
#   launches another program (a `Command`, `CreateProcess`,
#   `ShellExecute`, `posix_spawn`); build scripts, tests and offline
#   experiments are outside those sources;
# - a word that stays out of this project is nowhere, in no file's text
#   (as it is in the working tree) and no file's name; binary files are
#   passed over (`git grep -I`), where its three letters turn up by chance
#   in random bytes;
# - every text file is stored with LF line endings (in the index: as it
#   is committed);
# - no Python file is tracked: the project is Rust throughout, its tools
#   (the weights' converters, the fixtures' maker) included;
# - no smoothstep in a shader (or the Rust writing one) has its numeric
#   edges reversed (undefined in WGSL);
# - no tracked .wgsl shader writes one lane of a vector by index (Apple's
#   GPUs may write the whole vector back: gpu/README.md, "Rules for
#   kernels"); the GPU probe's deliberately racy kernels are made as
#   text in gpu/src/probe/lanes.rs;
# - the game's conductor takes its exponentials, logarithms, powers and
#   circle functions from jodel_synth::maths (the same to the bit on every
#   platform), not the primitives' own, which the system's maths library
#   rounds differently on Windows, Linux and macOS (the synth itself is
#   held to it by its clippy.toml);
# - every workspace path cited in ARCHITECTURE.md (backtick-quoted crate/doc
#   paths and local markdown links) exists in the repository;
# - big source files are reported, not failed: over 1000 lines of code is
#   a question for review (split by concern where that helps), not a limit.
#
# That every file is written through the durable crate is clippy's to
# hold (clippy.toml's disallowed-methods).
#
# Run it from anywhere in the repository: `bash scripts/check-rules.sh`.
# It needs bash, git and the POSIX tools (awk, grep, sort, xargs), GNU or
# BSD: Linux, macOS, Git Bash on Windows. Exit status 1 if a rule fails.
set -u
# The POSIX tools come first: a Windows PATH can put System32's `sort` and
# `find` ahead of them.
PATH="/usr/bin:/bin:$PATH"

root=$(git rev-parse --show-toplevel) || exit 2
cd "$root" || exit 2
failed=0

fail() {
    printf 'FAIL: %s\n' "$*"
    failed=1
}

# git as the checks call it: paths printed as they are.
g() {
    git -c core.quotePath=false "$@"
}

# The word, spelled so that this file does not hold it.
word='m''q''a'

echo "== Single executable player"
# Build scripts, tests and offline experiments are outside runtime sources.
hits=$(g grep -nE 'process::(Command|\{[^}]*Command)|Command::new[[:space:]]*\(|CreateProcess[A-Z]|ShellExecute[A-Z]|posix_spawn' -- '*/src/*.rs')
case $? in
0)
    printf '%s\n' "$hits"
    fail "runtime code must not launch external programs"
    ;;
1) ;;
*) fail "git grep failed" ;;
esac

echo "== The word"
# git grep: 0 found, 1 nothing found, more an error.
hits=$(g grep -I -n -i -e "$word")
case $? in
0)
    printf '%s\n' "$hits"
    fail "the word is in the files above"
    ;;
1) ;;
*) fail "git grep failed" ;;
esac
if files=$(g ls-files); then
    if names=$(printf '%s\n' "$files" | grep -i -e "$word"); then
        printf '%s\n' "$names"
        fail "the word is in the file names above"
    fi
else
    fail "git ls-files failed"
fi

echo "== Line endings"
# `git ls-files --eol`: the index's endings first (`i/crlf`, `i/mixed`
# have a CR LF), the working tree's, the attributes, a tab, the path.
if eol=$(g ls-files --eol); then
    if crlf=$(printf '%s\n' "$eol" | grep -E '^i/(crlf|mixed)'); then
        printf '%s\n' "$crlf"
        fail "the files above are stored with CR LF line endings (want LF)"
    fi
else
    fail "git ls-files --eol failed"
fi

echo "== No Python"
# Any tracked .py file (its name alone; what it holds does not matter).
if files=$(g ls-files); then
    if py=$(printf '%s\n' "$files" | grep -E '\.py$'); then
        printf '%s\n' "$py"
        fail "the Python files above are tracked (write the tool in Rust)"
    fi
else
    fail "git ls-files failed"
fi

echo "== Shader lane writes"
# A store into one lane of a vector by index (`a[i][j] = v`, `a[i].x = v`)
# in any WGSL: on Apple's GPUs it may write the whole vector back, over
# what other invocations wrote to its other lanes (gpu/README.md, "Rules
# for kernels"). Shared arrays and buffers are f32s, written whole.
hits=$(g grep -n -E -e '\][[:space:]]*\[[^]]+\][[:space:]]*[-+*/]?=[^=]' \
    -e '\]\.[xyzw][[:space:]]*[-+*/]?=[^=]' -- '*.wgsl')
case $? in
0)
    printf '%s\n' "$hits"
    fail "the shader lines above write one lane of a vector (write f32s whole)"
    ;;
1) ;;
*) fail "git grep failed" ;;
esac

echo "== Conductor maths"
# What the conductor sends the synth is pinned to the bit on every platform
# (player/tests/moments.rs): its maths goes through jodel_synth::maths,
# never a primitive's own (`x.powf(y)`, `f64::sin(x)`). Its tests check
# with whatever maths they like.
maths='exp|exp2|exp_m1|ln|ln_1p|log|log2|log10|powf|sin|cos|tan|sin_cos|asin|acos|atan|atan2|sinh|cosh|tanh|asinh|acosh|atanh|cbrt|hypot|mul_add'
hits=$(g grep -n -E -e "\.($maths)\(" -e "f(32|64)::($maths)\b" -- \
    'player/src/sfx/conductor/*.rs' ':(exclude)player/src/sfx/conductor/tests.rs')
case $? in
0)
    printf '%s\n' "$hits"
    fail "the conductor lines above use the system's maths (use jodel_synth::maths)"
    ;;
1) ;;
*) fail "git grep failed" ;;
esac

echo "== Smoothstep edges"
# `smoothstep(e0, e1, x)` with its edges reversed (the first not below the
# second): undefined in WGSL (Metal gives garbage). A falling edge is
# `1.0 - smoothstep(lo, hi, x)`. Shaders are .wgsl files and the WGSL the
# Rust writes; their processor references follow suit. Only edges written
# as plain numbers are checked: one worked out (`r, r * 0.85`) is not seen
# here (docs/todo.md lists those left in the looks' passes).
found=$(g grep -n -o -E \
    'smoothstep\([[:space:]]*-?[0-9]+\.?[0-9]*[[:space:]]*,[[:space:]]*-?[0-9]+\.?[0-9]*[[:space:]]*,' \
    -- '*.rs' '*.wgsl')
case $? in
0)
    hits=$(printf '%s\n' "$found" |
        awk -F'[(,]' '{ if ($(NF - 2) + 0 >= $(NF - 1) + 0) print }')
    if [ -n "$hits" ]; then
        printf '%s\n' "$hits"
        fail "the smoothsteps above have their edges reversed (write 1.0 - smoothstep(lo, hi, x))"
    fi
    ;;
1) ;;
*) fail "git grep failed" ;;
esac

echo "== Doc paths"
# Every backtick-quoted repository path (player/..., gpu/src/..., docs/...,
# tests/..., etc., excluding globs and <placeholders>) and local markdown link
# in ARCHITECTURE.md and the workspace READMEs must exist on disk (either from
# the repo root or relative to the doc's folder).
if [ ! -f ARCHITECTURE.md ]; then
    fail "ARCHITECTURE.md is missing"
else
    missing=""
    for doc in ARCHITECTURE.md README.md */README.md; do
        [ -f "$doc" ] || continue
        dir=$(dirname "$doc")
        if refs=$(awk '
            {
                sub(/\r$/, "")
            }
            /^[[:space:]]*```/ {
                fence = !fence
                next
            }
            fence {
                next
            }
            {
                line = $0
                while (match(line, /`[^`]+`/)) {
                    tok = substr(line, RSTART + 1, RLENGTH - 2)
                    line = substr(line, RSTART + RLENGTH)
                    if (tok ~ /^(player|playback|gpu|lyrics|rhythm|output|synth|looks|dsp|tensors|durable|testkit|docs|scripts|tests)\// &&
                        tok !~ /[[:space:]*<>?()]/) {
                        print NR "\t" tok
                    }
                }
                line = $0
                while (match(line, /\]\([^)#]+/)) {
                    link = substr(line, RSTART + 2, RLENGTH - 2)
                    line = substr(line, RSTART + RLENGTH)
                    sub(/[[:space:]].*$/, "", link)
                    if (link != "" &&
                        link !~ /^(https?:|mailto:|#)/ &&
                        link !~ /[[:space:]*<>?]/) {
                        print NR "\t" link
                    }
                }
            }
        ' "$doc"); then
            if [ -n "$refs" ]; then
                doc_missing=$(printf '%s\n' "$refs" | while IFS="$(printf '\t')" read -r ln path; do
                    if [ ! -e "$path" ] && [ ! -e "$dir/$path" ]; then
                        printf '%s:%s: %s\n' "$doc" "$ln" "$path"
                    fi
                done)
                if [ -n "$doc_missing" ]; then
                    missing="${missing}${doc_missing}
"
                fi
            fi
        else
            fail "awk failed while checking $doc paths"
        fi
    done
    if [ -n "$missing" ]; then
        printf '%s' "$missing"
        fail "docs cite paths that do not exist"
    fi
fi

echo "== Big files (a question for review, not a failure)"
# Lines of code of each tracked source file: tests (a tests folder, a
# tests.rs) not counted, nor a file's `#[cfg(test)] mod tests` (its
# attributes too) and what follows it. Those over 1000, largest first; a
# notice each on GitHub.
g ls-files -z -- '*.rs' '*.wgsl' '*.sh' |
    xargs -0 awk '
        function done_file() { if (f != "" && n > 1000) printf "%6d  %s\n", n, f }
        FNR == 1 {
            done_file()
            f = FILENAME; n = 0; at = 0
            skip = (f ~ /(^|\/)tests\// || f ~ /(^|\/)tests\.rs$/)
            if (skip) f = ""
        }
        skip { next }
        # `#[cfg(test)]`, maybe more attributes, then `mod tests`: the
        # count ends before the first of them.
        /^#\[cfg\(test\)\]/ { if (!at) at = n + 1; n++; next }
        at && (/^#\[/ || /^[[:space:]]/ || /^\)\]/) { n++; next }
        at && /^(pub(\([a-z]+\))? )?mod tests/ { n = at - 1; skip = 1; next }
        { at = 0; n++ }
        END { done_file() }' |
    sort -rn |
    while read -r lines path; do
        printf '%6d  %s\n' "$lines" "$path"
        if [ -n "${GITHUB_ACTIONS:-}" ]; then
            printf '::notice file=%s::%s lines of code: a question for review\n' "$path" "$lines"
        fi
    done

if [ "$failed" -ne 0 ]; then
    echo "Some rules failed."
    exit 1
fi
echo "All rules hold."
