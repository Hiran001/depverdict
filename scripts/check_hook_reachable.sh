#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
# Is the pre-commit hook git will actually execute the one that runs this
# project's gate?
#
# A hook file that is present and executable is not necessarily the one
# git runs. Only `core.hooksPath` decides: when it is set, git executes the
# pre-commit file in that directory and ignores `.git/hooks/`. A commit
# records nothing about which hook ran, so reachability is checked directly.
#
# The file git would run has to run scripts/verify.sh itself, or be a
# wrapper that hands off through `hv.originalHooksPath` to an executable
# hook that does. --selftest builds a throwaway repository for each state
# (direct, chained, no hand-off, dead end, not executable, no gate, absent)
# and confirms the exit status of each.
#
# Usage: check_hook_reachable.sh [--selftest]
# Exit:  0 reachable and it runs the gate, 1 not, 2 could not determine.
set -u
usage () { sed -n '2,20p' "$0"; }

check () {   # $1 = repository root
  local root="$1" hp target orig
  cd "$root" 2>/dev/null || { echo "  COULD NOT RUN: $root is not readable"; return 2; }
  git rev-parse --git-dir >/dev/null 2>&1 || { echo "  COULD NOT RUN: not a git repository"; return 2; }
  hp=$(git config --get core.hooksPath || true)
  if [ -z "$hp" ]; then
    # `--git-path hooks` is where git looks: the common directory's hooks,
    # which in a linked worktree is not under that worktree's own git
    # directory. It can be relative to the root this function is in.
    hp="$(git rev-parse --git-path hooks)"
    case "$hp" in /*) ;; *) hp="$root/$hp" ;; esac
    echo "  core.hooksPath is unset, so git uses $hp"
  else
    case "$hp" in /*) ;; *) hp="$root/$hp" ;; esac
    echo "  core.hooksPath -> $hp"
  fi
  target="$hp/pre-commit"
  [ -f "$target" ] || { echo "  FAIL: git would run $target and no such file exists"; return 1; }
  [ -x "$target" ] || { echo "  FAIL: $target is not executable, so git skips it silently"; return 1; }

  # Either the reachable file runs the gate itself, or it is a wrapper that
  # hands off to the file that does. A wrapper that does not hand off looks
  # the same in a directory listing, so both properties are read from the
  # text of the file: it is searched for `scripts/verify.sh` and for a
  # hand-off, and it is not executed.
  if command grep -q "scripts/verify.sh" "$target"; then
    echo "  ok: the reachable hook runs scripts/verify.sh itself"
    return 0
  fi
  orig=$(git config --get hv.originalHooksPath || true)
  if ! command grep -qE 'exec .*\$(proj|orig)|originalHooksPath' "$target"; then
    echo "  FAIL: $target neither runs scripts/verify.sh nor hands off to another hook."
    echo "        git runs this file and this project's gate never executes."
    return 1
  fi
  [ -n "$orig" ] || { echo "  FAIL: $target hands off via hv.originalHooksPath and that config is unset"; return 1; }
  case "$orig" in /*) ;; *) orig="$root/$orig" ;; esac
  echo "  the reachable hook is a wrapper, handing off to $orig/pre-commit"
  [ -x "$orig/pre-commit" ] || { echo "  FAIL: $orig/pre-commit is missing or not executable, so the handoff dead-ends"; return 1; }
  command grep -q "scripts/verify.sh" "$orig/pre-commit" \
    || { echo "  FAIL: $orig/pre-commit does not run scripts/verify.sh"; return 1; }
  echo "  ok: the wrapper hands off to a hook that runs scripts/verify.sh"
  return 0
}

selftest () {
  local T n=0 ok=0 v
  # Every arm runs git in a throwaway repository. A pre-commit hook gets
  # from git the variables naming the repository being committed (GIT_DIR
  # and GIT_INDEX_FILE, absolute in a linked worktree, GIT_WORK_TREE,
  # GIT_PREFIX), and with them set each of those git commands would act on
  # that repository. They are unset first, with the rest of git's own list
  # of the variables local to a repository.
  for v in GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE GIT_PREFIX \
           $(git rev-parse --local-env-vars 2>/dev/null); do
    unset "$v"
  done
  T=$(mktemp -d); trap 'rm -rf "$T"' RETURN
  arm () {   # $1 label, $2 setup function name, $3 expected exit
    n=$((n+1))
    local r="$T/r$n"; mkdir -p "$r"
    ( cd "$r" && git init -q . && mkdir -p scripts && printf '#!/bin/sh\nexit 0\n' > scripts/verify.sh && chmod +x scripts/verify.sh )
    "$2" "$r"
    local got; ( check "$r" >/dev/null 2>&1 ); got=$?
    if [ "$got" = "$3" ]; then ok=$((ok+1)); printf '  ok    %-56s exit %s\n' "$1" "$3"
    else printf '  WRONG %-56s expected %s got %s\n' "$1" "$3" "$got"; fi
  }
  own () { printf '#!/bin/sh\n./scripts/verify.sh\n' > "$1/.git/hooks/pre-commit"; chmod +x "$1/.git/hooks/pre-commit"; }
  chained () {
    own "$1"; mkdir -p "$1/.git/hv-hooks"
    printf '#!/bin/sh\nproj=$(git config hv.originalHooksPath)\nexec "$proj/pre-commit" "$@"\n' > "$1/.git/hv-hooks/pre-commit"
    chmod +x "$1/.git/hv-hooks/pre-commit"
    ( cd "$1" && git config core.hooksPath .git/hv-hooks && git config hv.originalHooksPath "$1/.git/hooks" )
  }
  broken_chain () {   # hooksPath points at a file that does not hand off
    own "$1"; mkdir -p "$1/.git/hv-hooks"
    printf '#!/bin/sh\n# shared gate only, no handoff\nexit 0\n' > "$1/.git/hv-hooks/pre-commit"
    chmod +x "$1/.git/hv-hooks/pre-commit"
    ( cd "$1" && git config core.hooksPath .git/hv-hooks && git config hv.originalHooksPath "$1/.git/hooks" )
  }
  dead_end () { chained "$1"; rm -f "$1/.git/hooks/pre-commit"; }
  not_exec () { own "$1"; chmod -x "$1/.git/hooks/pre-commit"; }
  no_gate ()  { printf '#!/bin/sh\nexit 0\n' > "$1/.git/hooks/pre-commit"; chmod +x "$1/.git/hooks/pre-commit"; }
  absent ()   { rm -f "$1/.git/hooks/pre-commit"; }
  # A linked worktree of a repository whose own hook runs the gate. git
  # runs the common directory's hook there, so it is reachable; the
  # worktree's own git directory holds no hooks.
  worktree () {
    own "$1"
    ( cd "$1" && git -c user.name=t -c user.email=t@t commit -q \
        --allow-empty --no-verify -m init \
      && git worktree add -q "$1.wt" 2>/dev/null )
  }
  arm_wt () {   # the check is run from the linked worktree
    n=$((n+1))
    local r="$T/r$n"; mkdir -p "$r"
    ( cd "$r" && git init -q . && mkdir -p scripts && printf '#!/bin/sh\nexit 0\n' > scripts/verify.sh && chmod +x scripts/verify.sh )
    worktree "$r"
    local got; ( check "$r.wt" >/dev/null 2>&1 ); got=$?
    if [ "$got" = "$2" ]; then ok=$((ok+1)); printf '  ok    %-56s exit %s\n' "$1" "$2"
    else printf '  WRONG %-56s expected %s got %s\n' "$1" "$2" "$got"; fi
  }

  arm "the project's own hook, reachable directly"        own        0
  arm "a wrapper that hands off to it"                   chained    0
  arm "a wrapper that does not hand off"                 broken_chain 1
  arm "a wrapper handing off to a file that is gone"     dead_end   1
  arm "a reachable hook that is not executable"          not_exec   1
  arm "a reachable hook that does not run the gate"      no_gate    1
  arm "no pre-commit hook at all"                        absent     1
  arm_wt "a linked worktree of a repository with its hook"            0
  echo
  echo "  selftest $ok of $n arms behaved as declared"
  [ "$ok" -eq "$n" ]
}

case "${1:-}" in
  --selftest) selftest; exit $? ;;
  -h|--help)  usage; exit 0 ;;
esac
check "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
exit $?
