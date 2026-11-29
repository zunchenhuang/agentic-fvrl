#!/usr/bin/env bash
# audit_home.sh start|check
#
# Verifies the folder contract: nothing should be written to the real $HOME
# (or /tmp, apart from Ray's short symlink) by project jobs.
#   start  -- drop a timestamp marker
#   check  -- list files under $HOME and /tmp newer than the marker; exit 1 if any
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=../env.sh
source "${here}/../env.sh"

real_home="${PROJ_REAL_HOME:-${HOME}}"
marker="${PROJ_TMP}/.audit_marker"

case "${1:-check}" in
  start)
    touch "${marker}"
    echo "audit marker set at $(date -Is) -> ${marker}"
    ;;
  check)
    [[ -f "${marker}" ]] || { echo "no marker; run: $0 start" >&2; exit 2; }
    report="${PROJ_RUNS}/audit/home-$(date +%Y%m%d-%H%M%S).txt"
    mkdir -p "$(dirname "${report}")"
    {
      # Shell history and ssh bookkeeping are interactive noise, not job output.
      find "${real_home}" -xdev -newer "${marker}" -type f \
        ! -path "${PROJ_ROOT}/*" \
        ! -name '.bash_history' ! -name '.lesshst' ! -name '.viminfo' \
        ! -path "${real_home}/.ssh/*" 2>/dev/null || true
      find /tmp -maxdepth 2 -newer "${marker}" -user "$(id -u)" \
        ! -name "prl-${USER:-u}-*" 2>/dev/null || true
    } | sort > "${report}"
    if [[ -s "${report}" ]]; then
      echo "FAIL: files written outside PROJ_ROOT since marker (see ${report}):"
      head -50 "${report}"
      exit 1
    fi
    echo "OK: nothing written outside PROJ_ROOT since marker (${report})"
    ;;
  *) echo "usage: $0 start|check" >&2; exit 2 ;;
esac
