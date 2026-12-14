#!/usr/bin/env bash
# archive_session.sh: puts a collected session in its final place.
#
# WHY IT EXISTS
#   Sessions are born scattered: a folder on the robot, a copy on an external
#   disk, one on the server after the analysis. After three days nobody knows
#   which one is the good one, and after six months nobody even knows what they
#   contained. This script gathers them all in a single tree, with a readable
#   name and an index that updates itself.
#
# WHAT IT ARCHIVES
#   Everything needed, in one place:
#     aggregated.csv          the data, with psutil AND trace columns
#     aggregated_psutil_only/ the pre-analysis backups, to be able to recompute
#     session_info.json       t0, config, discovered nodes
#     manifest.json           fingerprint, verdicts, ground truth
#     activity.json           the phases with their timestamps
#     provenance_*.json       hardware, simulator, versions
#     collector.log.gz        the log, compressed
#     NOTE.md                 to fill in by hand: what the robot was doing
#
#     ctf/                    the raw LTTng trace, moved here
#
#   The raw trace is MOVED into the archive, not left where it was: it weighs
#   GBs, but keeping it elsewhere means losing it. If it is on the same disk the
#   move is instant. With --no-raw it stays where it is and the index notes the
#   original path.
#
# USAGE
#   bash archive_session.sh <session_folder> [-d <data_folder>] [-n "note"]
#
#   bash archive_session.sh ~/robot_sessions/session_B_20260729_072033
#   bash archive_session.sh ~/robot_sessions/session_B_* -n "gripper 0.065/0.005, me in the room"
#   bash archive_session.sh ~/robot_sessions/session_B_* --no-raw    # do not move the CTF
#
# WHERE IT ENDS UP
#   $DATI/<environment>/<date>_<session>_<description>/
#   plus one row in $DATI/INDICE.tsv

set -uo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/machine_env.sh"
DATI="${DATI:-}"
NOTA=""
RUN=""
SPOSTA_RAW=1

while [ $# -gt 0 ]; do
  case "$1" in
    -d|--dati) DATI="$2"; shift 2 ;;
    -n|--nota) NOTA="$2"; shift 2 ;;
    --no-raw)  SPOSTA_RAW=0; shift ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) RUN="$1"; shift ;;
  esac
done

RED=$'\033[0;31m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; BLD=$'\033[1m'; NC=$'\033[0m'
ok()   { echo "   ${GRN}ok${NC}   $*"; }
warn() { echo "   ${YEL}!${NC}    $*"; }
die()  { echo "${RED}STOP${NC} $*" >&2; exit 1; }
[ -n "$DATI" ] || die "DATI is not set: the local archive of the blocks, in the local file of the machines (example: robot/machine.example.env)"

[ -n "$RUN" ] || die "the session folder is missing. Usage: bash archive_session.sh <folder>"
RUN="$(cd "$RUN" 2>/dev/null && pwd)" || die "folder not found"
[ -f "$RUN/manifest.json" ] || die "$RUN does not look like a session: manifest.json is missing"

SESS_DIR="$(ls -dt "$RUN"/traces/session_* 2>/dev/null | head -1)"
[ -n "$SESS_DIR" ] || die "traces/session_* is missing inside $RUN"

# ── Metadata: read from the files, not guessed from the name ──
read -r LETTERA DESCR HOST FP DURATA MODE RIGHE FINESTRE NODI CB DUP <<EOF
$(python3 - "$RUN" "$SESS_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
run, sess = Path(sys.argv[1]), Path(sys.argv[2])
m = json.loads((run / "manifest.json").read_text())
info = {}
p = sess / "session_info.json"
if p.is_file():
    info = json.loads(p.read_text())
d = m.get("data") or {}
scen = (m.get("scenario") or "").replace("session_", "").replace("_", "-")
print(m.get("session") or "?",
      scen or "?",
      (info.get("config", {}) or {}).get("session_name", "?") and
      (json.loads((run / "provenance_pre.json").read_text()).get("host", {}) or {}).get("hostname", "?")
      if (run / "provenance_pre.json").is_file() else "?",
      m.get("compatibility_fingerprint") or "?",
      round((info.get("duration_seconds") or 0) / 60.0, 1),
      info.get("capture_mode") or "live",
      d.get("rows") or 0,
      d.get("windows") or 0,
      d.get("nodes") or 0,
      d.get("rows_with_cb_count") or 0,
      d.get("duplicate_rows") if d.get("duplicate_rows") is not None else "?")
PYEOF
)
EOF

# The cb_* columns of the manifest are those from BEFORE the offline analysis:
# if the session is in disk mode, the real number is counted on the final CSV.
# The placeholders "ignota"/"ignoto" end up in the destination path and in
# INDICE.tsv: they are kept as they were.
CSV="$SESS_DIR/aggregated_000.csv"
if [ -f "$CSV" ]; then
  CB_REALE="$(awk -F, 'NR>1 && $6+0>0 {n++} END {print n+0}' "$CSV")"
  RIGHE_REALE="$(( $(wc -l < "$CSV") - 1 ))"
else
  CB_REALE="$CB"; RIGHE_REALE="$RIGHE"
fi

DATA="$(python3 -c "
import json,sys
from pathlib import Path
p = Path('$SESS_DIR/session_info.json')
print(json.loads(p.read_text())['start_time'][:10] if p.is_file() else 'ignota')")"

# ── Name of the environment: the variable AMBIENTE wins over the hostname ──
# In the simulation container of the TIAGo (--network host) the provenance
# reports the server's hostname, and on the TIAGo the hostname is still TO BE
# CHECKED. Whoever archives declares the environment:
#   AMBIENTE=<folder>  bash archive_session.sh <session>   (container)
#   AMBIENTE=<folder> bash archive_session.sh <session>   (robot)
# Without AMBIENTE the behaviour is the one of before, line by line.
if [ -n "${AMBIENTE:-}" ]; then
  ORIGINE_AMBIENTE="variable AMBIENTE"
else
  case "$HOST" in
    tiago*|*pro*) AMBIENTE="robot_$HOST" ;;
    ?|ignota)     AMBIENTE="ignoto" ;;
    *)            AMBIENTE="sim_$HOST" ;;
  esac
  ORIGINE_AMBIENTE="hostname from the provenance"
fi

# Destination: $DATI/<environment>/<date>_<session>_<description>, the scheme
# already in use for the folders of the TIAGo Pro and of the simulation laptop (the sessions sit
# next to the blocchi/ folder of the same environment, not inside it). The
# folders already in use are listed in ARCHIVE_ENVIRONMENTS of the local file of
# the machines; a different name passes anyway but is flagged, so a typo does not
# open a new folder in silence.
DEST="$DATI/$AMBIENTE/${DATA}_${LETTERA}_${DESCR}"
case " ${ARCHIVE_ENVIRONMENTS:-} " in
  *" $AMBIENTE "*) ;;
  *)
                   [ "$ORIGINE_AMBIENTE" = "variable AMBIENTE" ] && [ ! -d "$DATI/$AMBIENTE" ] \
                     && warn "AMBIENTE=$AMBIENTE is not a name already in use under $DATI: check the spelling before going on" ;;
esac

# ANTI-COLLISION GUARD. Two sessions of the same type on the same
# day produce the same name, and the old "warn and overwrite" MERGED the two D
# sessions: side files of the first one lost, traces nested one inside
# the other. If the destination exists, the name takes the _HHMM suffix of the
# session start time: no more silent merges.
if [ -d "$DEST" ]; then
  ORA_SUFF="$(basename "$SESS_DIR" | grep -oE '[0-9]{6}$' | cut -c1-4)"
  [ -z "$ORA_SUFF" ] && ORA_SUFF="$(date +%H%M)"
  DEST="${DEST}_${ORA_SUFF}"
  warn "destination already exists: using ${DEST##*/} (anti-collision guard)"
  [ -d "$DEST" ] && die "${DEST##*/} exists too: solve it by hand, no overwriting"
fi

echo
echo "${BLD}Archiving session $LETTERA${NC}"
echo "   from     : $RUN"
echo "   to       : $DEST"
echo "   environ. : $AMBIENTE  (from $ORIGINE_AMBIENTE; hostname $HOST, fingerprint $FP)"
echo "   length   : ${DURATA} min, $FINESTRE windows, $NODI nodes"
echo "   data     : $RIGHE_REALE rows, $CB_REALE with callbacks, mode $MODE"
echo

[ -d "$DEST" ] && warn "the destination already exists: the files will be overwritten"
mkdir -p "$DEST/aggregated_psutil_only" || die "cannot create $DEST"

# ── Copy ──
cp -f "$CSV" "$DEST/aggregated.csv" 2>/dev/null && ok "aggregated.csv"
n=0
for f in "$SESS_DIR"/aggregated_*.psutil_only; do
  [ -e "$f" ] || continue
  cp -f "$f" "$DEST/aggregated_psutil_only/" && n=$((n+1))
done
[ "$n" -gt 0 ] && ok "$n psutil backups"

for f in session_info.json; do
  [ -f "$SESS_DIR/$f" ] && cp -f "$SESS_DIR/$f" "$DEST/" && ok "$f"
done
for f in manifest.json activity.json provenance_pre.json provenance_post.json hri_presence.jsonl; do
  [ -f "$RUN/$f" ] && cp -f "$RUN/$f" "$DEST/" && ok "$f"
done
for f in collector.log orchestrator.log; do
  [ -f "$RUN/$f" ] && gzip -c "$RUN/$f" > "$DEST/$f.gz" && ok "$f.gz"
done

# ── Lab note: the piece no tool derives ──
# The text of NOTE.md is a file the archive keeps: it is written as it always was.
if [ ! -f "$DEST/NOTE.md" ]; then
  {
    echo "# $DATA — sessione $LETTERA su $HOST"
    echo
    echo "Fingerprint: \`$FP\`. Confrontabile solo con sessioni che hanno lo stesso."
    echo
    echo "Traccia grezza CTF: \`ctf/\` in questa stessa cartella. Serve solo a"
    echo "rifare l'aggregazione con parametri diversi; si puo' cancellare, ma allora"
    echo "quei dati non si recuperano piu' senza rioccupare il robot."
    echo
    echo "## Cosa e' successo davvero"
    echo
    [ -n "$NOTA" ] && echo "$NOTA" && echo
    echo "Da riempire a mano: cosa faceva il robot, chi e' entrato nella stanza, ogni"
    echo "evento non programmato. Sono le etichette di regime che a L3 servono e che"
    echo "nessuno strumento ricava dai dati."
    echo
    echo "## Anomalie note"
    echo
    echo "Niente di segnalato."
  } > "$DEST/NOTE.md"
  ok "NOTE.md (to fill in)"
fi

# ── Raw trace ──
# It sits in the archive together with the rest: it is the only copy of the
# events, and serves to redo the aggregation with different parameters without
# occupying the robot again. The RAW_DEST texts go into INDICE.tsv and are kept
# as they were.
RAW_DEST="$SESS_DIR/ctf"
if [ -d "$SESS_DIR/ctf" ] && [ "$SPOSTA_RAW" = "1" ]; then
  RAW_SZ="$(du -sh "$SESS_DIR/ctf" | cut -f1)"
  A="$(du -sb "$SESS_DIR/ctf" | cut -f1)"
  if mv "$SESS_DIR/ctf" "$DEST/ctf" 2>/dev/null && [ ! -e "$SESS_DIR/ctf" ]; then
    RAW_DEST="$DEST/ctf"
    ok "raw trace moved ($RAW_SZ)"
  elif [ -d "$DEST/ctf" ] && [ "$(du -sb "$DEST/ctf" | cut -f1)" = "$A" ]; then
    # Across different disks mv COPIES and then deletes: if the deletion fails
    # it exits with an error even though it copied everything. this
    # case nested a second 6.3 GB copy inside the first (cp into a folder that
    # already existed). If the destination is complete, only the original is
    # removed here: never a second copy.
    rm -rf "$SESS_DIR/ctf"
    RAW_DEST="$DEST/ctf"
    ok "raw trace already fully copied ($RAW_SZ): original removed"
  else
    # Explicit copy into a NEW folder, check, and only then rename: this way a
    # cp can never end up inside a destination already populated.
    warn "direct move failed, copying ($RAW_SZ, it may take a while)"
    rm -rf "$DEST/ctf.parziale"
    if cp -a "$SESS_DIR/ctf" "$DEST/ctf.parziale"; then
      B="$(du -sb "$DEST/ctf.parziale" | cut -f1)"
      if [ "$A" = "$B" ]; then
        rm -rf "$DEST/ctf" && mv "$DEST/ctf.parziale" "$DEST/ctf"
        rm -rf "$SESS_DIR/ctf"; RAW_DEST="$DEST/ctf"; ok "raw trace copied and verified"
      else
        warn "different sizes ($A vs $B): leaving the original in place"
        rm -rf "$DEST/ctf.parziale"
        RAW_DEST="$SESS_DIR/ctf"
      fi
    else
      rm -rf "$DEST/ctf.parziale"
      warn "copy failed: the trace stays in $SESS_DIR/ctf"
    fi
  fi
elif [ -d "$SESS_DIR/ctf" ]; then
  warn "raw trace left in $SESS_DIR/ctf (--no-raw)"
elif [ -d "$DEST/ctf" ]; then
  # Already archived by a previous pass. Without this branch a second round
  # would rewrite the index row with "no trace", and whoever reads the index to
  # decide what to delete would throw away the only copy.
  RAW_DEST="$DEST/ctf"
  ok "raw trace already in the archive ($(du -sh "$DEST/ctf" | cut -f1))"
else
  RAW_DEST="(nessuna: sessione in modalita' live)"
fi

# A note containing a newline or a tab breaks the TSV: the row splits in two
# and the index becomes unreadable by column. It happens easily, because the
# note is passed on the command line and terminals break long pastes. Verified
# on block 3.
NOTA="$(printf '%s' "$NOTA" | tr '\n\t' '  ')"

# ── Index ──
IDX="$DATI/INDICE.tsv"
if [ ! -f "$IDX" ]; then
  printf 'data\tsessione\tambiente\tfingerprint\tdurata_min\tfinestre\tnodi\trighe\trighe_cb\tmodo\tcartella\ttraccia_grezza\tnota\n' > "$IDX"
fi
# Replaces the row if the session had already been archived.
grep -v "	${DEST#$DATI/}	" "$IDX" > "$IDX.tmp" 2>/dev/null || cp "$IDX" "$IDX.tmp"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$DATA" "$LETTERA" "$HOST" "$FP" "$DURATA" "$FINESTRE" "$NODI" \
  "$RIGHE_REALE" "$CB_REALE" "$MODE" "${DEST#$DATI/}" "$RAW_DEST" "$NOTA" \
  >> "$IDX.tmp"
mv "$IDX.tmp" "$IDX"
ok "index updated: $IDX"

echo
echo "${GRN}Done.${NC} $(du -sh "$DEST" | cut -f1) in $DEST"
echo "   Write two lines in $DEST/NOTE.md while you still remember."
