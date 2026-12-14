# archive_block.sh: archives a whole block of runs with injection.
#
# archive_session.sh reasons in single sessions: one folder, one manifest, one
# index row. A block is seven or twelve runs plus the head baseline, all of the
# same power-on, and what ties them together, that is being a single power-on,
# is exactly what must not be lost: it is the variable the whole design tries
# to control.
#
# So the block is archived as a unit, not run by run.
#
# What it does:
#   moves the block to $DATI/<environment>/blocchi/<date>_blocco<N>/
#   writes a NOTE.md with the table of the runs and the verdicts, if any
#   adds one row per block to $DATI/INDICE_BLOCCHI.tsv
#
# The raw traces move together with the rest: they are the only copy of the
# events and serve to redo the aggregation with different parameters without
# occupying the robot again. With --no-raw they stay where they are.
#
# Usage:
#   bash archive_block.sh ~/blocchi_robot/blocco1
#   bash archive_block.sh ~/blocchi_robot/blocco1 -n "first power-on"
#   bash archive_block.sh ~/blocchi/blocco10 --no-raw
#
# Launch it AFTER the post-processing and AFTER verify_run.py: the verdicts it
# finds go into NOTE.md, and without post-processing the cb_* columns are
# still all zero.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/machine_env.sh"
DATI="${DATI:-}"

RED=$'\033[0;31m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; BLD=$'\033[1m'; NC=$'\033[0m'
ok()   { echo "   ${GRN}ok${NC}   $*"; }
warn() { echo "   ${YEL}!${NC}    $*"; }
die()  { echo "${RED}STOP${NC} $*" >&2; exit 1; }
[ -n "$DATI" ] || die "DATI is not set: the local archive of the blocks, in the local file of the machines (example: robot/machine.example.env)"

BLOCCO_DIR=""; NOTA=""; SPOSTA_RAW=1
while [ $# -gt 0 ]; do
  case "$1" in
    -n|--nota) NOTA="$2"; shift 2 ;;
    --no-raw)  SPOSTA_RAW=0; shift ;;
    -*)        die "unknown option: $1" ;;
    *)         BLOCCO_DIR="$1"; shift ;;
  esac
done

[ -n "$BLOCCO_DIR" ] || die "the block folder is missing. Usage: bash archive_block.sh <folder>"
BLOCCO_DIR="$(cd "$BLOCCO_DIR" 2>/dev/null && pwd)" || die "folder not found"
# The name can contain the date (2026-09-18_blocco103): the number AFTER
# "blocco" is taken, not all the digits of the name.
NUM="$(basename "$BLOCCO_DIR" | sed -nE 's/.*blocco0*([0-9]+).*/\1/p')"
[ -n "$NUM" ] || NUM="$(basename "$BLOCCO_DIR" | tr -dc '0-9')"
[ -n "$NUM" ] || die "the folder name does not contain the block number"

RUN_DIRS=$(find "$BLOCCO_DIR" -mindepth 1 -maxdepth 1 -type d | sort)
[ -n "$RUN_DIRS" ] || die "no run inside $BLOCCO_DIR"

# ── Metadata: read from the runs, not guessed ──
# The placeholders "ignoto"/"ignota" end up in the destination path and in
# INDICE_BLOCCHI.tsv: they are kept as they were.
read -r HOST FP DATA N_RUN N_OK MIN_START MAX_END <<EOF
$(python3 - "$BLOCCO_DIR" <<'PYEOF'
import json, glob, sys
from pathlib import Path
b = Path(sys.argv[1])
host = fp = None
starts, ends, n, nok = [], [], 0, 0
for r in sorted(p for p in b.iterdir() if p.is_dir()):
    n += 1
    prov = r / "provenance_pre.json"
    if prov.is_file() and host is None:
        try:
            j = json.loads(prov.read_text())
            host = (j.get("host") or {}).get("hostname")
            fp = j.get("compatibility_fingerprint")
        except Exception:
            pass
    for si in glob.glob(str(r / "traces" / "session_*" / "session_info.json")):
        try:
            d = json.loads(Path(si).read_text())
            starts.append(d["start_time"])
            dur = d.get("duration_seconds") or 0
            ends.append((d["start_time"], dur))
        except Exception:
            pass
    al = r / "anomaly_log.json"
    if al.is_file():
        try:
            rec = json.loads(al.read_text())["anomalies"][0]
            if rec.get("return_code") == 0:
                nok += 1
        except Exception:
            pass
print(host or "ignoto", fp or "?",
      (min(starts)[:10] if starts else "ignota"),
      n, nok,
      (min(starts)[:19] if starts else "?"),
      (max(starts)[:19] if starts else "?"))
PYEOF
)
EOF

# ── Name of the environment: the variable AMBIENTE wins over the hostname ──
# The TIAGo simulation container runs with --network host, so the
# provenance reports the server's hostname and the block would end up under
# sim_<server>, indistinguishable from the Pro simulation. On the TIAGo the
# hostname is still TO BE CHECKED. Whoever archives declares the environment:
#   AMBIENTE=<folder>  bash archive_block.sh ~/blocchi/blocco60   (container)
#   AMBIENTE=<folder> bash archive_block.sh ~/blocchi/blocco70   (robot)
# Without AMBIENTE the behaviour is the one of before, line by line.
if [ -n "${AMBIENTE:-}" ]; then
  ORIGINE_AMBIENTE="variable AMBIENTE"
else
  case "$HOST" in
    tiago*|*pro*) AMBIENTE="robot_$HOST" ;;
    ignoto|"?")   AMBIENTE="ignoto" ;;
    *)            AMBIENTE="sim_$HOST" ;;
  esac
  ORIGINE_AMBIENTE="hostname from the provenance"
fi

# Destination: $DATI/<environment>/blocchi/<date>_blocco<N>, the scheme already
# in use for the folders of the TIAGo Pro and of the simulation laptop. The folders
# already in use are listed in ARCHIVE_ENVIRONMENTS of the local file of the
# machines: a different name passes anyway, but it is flagged, so a typo in the
# variable does not open a new folder in silence.
DEST="$DATI/$AMBIENTE/blocchi/${DATA}_blocco${NUM}"
case " ${ARCHIVE_ENVIRONMENTS:-} " in
  *" $AMBIENTE "*) ;;
  *)
                   [ "$ORIGINE_AMBIENTE" = "variable AMBIENTE" ] && [ ! -d "$DATI/$AMBIENTE" ] \
                     && warn "AMBIENTE=$AMBIENTE is not a name already in use under $DATI: check the spelling before going on" ;;
esac

echo
echo "${BLD}Archiving block $NUM${NC}"
echo "   from     : $BLOCCO_DIR"
echo "   to       : $DEST"
echo "   environ. : $AMBIENTE  (from $ORIGINE_AMBIENTE; hostname $HOST, fingerprint $FP)"
echo "   runs     : $N_RUN folders, $N_OK injections with outcome 0"
echo "   when     : from $MIN_START to $MAX_END"
echo "   size     : $(du -sh "$BLOCCO_DIR" | cut -f1)"
echo

[ -d "$DEST" ] && warn "the destination already exists: files will be added or overwritten"
mkdir -p "$DEST" || die "cannot create $DEST"

# ── Move ──
# mv is tried first, which on the same filesystem is instant even for tens of
# GB. If it fails the data are copied and checked before removing.
for r in $RUN_DIRS; do
  nome="$(basename "$r")"
  if [ "$SPOSTA_RAW" = "0" ]; then
    mkdir -p "$DEST/$nome"
    for f in $(find "$r" -type f ! -path "*/ctf/*" 2>/dev/null); do
      rel="${f#$r/}"; mkdir -p "$DEST/$nome/$(dirname "$rel")"
      cp -f "$f" "$DEST/$nome/$rel"
    done
    ok "$nome (without raw trace)"
  elif mv "$r" "$DEST/$nome" 2>/dev/null && [ ! -e "$r" ]; then
    ok "$nome"
  elif [ -d "$DEST/$nome" ] \
       && [ "$(du -sb "$DEST/$nome" | cut -f1)" = "$(du -sb "$r" | cut -f1)" ]; then
    # Across different disks mv copies and then deletes: if the deletion fails
    # it exits with an error even though it copied everything, and a fallback
    # cp would end up INSIDE the folder already written (6 GB nesting, it
    # happened in archive_session.sh). Complete destination: only the
    # original is removed.
    rm -rf "$r"; ok "$nome (copy already complete, original removed)"
  else
    rm -rf "$DEST/$nome.parziale"
    if cp -a "$r" "$DEST/$nome.parziale" \
       && [ "$(du -sb "$DEST/$nome.parziale" | cut -f1)" = "$(du -sb "$r" | cut -f1)" ]; then
      rm -rf "$DEST/$nome" && mv "$DEST/$nome.parziale" "$DEST/$nome" && rm -rf "$r"
      ok "$nome (copied and verified)"
    else
      rm -rf "$DEST/$nome.parziale"; warn "$nome: copy failed, it stays in $r"
    fi
  fi
done
[ -f "$BLOCCO_DIR/INDICE.tsv" ] && cp -f "$BLOCCO_DIR/INDICE.tsv" "$DEST/" && ok "INDICE.tsv"
# The loop took only *.log and *.csv, and left behind
# ambiente_<n>.txt, rete_<n>.txt, rviz_<n>.txt, piano_posizione.tsv,
# diario_fasi.tsv and stato_pila_baseline.json, that is the declared
# environment, the network, the cost of RViz and the THREE DRAWS of the
# anti-position protocol. They are the proof of how the block was launched:
# without them, the block enters the archive without its seed. Seen while
# archiving 173.
# And right after: *.md was missing too, that is the NOTE.md written
# by hand on the robot at the end of the recording. Without it, the script did
# not copy it, found the destination without NOTE.md and wrote its automatic
# version there: the field note of 174 and 175 stayed in the landing area.
# Recovered by hand; from here on the file travels. The destination NOTE.md is
# NEVER overwritten (see the check further down), so the hand-written note wins.
for f in "$BLOCCO_DIR"/*.log "$BLOCCO_DIR"/*.csv "$BLOCCO_DIR"/*.txt \
         "$BLOCCO_DIR"/*.tsv "$BLOCCO_DIR"/*.json "$BLOCCO_DIR"/*.md; do
  [ -e "$f" ] && cp -f "$f" "$DEST/" && ok "$(basename "$f")"
done

# ── Cohabitation sentinel, arm B ──
# It is launched HERE, on the block already moved: it is the last point where
# the data pass from one hand to another, and it comes after the post
# processing and after verify_run.py, that is where the verdicts to put into
# NOTE.md are collected. It writes a coabitazione.json next to every run, so
# the archive carries it along even when somebody looks at the CSVs six months
# from now.
#
# It rejects nothing and throws nothing away: a cohabited recording stays, it
# is marked. The reason: the false alarms
# of the baselines of blocks 19 and 20 are exogenous load on the recording
# laptop, not nodes gone mad and not flaws of the method.
SENT="$SCRIPT_DIR/cohabitation_sentinel.py"
SENT_TABELLA=""
if [ -f "$SENT" ]; then
  SENT_OUT="$(python3 "$SENT" --verifica "$DEST" --silenzioso 2>&1)"
  SENT_RC=$?
  echo "$SENT_OUT" | sed 's/^/   /'
  SENT_TABELLA="$SENT_OUT"
  case "$SENT_RC" in
    0) ok "cohabitation sentinel: all runs quiet" ;;
    1) warn "cohabitation sentinel: one or more SUSPECT runs" ;;
    2) warn "cohabitation sentinel: one or more COHABITED runs (exogenous load)" ;;
    # 4: the machine ran out of memory (statsdcc at 27 GB in
    # blocks 23 and 26 of the Pro). The run is marked in REGISTRO_RACCOLTA.md.
    4) warn "cohabitation sentinel: one or more CONTAMINATED runs (memory exhausted, see the summary and coabitazione.json)" ;;
    *) warn "cohabitation sentinel: could not judge" ;;
  esac
else
  warn "cohabitation_sentinel.py not found next to this script"
fi

# ── NOTE.md ──
# The verdict of every run is derived from the files, not from the memory of
# whoever archives: two weeks from now nobody remembers which run was good.
# The text of NOTE.md is a file the archive keeps: it is written as it always
# was (only the commands to rerun point to the current files).
if [ ! -f "$DEST/NOTE.md" ]; then
  {
    echo "# Blocco $NUM — $DATA su $HOST"
    echo
    echo "Fingerprint \`$FP\`. Un blocco e' UNA accensione: le run qui dentro condividono lo stesso avvio del robot, e questo e' il motivo per cui stanno insieme. Confrontarle con run di un altro blocco significa attraversare anche la variabilita' fra accensioni, che e' il confondente principale della campagna."
    echo
    echo "$N_RUN cartelle, $N_OK iniezioni con codice di uscita 0."
    echo
    [ -n "$NOTA" ] && { echo "$NOTA"; echo; }
    echo "## Le run"
    echo
    if [ -f "$DEST/INDICE.tsv" ]; then
      echo '```'
      column -t -s$'\t' "$DEST/INDICE.tsv" 2>/dev/null || cat "$DEST/INDICE.tsv"
      echo '```'
      echo
    fi
    echo "## Verdetti"
    echo
    echo "Rilancia in qualsiasi momento:"
    echo
    echo '```'
    echo "python3 robot/verify_run.py $DEST/*/"
    echo '```'
    echo
    if [ -n "$SENT_TABELLA" ]; then
      echo "## Coabitazione della macchina di registrazione"
      echo
      echo "Verdetto della sentinella al momento dell'archiviazione (soglie a priori del 2026-08-14, dai blocchi puliti 15-18). Una run COABITATA non si butta: si marchia, e la contaminazione va dichiarata quando quella run entra in un conteggio di falsi allarmi. Il dettaglio per run sta in coabitazione.json dentro ogni cartella."
      echo
      echo '```'
      echo "$SENT_TABELLA"
      echo '```'
      echo
      echo "Rilancia in qualsiasi momento:"
      echo
      echo '```'
      echo "python3 robot/cohabitation_sentinel.py --verifica $DEST"
      echo '```'
      echo
    fi
    echo "## Da riempire a mano"
    echo
    echo "Cosa e' successo che nessuno strumento registra: chi era in stanza, un rumore, il robot che ha fatto qualcosa di strano, un riavvio non previsto. Sono le etichette che a L3 servono e che dai dati non si ricavano."
  } > "$DEST/NOTE.md"
  ok "NOTE.md"
fi

# A note containing a newline or a tab breaks the TSV: the row splits in two
# and the index becomes unreadable by column. It happens easily, because the
# note is passed on the command line and terminals break long pastes. Verified
# on block 3.
NOTA="$(printf '%s' "$NOTA" | tr '\n\t' '  ')"

# ── Block index ──
IDX="$DATI/INDICE_BLOCCHI.tsv"
[ -f "$IDX" ] || printf 'data\tblocco\tambiente\tfingerprint\trun\tiniezioni_ok\tcartella\tnota\n' > "$IDX"
grep -v "	${DEST#$DATI/}	" "$IDX" > "$IDX.tmp" 2>/dev/null || cp "$IDX" "$IDX.tmp"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$DATA" "$NUM" "$HOST" "$FP" "$N_RUN" "$N_OK" "${DEST#$DATI/}" "$NOTA" >> "$IDX.tmp"
mv "$IDX.tmp" "$IDX"
ok "index updated: $IDX"

rmdir "$BLOCCO_DIR" 2>/dev/null && ok "source folder removed"

echo
echo "${BLD}Done.${NC} $(du -sh "$DEST" | cut -f1) in $DEST"
echo "   Write two lines in $DEST/NOTE.md while you still remember."
