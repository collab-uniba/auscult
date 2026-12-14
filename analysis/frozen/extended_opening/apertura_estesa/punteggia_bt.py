#!/usr/bin/env python3
"""Punteggio dai modelli salvati di banco_tutto (B1_lgbm e C5_tcn) per l'apertura estesa (pacchetto 5, 25/11/2026).

Piano del test esteso, sezioni 3.3, 4.3, 5.5 e pacchetto 5; emendamento del 25/11, E4. Un processo per voce, dataset e
ripetizione. Carica i modelli salvati elencati in AE/modelli/modelli_bt.json (percorso esplicito e sha256), rifa' la
cella del lancio con il codice modificato di banco_tutto (BT/ambiente/codice_banco_tutto, BANCO_CARICA_MODELLO: niente
addestramento, controllo delle impronte dei dati d'addestramento) e fa entrare le run richieste dalla «strada delle
run chiuse»: come giudicate col fold «S», al posto delle run del fold di prova (in prova) o accanto alle run di
sviluppo (col sigillo). In prova su L_tre il modello e' con D3 come quello vero; --prova-senza-d3 sceglie il modello
di prova senza D3, come il lancio, per la prova T4 contro la classifica (col sigillo e' vietato). Scrive:
  --out     un npz nel formato del lancio. Non supervisionato (C5): le righe di sviluppo dal file di sviluppo al bit piu'
            le righe delle run richieste (comune_esteso.unisci_col_lancio). Supervisionato (B1): le sole run
            richieste, con fold_addestramento e supervisionato vero. Nell'info, oltre alle chiavi del lancio:
            d3_escluse, modello_sha256 ({file: sha256} dei semi), file_sviluppo_sha256 (None per B1),
            tutti_meno_t (per B1: i cinque file di taratura dell'elenco), punteggia_bt (impronte e modo).
  --esito   un JSON con le run richieste, punteggiate e NON punteggiate col motivo, i controlli fatti e le impronte.

Voci (lista v3, secondo emendamento E6): le configurazioni C5_tcn_max_ins@L_tre e B1_lgbm@L_tre, su L_tre. Quale voce
della lista le usa NON e' scritto qui: --voce N si legge da AE/voci_estese.json (comune_esteso.voce_estesa, sha256 della
tabella e della LISTA controllati). Con la v3 C5_tcn_max_ins@L_tre serve due voci e B1_lgbm@L_tre tre (regole S e K36:
la regola e' del giudizio, il file e' lo stesso). B1_lgbm per macchina e B1_lgbm@L_238_pro non sono piu' nella lista: i
loro modelli restano dove sono, in modelli_bt.json sono segnati «non usato dalla lista v3», e il modulo li rifiuta.

Riallineamento alla lista v3 (25/11/2026, 13:25; terzo emendamento, E12; copia di prima in
apertura_estesa/prima_del_riallineamento_v3/punteggia_bt.py, sha256 4ad66b61..., diff in
apertura_estesa/diff/riallineamento_v3__punteggia_bt.py.diff). Cambiato: (1) il dizionario VOCI coi numeri della v2 e'
sostituito da CONFIGURAZIONI (per configurazione) e da voce_della_lista, che legge la voce dalla tabella e si ferma se
tabella e modulo non concordano (configurazione, dataset, ripetizioni, supervisionato); (2) B1 per macchina e
B1@L_238_pro rifiutati con un messaggio che lo dice; (3) l'elenco dei modelli deve essere scritto sulla v3 (lista e
tabella delle voci con gli sha256 di comune_esteso) e la voce scelta deve essere «nella_lista_v3» con le voci della
tabella; si sceglie per configurazione, dataset e ripetizione; (4) --voci FILE solo in prova (sha256 fissato comunque);
(5) BANCO_TUTTI_I_FOLD e RB_PASSI ereditate rifiutate; (6) un SystemExit con un messaggio (per esempio dalle verifiche di
comune_esteso) esce con 2 come i FERMO del modulo; (7) nell'info e nell'esito la voce letta e lo sha256 della tabella.
Le costanti TOLL_C5_Q99 e TOLL_C5_SPEARMAN non sono toccate (terzo emendamento, E11).

Correzione dopo la revisione indipendente (25/11/2026, 16:25; copia di prima in
apertura_estesa/prima_delle_correzioni_revisione/punteggia_bt.py, sha256 8f67bdbc..., diff in
apertura_estesa/diff/correzioni_revisione__punteggia_bt.py.diff): (R2, revisione A difetto 4) col sigillo lo sha256
dell'elenco dei modelli si confronta con la voce del sigillo sotto il nome modelli_bt.json (test_esteso.modelli
["modelli_bt.json"]), non con tutti i valori: un --modelli che non e' modelli_bt.json non passa.

Modi.
  prova    nessun sigillo, nessuna run chiusa: le run richieste sono run di sviluppo di UN fold K; il modello e' quello
           di prova dell'elenco (sezione prove_modelli) addestrato su tutti i fold meno K; tutte le run del fold K
           escono dal dataset e rientrano solo quelle richieste, dalla strada delle run chiuse. In piu' la prova T1:
           le righe delle run richieste contro il file scritto dal processo dell'addestramento, al bit.
  sigillo  SOLO dentro l'apertura estesa: --sigillo SIGILLO_ESTESO.json verificato (comune_esteso.
           verifica_sigillo_esteso), richiedi_estesa_in_corso, l'elenco dei modelli col sha256 sigillato, le run
           richieste fra le run chiuse del dataset (comune_esteso.run_del_test), SIGILLO_LANCIO messo qui.

Controlli (rilievi 2, 3, 5, 6 e 9 della revisione del 24/11, emendamento E4), tutti prima di punteggiare:
  - ogni file di modello: sha256 uguale all'elenco e al suo .json; dataset, fold, ripetizione, modello giusti; i semi
    esattamente 2r e 2r+1 (salvati spaiati rifiutati);
  - L_tre: elenco D3 obbligatorio, sha256 fd4c3e79..., e le run tolte nel .json del modello uguali alle quattro della
    regola (un salvato di L_tre senza D3 si rifiuta); gli altri dataset: nessuna run tolta;
  - nessuna run richiesta fra le run d'addestramento del salvato, nessuna sua accensione fra le accensioni
    d'addestramento (in prova vale lo stesso: il modello di prova non ha visto il fold K);
  - codice: le quattro impronte md5 del .json (banco_misure, script, i_varianti_ingresso, percorsi_banco) uguali a
    quelle del processo che ricarica, controllate dentro carica_modello; i file modificati di BT uguali a
    BT/SHA256SUMS.txt; a fine corsa ogni modulo caricato da orchestratore, banco, agnostico_N o dal repo uguale al
    file della copia di BT con cui si e' addestrato (md5_codice, l'impronta ricorsiva, non si confronta: nel processo
    senza guardia descrive il codice vivo e non la copia; si scrive nell'esito).
C5 sulla GPU: le righe di sviluppo rifatte devono tornare col file di sviluppo al bit o nella tolleranza di
comune_esteso; se non tornano solo perche' il Pool cambia composizione (righe diverse all'ultima cifra), valgono nella
tolleranza GPU scritta qui sotto (TOLL_C5_*), quella della prova T2 (piano 5.5 e 5.7); il file d'uscita porta comunque
le righe di sviluppo del file di sviluppo al bit.
Run non punteggiate (regola 7.12 come TF/corsie_test.py): un errore di dato (comune_esteso.e_errore_di_dato) su una run
richiesta la fa uscire col motivo e la corsia si rifa' senza di lei; ogni altro errore, o un errore su una run di
sviluppo, ferma (uscita diversa da 0, nessun --out). In prova il fallimento si forza con TEST_ESTESO_FORZA_FALLIMENTO.

Uso (prova):
  $V -I -B punteggia_bt.py --voce N --dataset L_tre --ripetizione 0 --run-elenco RUN.json --modo prova \
      --out X.npz --esito X.json [--scheda 1]       (N: una voce della tabella con configurazione B1_lgbm@L_tre o
                                                     C5_tcn_max_ins@L_tre)
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import runpy  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

QUI = Path(__file__).resolve().parent
BT = Path("<AUTHOR_WORKDIR>/DOPO_LANCIO_20261117/test_esteso/banco_tutto")
COPIA = BT / "ambiente" / "codice_banco_tutto"
BANCO_BT = COPIA / "mnt/dati/campagna_20261017/orchestratore/onde/screening_20261021/tabelle/classifica_20261022"
SUMS_BT = BT / "SHA256SUMS.txt"
MODELLI_BT = QUI / "modelli" / "modelli_bt.json"
D3_FILE = BT / "d3" / "esclusioni_L_tre.json"
D3_SHA = "fd4c3e79da5f4a61878486348feb00d747c4f50af70ac517dd49f23acedaf3ea"
D3_REGOLA_SHA = "9c8bb72e6f829f9272e31af07ca27b6ac866b9ebc7f9d4b33fe72b09710a1d47"
K_FOLD = 5
TUTTI = list(range(K_FOLD))
# Le configurazioni della lista v3 di cui questo modulo ha i modelli (riallineamento, punto 1). Quale voce le usa lo
# dice AE/voci_estese.json; qui nessun numero di voce.
CONFIGURAZIONI = {
    "C5_tcn_max_ins@L_tre": dict(modello="C5_tcn", file_modello="C5_tcn_max_ins", script="s_C_tcn.py",
                                 datasets=("L_tre",), supervisionato=False, est=".pt", ripetizioni=4),
    "B1_lgbm@L_tre": dict(modello="B1_lgbm", file_modello="B1_lgbm", script="s_B_lgbm.py", datasets=("L_tre",),
                          supervisionato=True, est=".pkl", ripetizioni=4),
}
# Modelli addestrati su tutto lo sviluppo che la lista v3 non usa (secondo emendamento, E6): restano dove sono, segnati
# «non usato dalla lista v3» in modelli_bt.json, e il modulo li rifiuta (punto 2).
FUORI_DALLA_V3 = {"B1_lgbm": ("L_238", "L_pro", "L_sim"), "B1_lgbm@L_238_pro": ("L_238_pro",)}
MD5_DA_CONFRONTARE = ("md5_banco_misure", "md5_script", "script", "md5_i_varianti_ingresso", "md5_percorsi_banco")
# radici del codice che nel processo d'addestramento venivano dalla copia di BT (guardia, PROVA_CODICE=banco_tutto)
RADICI_COPIATE = ("<CAMPAIGN_STORAGE>/campagna_20261017/", "<AUTHOR_WORKDIR>/ros2_anomaly_detection/")
ENV_FORZA = "TEST_ESTESO_FORZA_FALLIMENTO"
# Tolleranza di C5 sulla GPU (piano 5.5 T2 e 5.7: «la tolleranza della sezione 5.5 vale anche per il file del test»),
# scritta il 25/11 prima di ogni punteggio di run chiuse: il doppio della variazione misurata fra due addestramenti dello
# stesso seme sugli stessi dati (BT, corse «salva» e «ripetuta» della cella fa1-2-3-4 r0, C5_tcn_max_ins:
# AE/prove_uscite/pacchetto_5/t2_c5_misura.json): quantile 0,99 per run dello scarto relativo al piu' 5,1215e-4,
# Spearman per run almeno 0,992886. Serve alle righe di sviluppo rifatte quando il Pool cambia composizione (le run
# chiuse in piu'): sulla GPU il punteggio di una coppia puo' cambiare all'ultima cifra (misurato in prova: 7 righe su
# 19.185, scarto relativo massimo 2,5e-5, celle di nodo 1,9e-4). Chiavi, nodi, NaN e identita' devono restare uguali.
TOLL_C5_Q99 = 2 * 5.1215e-4
TOLL_C5_SPEARMAN = 1 - 2 * (1 - 0.992886)
NON_PUNTEGGIATE = {}
STATO = {"run": None}


class Fermo(SystemExit):
    pass


def fermo(msg):
    raise Fermo(f"FERMO punteggia_bt: {msg}")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def ora():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------- argomenti e ingressi
def leggi_run_elenco(f):
    """Un JSON (lista, o dict con «run») o un file di testo con una run per riga (righe vuote e # ignorate)."""
    testo = Path(f).read_text()
    if str(f).endswith(".json"):
        x = json.loads(testo)
        run = x["run"] if isinstance(x, dict) else x
    else:
        run = [r.strip() for r in testo.splitlines() if r.strip() and not r.strip().startswith("#")]
    run = [str(r) for r in run]
    if not run:
        fermo(f"{f}: nessuna run da punteggiare")
    if len(set(run)) != len(run):
        fermo(f"{f}: run ripetute nell'elenco")
    return sorted(run)


def voce_della_lista(n, f_voci, ds):
    """Riallineamento, punti 1 e 2: la voce n della tabella delle voci (comune_esteso.voce_estesa: sha256 della tabella e
    della LISTA v3 controllati). Torna (spec della configurazione, voce come la dice la tabella, sha256 della tabella);
    si ferma se la configurazione non e' di questo modulo, se tabella e modulo non concordano, o se il dataset non e'
    della voce (B1 per macchina e B1@L_238_pro: fuori dalla lista v3)."""
    import comune_esteso as C  # noqa: PLC0415
    try:
        v, sha = C.voce_estesa(n, f_voci)
        doc, _s = C.leggi_voci_estese(f_voci)
    except Fermo:
        raise
    except SystemExit as x:
        fermo(str(x))
    conf = v.get("configurazione")
    if conf not in CONFIGURAZIONI:
        fermo(f"voce {n}: {conf} ({v.get('modello')}) non e' una configurazione di questo modulo "
              f"({sorted(CONFIGURAZIONI)})")
    spec = dict(CONFIGURAZIONI[conf], configurazione=conf)
    dss = list(v.get("dataset") or [])
    if sorted(dss) != sorted(spec["datasets"]) or int(v.get("ripetizioni", -1)) != spec["ripetizioni"] or \
            bool(v.get("supervisionato")) != spec["supervisionato"]:
        fermo(f"voce {n} ({conf}): la tabella dice dataset {dss}, ripetizioni {v.get('ripetizioni')}, supervisionato "
              f"{v.get('supervisionato')}; il modulo ha {list(spec['datasets'])}, {spec['ripetizioni']}, "
              f"{spec['supervisionato']}: non concordano")
    if ds not in dss:
        fuori = [c for c, d in FUORI_DALLA_V3.items() if ds in d and spec["modello"] == "B1_lgbm"]
        if fuori:
            fermo(f"voce {n} ({conf}) su {ds}: {fuori[0]} su {ds} non e' nella lista v3 (secondo emendamento, E6); i suoi "
                  "modelli restano in modelli_bt.json segnati «non usato dalla lista v3» e non si punteggiano")
        fermo(f"voce {n} ({conf}) non si giudica su {ds}: {dss}")
    stesse = sorted(int(x["voce_n"]) for x in doc["voci"] if x.get("configurazione") == conf)
    voce = dict(voce_n=int(v["voce_n"]), configurazione=conf, regola=v.get("regola"), classe=v.get("classe"),
                dataset=dss, voci_della_configurazione=stesse)
    return spec, voce, sha


def controlla_elenco_v3(doc, f):
    """Riallineamento, punto 3: l'elenco dei modelli e' scritto sulla lista v3 e sulla tabella delle voci fissata."""
    import comune_esteso as C  # noqa: PLC0415
    if (doc.get("lista") or {}).get("sha256") != C.SHA_LISTA:
        fermo(f"{f}: elenco dei modelli non scritto sulla lista v3 (lista {str((doc.get('lista') or {}).get('sha256'))[:16]})")
    if (doc.get("voci_estese") or {}).get("sha256") != C.SHA_VOCI_ESTESE:
        fermo(f"{f}: elenco dei modelli scritto da un'altra tabella delle voci "
              f"({str((doc.get('voci_estese') or {}).get('sha256'))[:16]})")


def voce_dell_elenco(doc, voce, voce_lista, ds, rip):
    """La voce di modelli_bt.json per il punteggio col sigillo (modelli su tutti i fold): per configurazione, dataset e
    ripetizione, «nella_lista_v3» e con le voci della tabella (riallineamento, punto 3)."""
    v = voce
    cand = [e for e in doc["voci"] if e["configurazione"] == v["configurazione"] and e["dataset"] == ds
            and int(e["ripetizione"]) == rip]
    if len(cand) != 1:
        fermo(f"{len(cand)} voci di modelli_bt.json per {v['configurazione']}, {ds}, ripetizione {rip}: attesa una")
    e = cand[0]
    if not e.get("nella_lista_v3"):
        fermo(f"modelli_bt.json: {v['configurazione']} su {ds} e' segnato «{e.get('uso')}»: non si punteggia")
    if sorted(e.get("voci_v3") or []) != voce_lista["voci_della_configurazione"]:
        fermo(f"modelli_bt.json dice voci {e.get('voci_v3')} per {v['configurazione']}, la tabella "
              f"{voce_lista['voci_della_configurazione']}: non concordano")
    if e["modello"] != v["modello"] or sorted(e["fold_addestramento"]) != TUTTI:
        fermo(f"voce di modelli_bt.json incoerente: {e['modello']} {e['fold_addestramento']}")
    return e


def prova_dell_elenco(doc, voce, ds, rip, k, senza_d3=False):
    """La voce di prova di modelli_bt.json: lo stesso modello addestrato su tutti i fold meno k; su L_tre con D3 (come
    il modello vero) salvo --prova-senza-d3 (prova T4 contro la classifica, che e' senza D3)."""
    v = voce
    voluto = sorted(set(TUTTI) - {k})
    con_d3 = ds == "L_tre" and not senza_d3
    cand = [e for e in doc.get("prove_modelli", []) if e["modello"] == v["modello"] and e["dataset"] == ds
            and int(e["ripetizione"]) == rip and sorted(e["fold_addestramento"]) == voluto
            and bool(e.get("d3")) == con_d3]
    if len(cand) != 1:
        fermo(f"{len(cand)} modelli di prova in modelli_bt.json per {v['modello']} {ds} r{rip} fa{voluto}: "
              f"serve esattamente uno (in prova si usa un modello che NON ha visto il fold {k})")
    if not cand[0].get("nella_lista_v3"):
        fermo(f"modello di prova {v['modello']} {ds} r{rip} fa{voluto} segnato «{cand[0].get('uso')}»")
    return cand[0]


# ---------------------------------------------------------------- controlli dei salvati (rilievi 2, 3, 5, 6, 9)
def controlla_codice_bt(script):
    """I file della copia di BT che addestrano e ricaricano: sha256 uguale a BT/SHA256SUMS.txt (dove ci sono), e
    l'md5 che il .json di ogni modello porta (controllato dopo, contro questo)."""
    attese = {}
    for riga in SUMS_BT.read_text().splitlines():
        if riga.strip() and not riga.startswith("#"):
            s, p = riga.split(None, 1)
            attese[p.strip()] = s
    out = {}
    for nome in ("banco_misure.py", "s_B_comune.py", "s_B_lgbm.py", "s_C_comune.py", "s_C_tcn.py"):
        rel = str((BANCO_BT / nome).relative_to(BT))
        f = BANCO_BT / nome
        s = sha256(f)
        if rel in attese and attese[rel] != s:
            fermo(f"{f}: sha256 {s[:12]} diverso da BT/SHA256SUMS.txt ({attese[rel][:12]})")
        out[nome] = dict(sha256=s, md5=md5(f), in_sha256sums=rel in attese)
    out["i_varianti_ingresso.py"] = dict(sha256=sha256(BANCO_BT / "i_varianti_ingresso.py"),
                                         md5=md5(BANCO_BT / "i_varianti_ingresso.py"))
    out["percorsi_banco.py"] = dict(sha256=sha256(BANCO_BT / "percorsi_banco.py"), md5=md5(BANCO_BT / "percorsi_banco.py"))
    atteso_script = {"md5_banco_misure": out["banco_misure.py"]["md5"], "md5_script": out[script]["md5"],
                     "script": script, "md5_i_varianti_ingresso": out["i_varianti_ingresso.py"]["md5"],
                     "md5_percorsi_banco": out["percorsi_banco.py"]["md5"]}
    return out, atteso_script


def controlla_salvati(e, voce, ds, rip, folds, md5_atteso, senza_d3=False):
    """Tutti i controlli che non chiedono dati: file, sha256, .json, semi, fold, D3, codice. Torna
    (cartella da dare a BANCO_CARICA_MODELLO, {seme: meta}, elenco D3 o None)."""
    v = voce
    semi = sorted(int(s["seme"]) for s in e["semi"])
    if semi != [2 * rip, 2 * rip + 1]:
        fermo(f"semi {semi} per la ripetizione {rip}: servono {[2 * rip, 2 * rip + 1]} (salvati spaiati)")
    cart = Path(e["cartella_modelli"])
    d3 = None
    if ds == "L_tre" and not senza_d3:
        if not D3_FILE.is_file() or sha256(D3_FILE) != D3_SHA:
            fermo(f"elenco D3 {D3_FILE} assente o con sha256 diverso da {D3_SHA[:12]}")
        d3 = json.loads(D3_FILE.read_text())
        if d3.get("regola_sha256") != D3_REGOLA_SHA or Path(d3["dataset"]).name != "L_tre":
            fermo("elenco D3 di un'altra regola o di un altro dataset")
    meta = {}
    for s in e["semi"]:
        f = Path(s["file"])
        nome_atteso = cart / ds / f"{v['modello']}__{ds}__fa{'-'.join(map(str, folds))}__r{rip}__seme{s['seme']}{v['est']}"
        if f.resolve() != nome_atteso.resolve():
            fermo(f"{f}: non e' il file che il codice di BT ricaricherebbe ({nome_atteso})")
        if not f.is_file() or not Path(str(f) + ".json").is_file():
            fermo(f"{f} o il suo .json assente")
        sh = sha256(f)
        j = json.loads(Path(str(f) + ".json").read_text())
        if sh != s["sha256"] or sh != j.get("sha256"):
            fermo(f"{f}: sha256 {sh[:12]}, elenco {str(s['sha256'])[:12]}, .json {str(j.get('sha256'))[:12]}")
        attesi = dict(dataset=ds, fold_addestramento=list(folds), seme=int(s["seme"]), ripetizione=rip,
                      modello=v["modello"])
        for k, val in attesi.items():
            if j.get(k) != val:
                fermo(f"{f}: {k} = {j.get(k)!r} nel .json, atteso {val!r}")
        escl = sorted(j.get("escluse_d3") or [])
        if ds == "L_tre" and not senza_d3:
            if escl != sorted(d3["run_escluse"]):
                fermo(f"{f}: salvato di L_tre senza le quattro run della regola D3 (escluse_d3 = {escl}): rilievo 2")
            if set(escl) & set(j.get("run_addestramento") or []):
                fermo(f"{f}: run D3 fra le run d'addestramento")
        elif escl:
            fermo(f"{f}: run tolte da D3 su {ds}, dove la regola non si applica (o --prova-senza-d3 con un salvato "
                  "con D3)")
        for k in MD5_DA_CONFRONTARE:
            if j.get(k) != md5_atteso[k]:
                fermo(f"{f}: {k} del codice d'addestramento {j.get(k)} diverso da quello che ricarica "
                      f"{md5_atteso[k]} (rilievi 6 e 9)")
        meta[int(s["seme"])] = j
    return cart, meta, d3


def controlla_disgiunte(richieste, extra, meta, dev):
    """Rilievo 3: nessuna run richiesta fra le run d'addestramento del salvato, nessuna sua accensione fra le
    accensioni delle run d'addestramento."""
    for s, j in meta.items():
        run_add = set(j.get("run_addestramento") or [])
        if not run_add:
            fermo(f"seme {s}: il .json non elenca le run d'addestramento")
        x = sorted(set(richieste) & run_add)
        if x:
            fermo(f"seme {s}: {len(x)} run richieste fra le run d'addestramento del salvato (per esempio {x[0]})")
        acc_add = {dev[r][0] for r in run_add if r in dev}
        fuori = sorted(r for r in run_add if r not in dev)
        if fuori:
            fermo(f"seme {s}: {len(fuori)} run d'addestramento fuori dalle run di sviluppo dell'assegnazione")
        y = sorted({extra[r][0] for r in richieste} & acc_add)
        if y:
            fermo(f"seme {s}: {len(y)} accensioni delle run richieste fra le accensioni d'addestramento")
    return True


# ---------------------------------------------------------------- l'ambiente della cella
def ambiente(voce, ds, cart, folds, lavoro, scheda, d3):
    v = voce
    for k in list(os.environ):
        if k.startswith(("BANCO_", "LANCIO_", "PROVA_")) or k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                                  "GPU_0_CONCESSA", "CUDA_VISIBLE_DEVICES"):
            os.environ.pop(k)
    tmp = lavoro / "tmp"
    tmp.mkdir()
    import comune_esteso as C  # noqa: PLC0415
    os.environ.update(TMPDIR=str(tmp), MLFLOW_LANCIO="0", PYTHONUNBUFFERED="1", BANCO_INSIEME="v1_lancio",
                      BANCO_DATASETS=str(C.RADICE), BANCO_ASSEGNAZIONE=str(C.ASS), BANCO_DATASET=ds,
                      BANCO_RADICE=str(lavoro / "radice_banco"), BANCO_USCITA=str(lavoro / "tentativo_0" / "npz"),
                      BANCO_CARICA_MODELLO=str(cart))
    if sorted(folds) == TUTTI:
        os.environ["BANCO_TUTTI_I_FOLD"] = "1"
    if d3 is not None:
        os.environ["BANCO_D3_ESCLUSIONI"] = str(D3_FILE)
    if v["modello"] == "B1_lgbm":                 # piano_lancio.ambiente, celle CPU (ORC/piano_lancio.py:1188)
        os.environ.update(OMP_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="")
    else:                                         # celle GPU: OMP 2, scheda 1 o 0 col permesso (s_C_comune.py:51-53)
        if scheda not in (0, 1):
            fermo("C5 vuole --scheda 0 o 1")
        os.environ.update(OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=str(scheda))
        if scheda == 0:
            os.environ["GPU_0_CONCESSA"] = "1"


def argv_della_cella(voce, ds, rip, folds):
    v = voce
    s0, s1 = 2 * rip, 2 * rip + 1
    pre = [str(BANCO_BT / v["script"])] + ([ds] if v["modello"] == "B1_lgbm" else [])
    return pre + [str(s0), str(s1), "--dataset", ds, "--fold", ",".join(map(str, folds)), "--seme", str(s0),
                  "--ripetizione", str(rip)]


def _nome_di(x):
    """Il nome di run che una variabile locale porta: una stringa, una Run (attributo nome) o un dizionario con «r»."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict) and hasattr(x.get("r"), "nome"):
        return x["r"].nome
    return getattr(x, "nome", None)


def run_dal_traceback(tb, extra):
    """La run richiesta su cui e' caduto l'errore: dalle variabili locali del fotogramma piu' interno che ne nomina una
    (nome, run, k, r, d), altrimenti l'ultima run letta da I.matrici, se e' fra le richieste."""
    fot = []
    while tb is not None:
        fot.append(tb.tb_frame)
        tb = tb.tb_next
    for f in reversed(fot):
        for nome in ("nome", "run", "k", "r", "d"):
            x = _nome_di(f.f_locals.get(nome))
            if isinstance(x, str) and x in extra:
                return x
    return STATO["run"] if STATO["run"] in extra else None


def installa(voce, ds, extra, dev_tolte, lavoro, prova):
    """Le sostituzioni nel processo: run del dataset, letture seguite, impronta dei meta ristretta, controllo del
    codice al caricamento, celle che non inghiottono gli errori, log di C5 nella cartella di lavoro."""
    import comune_esteso as C  # noqa: PLC0415
    sys.path.insert(0, str(BANCO_BT))
    import banco_misure as B  # noqa: PLC0415
    import i_varianti_ingresso as I  # noqa: PLC0415
    import percorsi_banco as PB  # noqa: PLC0415
    if Path(B.__file__).resolve().parent != BANCO_BT.resolve():
        fermo(f"banco_misure importato da {B.__file__}, non dalla copia di BT")
    vera_rdl = B.run_del_lancio

    def run_del_lancio_esteso(d):
        tenute, fuori = vera_rdl(d)
        if d != ds:
            return tenute, fuori
        tenute = {r: v for r, v in tenute.items() if r not in dev_tolte}
        for r, (a, m, G) in extra.items():
            if r in tenute:
                fermo(f"{r}: run richiesta gia' fra le run di sviluppo tenute")
            tenute[r] = (a, m, G)
            fuori.pop(r, None)
        return dict(sorted(tenute.items())), fuori

    B.run_del_lancio = run_del_lancio_esteso
    vera_matrici = I.matrici
    forzate = C.fallimenti_forzati(voce["configurazione"], "P0", ds) if prova else {}

    def matrici_seguite(d, run, allow):
        STATO["run"] = run
        if run in forzate:
            C.solleva_forzato(forzate[run])
        return vera_matrici(d, run, allow)

    I.matrici = matrici_seguite
    vera_imp = PB._impronta

    def impronta_ristretta(radice, d, proto="P0"):
        """PB._impronta sulle sole run che la corsia legge (sviluppo tenuto piu' richieste): niente elenco di P0/,
        nessun meta.json di altre run. Cambia solo la chiave della cache privata e p0_meta_md5 nell'info."""
        if d != ds:
            return vera_imp(radice, d, proto)
        rad = str(Path(radice).resolve())
        h = hashlib.md5()
        for r in sorted(run_del_lancio_esteso(d)[0]):
            f = Path(rad) / d / proto / r / "meta.json"
            h.update(r.encode() + b"\0" + f.read_bytes() + b"\0")
        return rad, PB.md5_file(Path(rad) / d / "manifest.json"), h.hexdigest()

    PB._impronta = impronta_ristretta
    vera_carica = B.carica_modello

    def carica_modello_col_codice(cartella, nome, attesi):
        dati, meta = vera_carica(cartella, nome, attesi)
        imp = B.impronte(meta["dataset"])
        for k in MD5_DA_CONFRONTARE:
            if meta.get(k) != imp.get(k):
                fermo(f"{Path(cartella) / nome}: {k} dell'addestramento {meta.get(k)} diverso da quello del processo "
                      f"che ricarica {imp.get(k)} (rilievi 6 e 9)")
        CARICATI.append(dict(file=str(Path(cartella) / nome), sha256=meta["sha256"], seme=meta["seme"],
                             md5_codice_addestramento=meta.get("md5_codice"), md5_codice_qui=imp.get("md5_codice"),
                             **{k: meta.get(k) for k in MD5_DA_CONFRONTARE}))
        return dati, meta

    B.carica_modello = carica_modello_col_codice
    vera_cella = B.cella

    def cella_che_ferma(*a, **kw):
        kw["continua"] = False                     # un errore non si inghiotte: lo vede punteggia_bt
        return vera_cella(*a, **kw)

    B.cella = cella_che_ferma
    return B, I, PB, C


CARICATI = []


def esegui_cella(voce, ds, rip, folds, B, lavoro, tentativo):
    """Una corsa dello script della cella in questo processo (runpy), con l'uscita del tentativo."""
    v = voce
    usc = lavoro / f"tentativo_{tentativo}"
    usc.mkdir()
    B.USCITA = usc / "npz"
    B.TABELLE = usc / "npz_metro"
    B.CACHE = usc / "cache_privata"
    B._IN_MEMORIA.clear()
    B._IMPRONTE.clear()
    CARICATI.clear()
    sys.argv = argv_della_cella(voce, ds, rip, folds)
    if v["modello"] == "C5_tcn":
        if "s_C_comune" not in sys.modules:
            import s_C_comune  # noqa: F401,PLC0415     (legge sys.argv, controlla la scheda, un solo insieme di fold)
        SC = sys.modules["s_C_comune"]
        SC.LOG = usc / "s_C.log"
        SC.INFO_TUTTO.clear()
        sys.argv = [sys.argv[0]] + [str(2 * rip), str(2 * rip + 1)]
    else:
        if "s_B_comune" in sys.modules:
            sys.modules["s_B_comune"]._FEATURE.clear()
    runpy.run_path(str(BANCO_BT / v["script"]), run_name="__main__")
    if v["modello"] == "B1_lgbm":
        nome = f"B1_lgbm__{ds}__fa{'-'.join(map(str, folds))}__v1_lancio.npz"
    else:
        nome = f"C5_tcn_max_ins__{ds}__fa{'-'.join(map(str, folds))}__v1_lancio.npz"
    f = B.USCITA / nome
    if not f.is_file():
        fermo(f"la cella non ha scritto {f} (guardare {B.USCITA}/esiti_banco.jsonl)")
    return f


def moduli_caricati():
    """Rilievo 9: ogni modulo caricato da orchestratore, banco, agnostico_N o dal repo, contro il file della copia di BT
    con cui si e' addestrato. {percorso: (sha256 qui, sha256 nella copia)} e l'elenco dei diversi."""
    out, diversi = {}, []
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        p = str(Path(f).resolve())
        if "/.venv/" in p or "site-packages" in p:
            continue
        if p.startswith(str(COPIA.resolve()) + "/"):
            nella_copia = p
        elif p.startswith(RADICI_COPIATE):
            nella_copia = str(COPIA) + p
        else:
            continue
        a = sha256(p)
        b = sha256(nella_copia) if Path(nella_copia).is_file() else None
        out[p] = dict(sha256=a, copia=nella_copia, sha256_copia=b)
        if a != b:
            diversi.append(p)
    return out, sorted(diversi)


def riscrivi_con_info(f_in, f_out, in_piu, solo_run=None):
    """Lo stesso npz con chiavi d'info in piu'; con solo_run tiene solo le righe di quelle run (stesse colonne)."""
    import numpy as np  # noqa: PLC0415
    with np.load(f_in, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    info = json.loads(str(d.pop("info")))
    if solo_run is not None:
        m = np.isin(d["run"].astype(str), sorted(solo_run))
        tolte = sorted(set(d["run"].astype(str)[~m]))
        if tolte:
            for k in ("run", "ruolo", "window_id", "punteggio", "punteggio_nodi"):
                if k in d:
                    d[k] = d[k][m]
            info["run_giudicate"] = sorted(set(d["run"].astype(str)))
            in_piu = dict(in_piu, run_tolte_dal_file_della_cella=tolte)
    doppie = sorted(set(in_piu) & set(info))
    if doppie:
        fermo(f"chiavi d'info gia' presenti: {doppie}")
    info.update(in_piu)
    with open(f_out, "xb") as h:
        np.savez_compressed(h, info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)), **d)
    return Path(f_out)


def confronta_righe(f_nuovo, f_rif, run):
    """T1: le righe delle run `run` nei due file, al bit (chiavi, punteggio, punteggio_nodi per nome di nodo)."""
    import numpy as np  # noqa: PLC0415
    import comune_esteso as C  # noqa: PLC0415
    A, R = C.carica_npz(f_nuovo), C.carica_npz(f_rif)
    out = dict(file_nuovo=str(f_nuovo), file_addestramento=str(f_rif), run=len(run))
    mA, mR = np.isin(A["run"].astype(str), run), np.isin(R["run"].astype(str), run)
    kA = list(zip(A["run"].astype(str)[mA], A["ruolo"].astype(str)[mA], A["window_id"].astype(int)[mA]))
    kR = list(zip(R["run"].astype(str)[mR], R["ruolo"].astype(str)[mR], R["window_id"].astype(int)[mR]))
    out.update(righe_nuovo=len(kA), righe_addestramento=len(kR), chiavi_uguali=sorted(kA) == sorted(kR),
               run_assenti_nell_addestramento=sorted(set(run) - set(R["run"].astype(str)))[:3])
    if not out["chiavi_uguali"]:
        out["uguale_al_bit"] = False
        return out
    iA = {k: i for i, k in enumerate(kA)}
    ia = np.where(mA)[0][[iA[k] for k in kR]]
    ir = np.where(mR)[0]
    a, b = A["punteggio"].astype(np.float64)[ia], R["punteggio"].astype(np.float64)[ir]
    u = C._uguali(a, b)
    out["punteggi_diversi"] = int((~u).sum())
    fin = np.isfinite(a) & np.isfinite(b) & ~u
    out["scarto_relativo_massimo"] = float((np.abs(a[fin] - b[fin]) / np.maximum(np.abs(b[fin]), 1e-300)).max()) if fin.any() else 0.0
    nA, nR = [str(x) for x in A.get("nodi", [])], [str(x) for x in R.get("nodi", [])]
    cA = {n: j for j, n in enumerate(nA)}
    nodi_run = sorted({n for n in nR})
    mancano = [n for n in nR if n not in cA]
    if mancano:
        # nodi delle run escluse: devono essere NaN sulle righe confrontate
        tieni = [j for j, n in enumerate(nR) if n in cA]
        fuori = [j for j, n in enumerate(nR) if n not in cA]
        out["nodi_solo_nell_addestramento_non_nan"] = int(np.isfinite(R["punteggio_nodi"][ir][:, fuori]).sum())
    else:
        tieni = list(range(len(nR)))
        out["nodi_solo_nell_addestramento_non_nan"] = 0
    PA = A["punteggio_nodi"][ia][:, [cA[nR[j]] for j in tieni]]
    PR = R["punteggio_nodi"][ir][:, tieni]
    uu = C._uguali(PA, PR)
    out["celle_di_nodo_diverse"] = int((~uu).sum())
    altri = [j for n, j in cA.items() if n not in set(nR)]
    out["nodi_nuovi_non_nan"] = int(np.isfinite(A["punteggio_nodi"][ia][:, altri]).sum()) if altri else 0
    out["nodi_confrontati"] = len(tieni)
    del nodi_run
    out["uguale_al_bit"] = bool(out["punteggi_diversi"] == 0 and out["celle_di_nodo_diverse"] == 0
                                and out["nodi_nuovi_non_nan"] == 0 and out["nodi_solo_nell_addestramento_non_nan"] == 0)
    return out


def confronta_c5_gpu(f_nuovo, f_dev, run_extra, run_tolte):
    """Le righe di sviluppo di C5 rifatte contro il file di sviluppo, nella tolleranza GPU (TOLL_C5_*): chiavi e NaN
    uguali, per run quantile 0,99 dello scarto relativo e Spearman. I nodi nuovi (delle run in piu') sono fuori."""
    import numpy as np  # noqa: PLC0415
    from scipy.stats import spearmanr  # noqa: PLC0415
    import comune_esteso as C  # noqa: PLC0415
    T, L = C.carica_npz(f_nuovo), C._senza_run(C.carica_npz(f_dev), set(run_tolte))
    mT = ~np.isin(T["run"].astype(str), sorted(run_extra))
    kT = list(zip(T["run"].astype(str)[mT], T["ruolo"].astype(str)[mT], T["window_id"].astype(int)[mT]))
    kL = list(zip(L["run"].astype(str), L["ruolo"].astype(str), L["window_id"].astype(int)))
    out = dict(tolleranza=dict(q99_per_run=TOLL_C5_Q99, spearman_per_run=TOLL_C5_SPEARMAN), chiavi_uguali=set(kT) == set(kL))
    if not out["chiavi_uguali"] or len(set(kT)) != len(kT):
        out["ok"] = False
        return out
    iT = {k: i for i, k in enumerate(kT)}
    idx = np.where(mT)[0][[iT[k] for k in kL]]
    a, b = L["punteggio"].astype(np.float64), T["punteggio"].astype(np.float64)[idx]
    nan_ok = bool((np.isnan(a) == np.isnan(b)).all())
    rel = np.where(np.isfinite(a) & np.isfinite(b), np.abs(a - b) / np.maximum(np.abs(a), 1e-300), 0.0)
    run = L["run"].astype(str)
    q99, sp = {}, {}
    for r in np.unique(run):
        m = run == r
        q99[r] = float(np.quantile(rel[m], 0.99))
        f = m & np.isfinite(a) & np.isfinite(b)
        sp[r] = float(spearmanr(a[f], b[f]).correlation) if f.sum() > 2 and np.ptp(a[f]) > 0 else 1.0
    nT = [str(x) for x in T["nodi"]]
    # i nodi con almeno un valore sulle righe di sviluppo tenute (in prova i nodi delle run tolte restano nella lista)
    nL = [str(n) for j, n in enumerate(L["nodi"]) if np.isfinite(L["punteggio_nodi"][:, j]).any()]
    jL = [j for j, n in enumerate(L["nodi"]) if np.isfinite(L["punteggio_nodi"][:, j]).any()]
    cT = {n: j for j, n in enumerate(nT)}
    nodi_ok = all(n in cT for n in nL)
    nan_nodi_ok, reln_max = False, None
    if nodi_ok:
        PL = L["punteggio_nodi"][:, jL].astype(np.float64)
        PT = T["punteggio_nodi"][idx][:, [cT[n] for n in nL]].astype(np.float64)
        nan_nodi_ok = bool((np.isnan(PL) == np.isnan(PT)).all())
        fin = np.isfinite(PL) & np.isfinite(PT)
        reln_max = float((np.abs(PL[fin] - PT[fin]) / np.maximum(np.abs(PL[fin]), 1e-30)).max()) if fin.any() else 0.0
        nuovi = [j for n, j in cT.items() if n not in set(nL)]
        nan_nodi_ok = nan_nodi_ok and (not nuovi or not np.isfinite(T["punteggio_nodi"][idx][:, nuovi]).any())
    out.update(righe=len(a), righe_diverse_al_bit=int((~C._uguali(a, b)).sum()), scarto_relativo_massimo=float(rel.max()),
               q99_per_run_massimo=max(q99.values()), spearman_per_run_minimo=min(sp.values()),
               nan_uguali=nan_ok, nodi_uguali=nodi_ok, nan_dei_nodi_uguali=nan_nodi_ok,
               scarto_relativo_nodi_massimo=reln_max,
               run_oltre=sorted(r for r in q99 if q99[r] > TOLL_C5_Q99 or sp[r] < TOLL_C5_SPEARMAN))
    out["ok"] = bool(nan_ok and nodi_ok and nan_nodi_ok and not out["run_oltre"])
    return out


def controlla_fonte(f_out, ds, prova_k, B):
    """Il file passa ML.fonte_da_dati con l'indice del test (sigillate su S, divisione su D) o di prova (fold k su S)."""
    import attribuzione as ATT  # noqa: PLC0415
    import metro  # noqa: PLC0415
    import metro_lancio as ML  # noqa: PLC0415
    import comune_esteso as C  # noqa: PLC0415
    idx0 = B.assegnazione()[2]
    if prova_k is not None:
        idx = ML.Indice({a: ((m, "S") if f == prova_k else (m, f)) for a, (m, f) in idx0.items()})
        idx.blocchi, idx.sha, idx.vietati = dict(idx0.blocchi), idx0.sha, dict(idx0.vietati)
    else:
        idx = ML.Indice(idx0)
        idx.blocchi, idx.sha, idx.vietati = dict(idx0.blocchi), idx0.sha, dict(idx0.vietati)
        for a, (m, G, blocchi) in C.gruppi_del_test().items():
            if a in idx:
                fermo(f"accensione {a} sia di sviluppo sia del test")
            idx[a] = (m, G)
            idx.blocchi[a] = set(blocchi)
            for b in blocchi:
                idx.vietati.pop(b, None)
    d, info = metro.leggi(Path(f_out))
    man = metro.manifest(info["dataset"])
    fo, fuori = ML.fonte_da_dati(str(f_out), d, info, man, ATT.accensioni(info["dataset"]), idx, cintura=False,
                                 adattato_sulla_run=False)
    per = {}
    for s in fo.segs:
        k = f"{s['macchina']}:{s.get('fold')}"
        per[k] = per.get(k, 0) + 1
    return dict(supervisionato=bool(fo.supervisionato), addestrati=sorted(f"{m}:{x}" for m, x in (fo.addestrati or ())),
                segmenti_per_macchina_e_fold=dict(sorted(per.items())), segmenti_fuori=len(fuori),
                difetto=fo.difetto())


# ---------------------------------------------------------------- principale
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--voce", type=int, required=True, help="numero della voce nella tabella AE/voci_estese.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ripetizione", type=int, required=True, choices=(0, 1, 2, 3))
    ap.add_argument("--run-elenco", required=True)
    ap.add_argument("--modo", required=True, choices=("prova", "sigillo"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--esito", required=True)
    ap.add_argument("--sigillo", help="SIGILLO_ESTESO.json (solo --modo sigillo)")
    ap.add_argument("--modelli", default=str(MODELLI_BT), help="elenco dei modelli (modelli_bt.json o la sua copia "
                                                                "in MODELLI_ADDESTRATI.json)")
    ap.add_argument("--scheda", type=int, choices=(0, 1), help="la GPU per C5")
    ap.add_argument("--prova-senza-d3", action="store_true",
                    help="solo in prova su L_tre: il modello di prova addestrato SENZA la regola D3, come il lancio "
                         "(prova T4 contro la classifica); col sigillo e' vietato")
    ap.add_argument("--voci", help="solo in prova: un'altra tabella delle voci (lo sha256 deve comunque essere quello "
                                   "fissato in comune_esteso)")
    a = ap.parse_args(argv)
    t0 = time.time()
    for k in ("BANCO_TUTTI_I_FOLD", "RB_PASSI"):        # riallineamento, punto 5: le mette, se servono, questo modulo
        if os.environ.get(k):
            fermo(f"{k} impostata nell'ambiente: il driver non la passa (la mette, se serve, questo modulo)")
    sys.path.insert(0, str(QUI))
    import comune_esteso as C  # noqa: PLC0415
    if a.modo == "sigillo" and a.voci and Path(a.voci).resolve() != C.VOCI_ESTESE.resolve():
        fermo("--voci vale solo in prova: col sigillo la tabella e' AE/voci_estese.json")
    v, voce_lista, sha_voci = voce_della_lista(a.voce, a.voci, a.dataset)
    out, f_esito = Path(a.out).resolve(), Path(a.esito).resolve()
    lavoro = out.with_name(out.name + ".lavoro")
    for p in (out, f_esito, lavoro):              # rilievo 5: prima di toccare qualunque cosa
        if p.exists():
            fermo(f"{p} esiste gia': non si riscrive e non si cancella")
    if not out.parent.is_dir() or not f_esito.parent.is_dir():
        fermo("la cartella di --out o di --esito non esiste")
    prova = a.modo == "prova"
    info_esteso = None
    if prova:
        if os.environ.get("SIGILLO_LANCIO"):
            fermo("in prova SIGILLO_LANCIO non deve essere impostata: nessuna run chiusa si apre in prova")
        if a.sigillo:
            fermo("--sigillo solo con --modo sigillo")
        if a.prova_senza_d3 and a.dataset != "L_tre":
            fermo("--prova-senza-d3 ha senso solo su L_tre")
    else:
        if os.environ.get(ENV_FORZA) or os.environ.get("TEST_FINALE_FORZA_FALLIMENTO"):
            fermo(f"{ENV_FORZA} vale solo in prova")
        for k in ("PERIMETRO_PROVA", "APERTURE_TEST_FINALE", "REGISTRO_LANCIO", "PERIMETRO_ACCENSIONI"):
            if os.environ.get(k):
                fermo(f"{k} impostata: col sigillo si lavora nell'ambiente dell'apertura")
        if not a.sigillo:
            fermo("--modo sigillo vuole --sigillo")
        if a.prova_senza_d3:
            fermo("--prova-senza-d3 col sigillo: su L_tre la regola D3 e' obbligatoria (rilievo 2)")
        info_esteso = C.verifica_sigillo_esteso(a.sigillo)
        C.richiedi_estesa_in_corso(info_esteso)
        sha_modelli = sha256(a.modelli)
        if sha_modelli != ((info_esteso.get("test_esteso") or {}).get("modelli") or {}).get(MODELLI_BT.name):    # R2
            fermo(f"{a.modelli} (sha256 {sha_modelli[:12]}) non e' la voce {MODELLI_BT.name} dei modelli del sigillo "
                  "esteso")
        if os.environ.get("SIGILLO_LANCIO") and Path(os.environ["SIGILLO_LANCIO"]).resolve() != Path(a.sigillo).resolve():
            fermo("SIGILLO_LANCIO diverso da --sigillo")
    doc = json.loads(Path(a.modelli).read_text())
    controlla_elenco_v3(doc, a.modelli)
    richieste = leggi_run_elenco(a.run_elenco)
    md5_bt, md5_atteso = controlla_codice_bt(v["script"])

    # le run di sviluppo del dataset (nomi da folds.json e dall'assegnazione, codice del lancio), prima del modello
    lavoro.mkdir()
    sys.path.insert(0, str(BANCO_BT))
    prova_k = None
    e = None if prova else voce_dell_elenco(doc, v, voce_lista, a.dataset, a.ripetizione)
    # ambiente provvisorio per leggere l'assegnazione col codice della copia (rifatto completo sotto)
    os.environ.update(BANCO_INSIEME="v1_lancio", BANCO_DATASETS=str(C.RADICE), BANCO_ASSEGNAZIONE=str(C.ASS),
                      MLFLOW_LANCIO="0", BANCO_RADICE=str(lavoro / "radice_banco"),
                      BANCO_USCITA=str(lavoro / "tentativo_0" / "npz"))
    import banco_misure as B0  # noqa: PLC0415     (stesso modulo che usera' la cella)
    dev = B0.run_del_lancio(a.dataset)[0]
    if prova:
        fuori_dev = sorted(set(richieste) - set(dev))
        if fuori_dev:
            fermo(f"in prova le run richieste devono essere di sviluppo di {a.dataset}: {len(fuori_dev)} no")
        ks = sorted({dev[r][2] for r in richieste})
        if len(ks) != 1:
            fermo(f"in prova le run richieste devono stare in un solo fold: {ks}")
        prova_k = ks[0]
        e = prova_dell_elenco(doc, v, a.dataset, a.ripetizione, prova_k, a.prova_senza_d3)
        extra = {r: (dev[r][0], dev[r][1], "S") for r in richieste}
        # il fold K esce dal dataset (come le chiuse non richieste, che non ci sono) e rientrano le richieste dalla
        # strada delle chiuse; le run dell'elenco D3 restano (il codice di BT vuole tutte le run D3 nel dataset,
        # banco_misure.escluse_d3 e s_B_comune.py:375): se stanno nel fold K restano giudicate per la strada solita
        d3_nomi = (set(json.loads(D3_FILE.read_text())["run_escluse"]) if a.dataset == "L_tre" and not a.prova_senza_d3
                   else set())
        dev_tolte = {r for r, x in dev.items() if x[2] == prova_k and r not in extra and r not in d3_nomi}
        folds = sorted(set(TUTTI) - {prova_k})
    else:
        tenute, fuori_test = C.run_del_test(C.cartella_dataset(a.dataset), "P0")
        non_chiuse = sorted(set(richieste) - set(tenute))
        if non_chiuse:
            fermo(f"{len(non_chiuse)} run richieste non sono fra le run chiuse tenute di {a.dataset}")
        extra = {r: tuple(tenute[r]) for r in richieste}
        dev_tolte = set()
        folds = list(TUTTI)
    cart, meta, d3 = controlla_salvati(e, v, a.dataset, a.ripetizione, folds, md5_atteso, a.prova_senza_d3)
    controlla_disgiunte(richieste, extra, meta, dev)
    del B0

    ambiente(v, a.dataset, cart, folds, lavoro, a.scheda, d3)
    if not prova:
        os.environ["SIGILLO_LANCIO"] = str(Path(a.sigillo).resolve())
    nvidia = None
    if v["modello"] == "C5_tcn":
        try:
            nvidia = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv"],
                                    capture_output=True, text=True, timeout=30).stdout
        except Exception as x:                       # noqa: BLE001
            nvidia = f"nvidia-smi non riuscito: {x}"
    # in prova le run richieste escono dalle run di sviluppo e rientrano dalla strada delle chiuse (come TF/corsie_test.py:210)
    B, I, PB, C = installa(v, a.dataset, extra, dev_tolte | (set(extra) if prova else set()), lavoro, prova)
    tutte_richieste = dict(extra)
    f_cella = None
    for tentativo in range(len(tutte_richieste) + 1):
        try:
            f_cella = esegui_cella(v, a.dataset, a.ripetizione, folds, B, lavoro, tentativo)
            break
        except BaseException as x:                   # noqa: BLE001
            r = run_dal_traceback(x.__traceback__, extra)
            if r is not None and C.e_errore_di_dato(x):     # solo un errore di dato su una run richiesta
                NON_PUNTEGGIATE[r] = f"{type(x).__name__}: {x}"[:300]
                extra.pop(r)
                print(f"punteggia_bt: {r} non punteggiata ({NON_PUNTEGGIATE[r]}); si rifa' la cella senza di lei",
                      flush=True)
                if not extra:
                    fermo("nessuna run richiesta punteggiabile")
                continue
            raise
    else:
        fermo("troppe run non punteggiate")
    codice_caricato, diversi = moduli_caricati()
    if diversi:
        fermo(f"{len(diversi)} moduli caricati diversi dalla copia di BT dell'addestramento, per esempio {diversi[0]}")
    usati = sorted((c["file"], c["sha256"]) for c in CARICATI)
    attesi_usati = sorted((str(Path(s["file"])), s["sha256"]) for s in e["semi"])
    if [(str(Path(f).resolve()), s) for f, s in usati] != [(str(Path(f).resolve()), s) for f, s in attesi_usati]:
        fermo(f"modelli caricati {usati} diversi da quelli dell'elenco {attesi_usati}")

    # il file d'uscita
    sha_modelli = {Path(f).name: s for f, s in attesi_usati}
    in_piu = dict(d3_escluse=sorted(d3["run_escluse"]) if d3 else [], modello_sha256=sha_modelli,
                  file_sviluppo_sha256=None,
                  punteggia_bt=dict(modo=a.modo, voce=a.voce, configurazione=v["configurazione"],
                                    voce_della_lista=voce_lista, voci_estese_sha256=sha_voci,
                                    lista_sha256=C.SHA_LISTA,
                                    ripetizione=a.ripetizione, codice_sha256=sha256(__file__),
                                    comune_esteso_sha256=sha256(C.__file__), elenco_modelli=str(a.modelli),
                                    elenco_modelli_sha256=sha256(a.modelli), prova_fold=prova_k,
                                    prova_senza_d3=bool(a.prova_senza_d3),
                                    run_non_punteggiate=dict(NON_PUNTEGGIATE)))
    if v["supervisionato"]:
        in_piu["tutti_meno_t"] = e.get("tutti_meno_t")
    conf_sviluppo = None
    t1 = None
    if v["supervisionato"]:
        f_finale = riscrivi_con_info(f_cella, out, in_piu, solo_run=set(extra))
    else:
        f_dev = Path(e["file_sviluppo"]["file"] if not prova else e["file_addestramento"]["file"])
        sha_dev = e["file_sviluppo"]["sha256"] if not prova else e["file_addestramento"]["sha256"]
        if sha256(f_dev) != sha_dev:
            fermo(f"{f_dev}: sha256 diverso dall'elenco")
        in_piu["file_sviluppo_sha256"] = sha_dev
        in_piu["file_sviluppo"] = str(f_dev)
        f_aum = riscrivi_con_info(f_cella, lavoro / ("con_info_" + f_cella.name), in_piu)
        togli = sorted(dev_tolte | set(tutte_richieste)) if prova else []
        conf_sviluppo = C.confronta_col_lancio(f_aum, f_dev, sorted(extra), run_tolte=togli)
        strutturale = (conf_sviluppo.get("chiavi_mancanti") == 0 and conf_sviluppo.get("chiavi_in_piu_sviluppo") == 0
                       and not conf_sviluppo.get("run_in_piu_diverse_dalle_attese") and conf_sviluppo.get("identita_uguale"))
        if not conf_sviluppo["ok"] and strutturale:            # GPU: la tolleranza scritta (TOLL_C5_*)
            conf_sviluppo["gpu"] = confronta_c5_gpu(f_aum, f_dev, sorted(extra), togli)
            conf_sviluppo["ok"] = conf_sviluppo["gpu"]["ok"]
            conf_sviluppo["nella_tolleranza_gpu"] = conf_sviluppo["gpu"]["ok"]
        if not conf_sviluppo["ok"]:
            fermo(f"righe di sviluppo rifatte diverse dal file di sviluppo oltre la tolleranza: "
                  f"{json.dumps({k: conf_sviluppo.get(k) for k in ('punteggi_oltre_la_tolleranza', 'scarto_relativo_massimo', 'celle_di_nodo_oltre_la_tolleranza', 'chiavi_mancanti', 'run_in_piu_diverse_dalle_attese', 'identita_uguale')})}")
        f_finale = C.unisci_col_lancio(f_dev, f_aum, sorted(extra), out,
                                       extra_info=dict(modo=a.modo, confronto_sviluppo_uguale_al_bit=conf_sviluppo["uguale_al_bit"],
                                                       run_non_punteggiate=dict(NON_PUNTEGGIATE)),
                                       togli_dal_lancio=togli)
    if prova:
        fa = e["file_addestramento"]
        if sha256(fa["file"]) != fa["sha256"]:
            fermo(f"{fa['file']}: sha256 diverso dall'elenco")
        t1 = confronta_righe(f_cella, fa["file"], sorted(extra))
    fonte = controlla_fonte(f_finale, a.dataset, prova_k, B)
    esito = dict(
        pacchetto=5, scritto=ora(), durata_s=round(time.time() - t0, 1), modo=a.modo, voce=a.voce,
        voce_della_lista=voce_lista, voci_estese=str(Path(a.voci or C.VOCI_ESTESE).resolve()), voci_estese_sha256=sha_voci,
        configurazione=v["configurazione"], dataset=a.dataset, ripetizione=a.ripetizione, prova_fold=prova_k,
        prova_senza_d3=bool(a.prova_senza_d3),
        run_richieste=len(richieste), run_punteggiate=sorted(extra), run_non_punteggiate=dict(sorted(NON_PUNTEGGIATE.items())),
        run_dalla_strada_delle_chiuse={r: list(x) for r, x in sorted(tutte_richieste.items())} if prova else len(tutte_richieste),
        run_di_sviluppo_tolte=len(dev_tolte), fold_addestramento=folds,
        modelli=dict(cartella=str(cart), caricati=CARICATI, elenco=str(a.modelli), elenco_sha256=sha256(a.modelli)),
        d3=dict(file=str(D3_FILE), sha256=D3_SHA, run_escluse=d3["run_escluse"]) if d3 else None,
        file_cella=str(f_cella), sha256_file_cella=sha256(f_cella), out=str(f_finale), sha256_out=sha256(f_finale),
        confronto_sviluppo=conf_sviluppo, t1=t1, fonte_da_dati=fonte,
        codice=dict(punteggia_bt=sha256(__file__), comune_esteso=sha256(C.__file__), file_bt=md5_bt,
                    moduli_caricati=len(codice_caricato), moduli_diversi_dalla_copia=diversi),
        sigillo=(dict(sigillo=str(a.sigillo), sha256=info_esteso.get("sha256_sigillo")) if info_esteso else None),
        ambiente={k: os.environ.get(k) for k in sorted(os.environ) if k.startswith(("BANCO_", "PERIMETRO_", "SIGILLO_",
                                                                                    "APERTURE_", "OMP_", "CUDA_",
                                                                                    "MLFLOW_LANCIO", "REGISTRO_", ENV_FORZA))},
        nvidia_prima=nvidia, lavoro=str(lavoro))
    with open(f_esito, "x") as h:
        json.dump(esito, h, indent=1, ensure_ascii=False, default=str)
    for t in lavoro.glob("tentativo_*/cache_privata"):     # solo la cache creata qui (matrici dei dati)
        shutil.rmtree(t, ignore_errors=True)
    shutil.rmtree(lavoro / "radice_banco", ignore_errors=True)
    shutil.rmtree(lavoro / "tmp", ignore_errors=True)
    stato = "OK"
    if t1 is not None:
        stato += f"; T1 al bit: {t1.get('uguale_al_bit')}"
    if conf_sviluppo is not None:
        stato += f"; righe di sviluppo al bit: {conf_sviluppo['uguale_al_bit']}"
        if conf_sviluppo.get("gpu"):
            g = conf_sviluppo["gpu"]
            stato += (f" (nella tolleranza GPU: q99 per run {g['q99_per_run_massimo']:.2e}, Spearman minimo "
                      f"{g['spearman_per_run_minimo']:.6f}, righe diverse {g['righe_diverse_al_bit']})")
    print(f"punteggia_bt voce {a.voce} {a.dataset} r{a.ripetizione} {a.modo}: {stato}; run punteggiate {len(extra)}, "
          f"non punteggiate {len(NON_PUNTEGGIATE)}; {esito['durata_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Fermo as x:
        print(str(x), file=sys.stderr, flush=True)
        sys.exit(2)
    except SystemExit as x:                 # riallineamento, punto 6: un controllo di comune_esteso esce con 2
        if isinstance(x.code, str):
            print(f"FERMO punteggia_bt: {x.code}", file=sys.stderr, flush=True)
            sys.exit(2)
        raise
