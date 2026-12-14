#!/usr/bin/env python3
"""Le corsie adattate dell'apertura estesa (piano del test esteso, sezione 4.2 e pacchetto 4; 25/11/2026): i punteggi di
una delle dieci voci adattate sulla run della LISTA v3 sulle run di sviluppo PIU' le run chiuse (S e D) del dataset, con il
codice del lancio richiamato cosi' com'e', in un processo per voce.

COPIA di DOPO_LANCIO_20261117/test_finale/corsie_test.py
  sha256 dell'originale: a23c3fdcf877e8347b2f4670c8d72b63fb9b226c32f14de4208b6c45a1c5b206
  diff: apertura_estesa/diff/corsie_estese.py.diff
Modifiche rispetto all'originale (il resto e' uguale):
 1. testata (questa); import di comune_esteso al posto di comune_test (interfaccia: apertura_estesa/INTERFACCIA_COMUNE.md);
 2. VOCI: le dieci voci adattate della LISTA v3 (nove corsie: E9_costo_max serve due voci), con la chiave senza
    dataset; pca_global tolta (non e' nella LISTA);
 3. il dataset e' un parametro (--dataset, L_tre per difetto; per macchina L_238, L_pro, L_sim): CORRENTE["ds"] al posto
    di C.DS in ambiente_della_cella, estensione, installa_sviluppo_esteso, installa_banco_col_sigillo, corsia_banco,
    voce_della_valle; la configurazione deve essere quella dell'elenco della valle di quel dataset;
 4. corsia_banco: rami nuovi E9_costo_top5 (secondo valore di s_E9_E10.e9, controllo_top5, come la cella del lancio
    s_E9_E10.py:73-86), J1b_stretto (s_J_modelli.py:192-197 e 236-238, controllo_max), D3_theilsen_cpu (main_lancio,
    s_D_theil_sen.py:50-64) e M1_margine (s_S4_macchina.py:93-109, con la conversione FinestreDiMacchinaDiverse come
    M2); E9_costo_max e M2_esaurimento come prima;
 5. corsia «mec» nuova (mec_quota_fuori, esegui_meccanismi dentro lavoratore._lancio_script): le run che il meccanismo
    non punteggia (info run_senza_finestre, run_senza_punteggio, base_mancanti, che esegui_meccanismi scrive senza
    sollevare niente) passano dalla regola 7.12 (run della strada del test con errore di dato: esce col motivo e il
    file si filtra; ogni altro caso, e ogni run di sviluppo, FERMO); col sigillo le run e le accensioni della strada
    del test escono da esegui_meccanismi._sigillate, che altrimenti le rifiuta sempre (esegui_meccanismi.py:868-879);
    in prova --fingi-sigillate prova questa strada fingendo sigillate le run del fold di prova;
 5b. corsia «step» nuova (l1_multimetodo, secondo emendamento del 25/11: esegui_step dentro lavoratore._lancio_script).
    esegui_step non ha guardie sulle sigillate (legge folds.json delle accensioni chieste) ma non ha nemmeno un try per
    run: un errore in una run fa cadere la cella. La corsia segue la run in esegui_step.materiale e marca le eccezioni
    di materiale, conta_tutti, decisione, scalare_metro e punteggio_nodi_step; una run della strada del test con un
    errore di dato (o un Rifiuto di materiale: meta o sessione assente) esce col motivo e la cella si rifa' senza di lei
    (esegui_step.quali_run la salta); ogni altro errore, e ogni run di sviluppo, ferma. Col sigillo
    nucleo.carica_accensioni «solo_test», che serve anche qui per le baseline del blocco (esegui_step.py:1488);
 6. fallimenti forzati con TEST_ESTESO_FORZA_FALLIMENTO (comune_esteso.fallimenti_forzati, col dataset); nella corsia
    mec si forzano in M7.carica_sessione;
 7. col sigillo: comune_esteso.verifica_sigillo_esteso e richiedi_estesa_in_corso (il sigillo esteso ha le due chiavi
    di perimetro.verifica_sigillo, quindi vale come SIGILLO_LANCIO); il protocollo e' solo P0 (decisione D1);
 8. esito_corsia.json porta in piu' dataset, voce_lista, codice coi nomi nuovi, e per la corsia mec lo sblocco delle
    sigillate e le run filtrate; la cartella temporanea locale e' tmp_corsie_estese; i numeri di voce non stanno nel
    codice (secondo emendamento): si leggono da voci_estese.json per l'esito;
 9. solo in prova, con run tolte apposta (fallimenti forzati): il confronto delle righe di sviluppo si fa contro una
    copia del file del lancio senza quelle righe e senza i nodi che restano tutti NaN (lancio_senza_run; prova J1b_FD);
    il confronto del file finale resta quello di prima, contro il file del lancio vero.

Gli adattati sulla run non si riaddestrano (3.28 punto 1): la corsia rifa' la cella del lancio con la lista delle run
allargata, e niente altro:
- banco (E9_costo_max, E9_costo_top5, J1b_stretto, D3_theilsen_cpu, M1_margine, M2_esaurimento): banco_misure con
  BANCO_INSIEME=v1_lancio, BANCO_DATASETS, BANCO_ASSEGNAZIONE e i thread della cella del lancio
  (piano_lancio.ambiente: OMP_NUM_THREADS=4); si cambiano solo run_del_lancio (le run del test in piu') e CACHE
  (privata, su disco locale). Le funzioni del modello e la scrittura (banco_misure.scrivi) sono quelle del lancio;
  sys.argv[0] e' lo script del lancio, cosi' md5_script e identita' del modello restano le sue;
- bc (rel_residuo#ac675e8bda), mec (mec_quota_fuori#44136fa355) e step (l1_multimetodo#3e0e94a5ac):
  lavoratore.ada_lancio con la chiamata della cella
  del lancio (celle/<firma>.json), i gettoni del motore (2 thread) e cwd il repo; si cambiano solo
  nucleo.sviluppo_lancio (le run del test in piu', fold «S» o «D») e, col sigillo,
  nucleo.carica_accensioni(sigillate="solo_test"), che chiede il sigillo verificato.

Run del test che non si riesce a punteggiare (regola 7.12, «si conta e si dichiara»): una run S o D il cui punteggio
fallisce per un errore di dato esce dal file col motivo, in esito_corsia.json «run_del_test_non_punteggiate», e la
corsia va avanti; ogni altro errore (I/O, memoria, tipo non riconosciuto) ferma la corsia. Una run di SVILUPPO che
fallisce ferma tutto. In prova il fallimento si forza con TEST_ESTESO_FORZA_FALLIMENTO=run[:tipo[:conf[:prot[:ds]]]]
(rifiutata col sigillo); il tipo «macchina» (M1 e M2) toglie l'ultima finestra di macchina nella sola chiamata di
serie_macchina.

Modi:
  --prova                  niente sigillo, niente run del test: la cella del lancio rifatta, da confrontare col file
                           del lancio (al bit, o nella tolleranza di comune_esteso.TOLLERANZA_COME);
  --prova-estensione K     niente sigillo: le run del fold K passano dalla stessa strada delle run del test (gruppo
                           --gruppo-prova, «S» per difetto, oppure «D»); con K = 0 il file finale torna al lancio;
  --sigillo SIGILLO.json   il test: sigillo esteso verificato, apertura estesa in corso, SIGILLO_LANCIO
                           nell'ambiente; le run di sviluppo rifatte devono tornare col lancio, altrimenti FERMO
                           (uscita 3); il file del test e' il file del lancio al bit piu' le run S e D punteggiate.
Uscita: --out (cartella nuova) con il npz, finale/, esito_corsia.json e il log.

Correzioni dopo la revisione indipendente (25/11/2026, 16:30; copia di prima in
apertura_estesa/prima_delle_correzioni_revisione/corsie_estese.py, sha256 b1601948..., diff in
apertura_estesa/diff/correzioni_revisione__corsie_estese.py.diff):
 R3 (revisione A, difetto 2) col sigillo, come prima cosa del ramo e prima di qualunque lettura, si rifiutano
    PERIMETRO_PROVA, APERTURE_TEST_FINALE, REGISTRO_LANCIO e PERIMETRO_ACCENSIONI (come giudizio_esteso.py e
    punteggia_bt.py): un sigillo di prova con le variabili di prova non apre le run chiuse vere;
 R4 (revisione A, difetto 7) corsia mec: la cintura. Quando lo sblocco e' attivo (col sigillo, o in prova con
    --fingi-sigillate con_sblocco), prima di chiamare _lancio_script la corsia si ferma se un'accensione della strada
    del test sta fra le accensioni del pozzo che vanno a prepara (--fold-addestramento); --fingi-nel-pozzo (solo in
    prova, solo con --fingi-sigillate con_sblocco) mette nel pozzo un'accensione del fold di prova, per provarla.

Uso:
  $V -I -B corsie_estese.py --configurazione E9_costo_max@L_tre --protocollo P0 --out DIR --prova
  $V -I -B corsie_estese.py --configurazione M1_margine --dataset L_238 --protocollo P0 --out DIR --prova
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import comune_esteso as C  # noqa: E402

BANCO = C.ORC / "onde" / "screening_20261021" / "tabelle" / "classifica_20261022"
# le dieci voci adattate della LISTA v3 (secondo emendamento del 25/11), per configurazione: la corsia. La chiave e' la
# configurazione senza il dataset: su L_tre e L_238_pro l'elenco della valle la scrive «<chiave>@<ds>», sui dataset per
# macchina «<chiave>». Nessun numero di voce qui: i numeri si leggono da voci_estese.json (pacchetto 2), solo per
# scriverli nell'esito; E9_costo_max serve due voci (Step e Broken Correlation) con lo stesso file.
VOCI = {
    "E9_costo_top5": dict(corsia="banco", modello="E9_costo_top5", script="s_E9_E10.py"),
    "E9_costo_max": dict(corsia="banco", modello="E9_costo_max", script="s_E9_E10.py"),
    "J1b_stretto": dict(corsia="banco", modello="J1b_stretto", script="s_J_modelli.py"),
    "mec_quota_fuori#44136fa355": dict(corsia="mec", modello="mec_quota_fuori"),
    "rel_residuo#ac675e8bda": dict(corsia="bc", modello="rel_residuo"),
    "M2_esaurimento": dict(corsia="banco", modello="M2_esaurimento", script="s_S4_macchina.py"),
    "M1_margine": dict(corsia="banco", modello="M1_margine", script="s_S4_macchina.py"),
    "D3_theilsen_cpu": dict(corsia="banco", modello="D3_theilsen_cpu", script="s_D_theil_sen.py"),
    "l1_multimetodo#3e0e94a5ac": dict(corsia="step", modello="l1_multimetodo"),
}
VOCI_ESTESE = QUI / "voci_estese.json"


def voci_della_lista(chiave):
    """I numeri di voce di questa configurazione in voci_estese.json (pacchetto 2), con la LISTA che il file dichiara;
    solo per l'esito, la corsia non ne dipende."""
    if not VOCI_ESTESE.is_file():
        return dict(file=None, voci=None)
    d = json.loads(VOCI_ESTESE.read_text())
    return dict(file=str(VOCI_ESTESE), sha256=C.sha256(VOCI_ESTESE), lista=d.get("lista"),
                voci=[v.get("voce_n") for v in d.get("voci", []) if str(v.get("configurazione", "")).split("@")[0] == chiave])
DATASET_CORSIE = ("L_tre", "L_238", "L_pro", "L_sim")          # pool (L_tre) o per macchina (piano 4.2)
REGOLA = ("piano del test esteso 24/11 (sezione 4.2, pacchetto 4), emendamenti del 25/11 (LISTA v3); registro 3.28 punto 1; "
          "corsie copiate da quelle dell'apertura ufficiale del 24/11")
TMP_LOCALE = QUI / "tmp_corsie_estese"
ENV_FORZA = C.ENV_FORZA
NON_PUNTEGGIATE = {}          # {run: motivo} delle run del test che non si sono potute punteggiare
MACCHINA = ("global_cpu_pct", "global_ram_avail_mb")     # le colonne che serie_macchina chiede (s_S4_macchina.py:21)


class FinestreDiMacchinaDiverse(ValueError):
    """Ripresa del 24/11 (registro di metodo, sotto la 3.34; decisione di <AUTHOR>): serie_macchina del lancio
    (legacy/campaign_20261017/bench/s_S4_macchina.py:21-22) esce con SystemExit quando una run ha finestre di macchina
    in numero diverso dalle finestre dei nodi. Per una run del test e' un errore di dato (regola 7.12): la run esce
    dalla sola voce (M2 o M1), col motivo. Per una run di sviluppo ferma tutto, come prima."""


def prefisso_tmp(out):
    """Il nome della cartella temporanea locale della corsia: l'impronta della sua uscita piu' il nome, cosi' il driver
    toglie solo le proprie."""
    import hashlib  # noqa: PLC0415
    return f"{hashlib.sha256(str(Path(out).resolve()).encode()).hexdigest()[:12]}_{Path(out).name}"


CORRENTE = {"conf": None, "prot": None, "ds": C.DS}     # voce, protocollo e dataset di questa corsia


def forzate():
    """In prova: {run: tipo} dei fallimenti forzati per questa corsia (comune_esteso.fallimenti_forzati)."""
    return C.fallimenti_forzati(CORRENTE["conf"], CORRENTE["prot"], dataset=CORRENTE["ds"])


def cartella():
    """La cartella del dataset di questa corsia."""
    return C.cartella_dataset(CORRENTE["ds"])


def ambiente_della_cella(corsia, protocollo, out):
    """Le variabili del processo come nella cella del lancio (prima di importare il banco, che le legge all'import)."""
    for v in ("MLFLOW_LANCIO", "BANCO_FOLD", "BANCO_SEME", "BANCO_RIPETIZIONE", "BANCO_PROTOCOLLO",
              "LANCIO_PROTOCOLLO", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ.pop(v, None)
    # pseudo-run e copie dei meta (solo meta.json, soglie.py:1704-1727) su disco LOCALE, come nel lancio (/tmp): su
    # <CAMPAIGN_STORAGE> la cancellazione della cartella temporanea fallisce («Directory not empty», prova del 24/11)
    tmp = TMP_LOCALE / f"{prefisso_tmp(out)}_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=False)
    os.environ["TMPDIR"] = str(tmp)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if corsia == "banco":                        # piano_lancio.ambiente (cella cpu)
        os.environ.update(BANCO_INSIEME="v1_lancio", BANCO_DATASETS=str(C.RADICE), BANCO_ASSEGNAZIONE=str(C.ASS),
                          BANCO_DATASET=CORRENTE["ds"], BANCO_USCITA=str(Path(out) / "npz"), OMP_NUM_THREADS="4")
        if protocollo != "P0":
            os.environ["BANCO_PROTOCOLLO"] = protocollo
    else:                                        # bc, mec e step: motore.py:1394-1396, gettoni per cella 2 (motore.py:2871)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "2"
        if protocollo != "P0":
            os.environ["LANCIO_PROTOCOLLO"] = protocollo
    os.environ["PYTHONUNBUFFERED"] = "1"


def estensione(modo, k_prova, protocollo, gruppo_prova="S"):
    """{run: (accensione, macchina, gruppo)} delle run che entrano dalla strada del test, e {run: motivo} di quelle
    lasciate fuori. Col sigillo: le run S e D del dataset; in prova: il fold k_prova con gruppo gruppo_prova."""
    if modo == "sigillo":
        return C.run_del_test(cartella(), protocollo)
    if modo == "prova_estensione":
        import nucleo  # noqa: PLC0415
        cart = cartella()
        sv = nucleo.sviluppo_lancio(cart, str(C.ASS))
        # come per le run del test (comune_esteso.run_del_test): su P1 solo le run con la gamba P1
        return {r: (a, m, gruppo_prova) for r, (a, m, f) in sv["run"].items() if f == k_prova
                and (protocollo == "P0" or (cart / protocollo / r / "meta.json").is_file())}, {}
    return {}, {}


def installa_sviluppo_esteso(extra):
    """nucleo.sviluppo_lancio con le run del test in piu' (fold «S» o «D»): la vedono ada_lancio e riferimento_p1.
    Legge il dizionario `extra` a ogni chiamata, quindi una run tolta da `extra` sparisce anche da qui."""
    import nucleo  # noqa: PLC0415
    vera = nucleo.sviluppo_lancio

    def sviluppo_esteso(percorso, assegnazione_file):
        sv = copy.deepcopy(vera(percorso, assegnazione_file))
        if not extra or Path(percorso).resolve() != cartella().resolve():
            return sv
        for r, (a, m, G) in extra.items():
            sv["run"][r] = (a, m, G)
            sv["fuori"].pop(r, None)
            sv["accensioni"][a] = (m, G)
        sv["run"] = dict(sorted(sv["run"].items()))
        sv["accensioni"] = dict(sorted(sv["accensioni"].items()))
        return sv

    sviluppo_esteso._vera = vera
    nucleo.sviluppo_lancio = sviluppo_esteso


def installa_banco_col_sigillo():
    """Col sigillo: il banco delle accensioni con le sigillate e il test della divisione (nucleo, modo «solo_test»,
    che chiede SIGILLO_LANCIO verificato: nucleo.py:515-516)."""
    import nucleo  # noqa: PLC0415
    vera = nucleo.carica_accensioni

    def con_test(percorso, **kw):
        if Path(percorso).resolve() == cartella().resolve():
            kw = dict(kw, sigillate="solo_test")
        return vera(percorso, **kw)

    nucleo.carica_accensioni = con_test


def riferimenti_p1(extra, protocollo):
    """Correzione 8: il riferimento P1 usato per ogni run del test (quello del meta, o quello che riferimento_p1 ha
    scelto per la cella). Si chiama dopo la corsia, quando il riferimento della cella e' attivo."""
    if protocollo == "P0" or not extra:
        return {}
    import riferimento_p1 as R1  # noqa: PLC0415
    cart = cartella()
    cambia = dict((R1.ATTIVA or {}).get("cambia") or {})
    try:
        import i_varianti_ingresso as I  # noqa: PLC0415
        cambia.update({r: b for (ds, r), b in (I.RIF_CELLA or {}).items() if ds == CORRENTE["ds"]})
    except ImportError:
        pass
    out = {}
    for r in sorted(extra):
        f = cart / protocollo / r / "meta.json"
        meta = Path(json.loads(f.read_text())["baseline_session"]).name if f.is_file() else None
        out[r] = dict(riferimento=cambia.get(r, meta), riferimento_del_meta=meta, cambiato=r in cambia)
    return out


# ---------------------------------------------------------------- corsia del banco
def corsia_banco(voce, protocollo, out, extra):
    sys.path.insert(0, str(BANCO))
    sys.argv[0] = str(BANCO / voce["script"])          # impronte(): md5_script e script del lancio
    import banco_misure as B  # noqa: PLC0415
    import i_varianti_ingresso as I  # noqa: PLC0415
    import riferimento_p1 as R1  # noqa: PLC0415
    B.CACHE = Path(os.environ["TMPDIR"]) / "cache_privata"   # mai la cache comune; su disco locale, tolta alla fine
    vera_rdl = B.run_del_lancio
    iniziali = set(extra)          # in prova il fold K e' anche sviluppo: dalla strada del test e da nessun'altra

    def run_del_lancio_test(ds):
        tenute, fuori = vera_rdl(ds)
        if ds != CORRENTE["ds"] or not iniziali:
            return tenute, fuori
        tenute = {r: v for r, v in tenute.items() if r not in iniziali}
        for r, (a, m, G) in extra.items():
            tenute[r] = (a, m, G)
            fuori.pop(r, None)
        return dict(sorted(tenute.items())), fuori

    B.run_del_lancio = run_del_lancio_test
    installa_sviluppo_esteso(extra)                     # riferimento_p1 (solo P1) vede le run del test
    vera_matrici = I.matrici
    stato = {"run": None}

    def matrici_seguite(ds, run, allow):
        stato["run"] = run
        f = forzate()
        if run in f and f[run] == "macchina":          # in prova (ripresa del 24/11): una finestra di macchina in
            P, T, a, b = vera_matrici(ds, run, allow)  # meno, solo nella chiamata di serie_macchina
            if tuple(allow) == MACCHINA:
                T = T.iloc[:-1]
            return P, T, a, b
        if run in f:
            C.solleva_forzato(f[run])
        return vera_matrici(ds, run, allow)

    I.matrici = matrici_seguite
    ds = CORRENTE["ds"]
    # la lettura: se fallisce su una run del test, quella esce col motivo e si rifa' la lettura senza di lei
    for _tentativo in range(len(extra) + 1):
        try:
            dati = B.carica(ds)
            break
        except Exception as e:                          # noqa: BLE001
            r = stato["run"]
            if r not in extra or not C.e_errore_di_dato(e):  # seconda revisione, punto 1: l'I/O ferma la corsia
                raise
            NON_PUNTEGGIATE[r] = f"lettura: {type(e).__name__}: {e}"[:300]
            extra.pop(r)
            B._IN_MEMORIA.clear()
            R1._TAVOLE.clear()
    else:
        raise SystemExit("corsia banco: troppe run del test non lette")

    def modello_per_run(fn):
        p = {}
        for nome, r in list(dati.items()):
            try:
                p[nome] = fn(r)
            except Exception as e:                      # noqa: BLE001
                if nome not in extra or not C.e_errore_di_dato(e):
                    raise
                NON_PUNTEGGIATE[nome] = f"modello: {type(e).__name__}: {e}"[:300]
                extra.pop(nome)
                del dati[nome]                          # lo stesso dizionario che scrivi() rilegge con carica()
        return p

    det = {}
    if voce["modello"] in ("E9_costo_max", "E9_costo_top5"):
        # la cella del lancio (s_E9_E10.py:66-86) scrive i due file dalla stessa chiamata e9(r) = (max, top5, nodi)
        import s_E9_E10 as S  # noqa: PLC0415
        nome = voce["modello"]
        quale = 0 if nome == "E9_costo_max" else 1
        with B.cella([nome], ds, continua=False):
            uscite = modello_per_run(S.e9)
            p = {k: v[quale] for k, v in uscite.items()}
            nd = {k: v[2] for k, v in uscite.items()}
            e9c = ("Mahalanobis Ledoit-Wolf del residuo costo dato lavoro del nodo; NaN per i nodi senza colonne di "
                   "lavoro o di costo")
            ctl = B.controllo_max() if nome == "E9_costo_max" else B.controllo_top5()
            f = B.scrivi(nome, ds, p, scalare=f"{nome}, MISURA_IDEE_20261024.md",
                         pozzo_in_campione=False, nodi=nd, attribuzione="nodo", come=e9c, controllo=ctl)
    elif voce["modello"] == "J1b_stretto":
        # la cella del lancio (s_J_modelli.py:176-197 e 230-238): colonne «stretto», residui con beta ristretto,
        # per_nodo sui |q|, finestra = massimo sui nodi, controllo_max. salva_nodi non si chiama: col BANCO_USCITA della
        # cella esce subito (s_J_modelli.py:160) e la corsia non scrive mai nella cache comune dei nodi
        import numpy as np  # noqa: PLC0415
        import s_J_modelli as S  # noqa: PLC0415
        import s_J_comune as J  # noqa: PLC0415
        det["cache_nodi_comune"] = str(S.NODI)        # la prova confronta l'elenco prima e dopo, senza leggere i file

        def j1b(r):
            cols = J.colonne_tenute(r, "stretto")
            qb = S.residui(r, cols, True)
            Mb, nomi = S.per_nodo(r, cols, np.abs(qb))
            return Mb.max(axis=1)[r.idx], (Mb[r.idx], nomi)

        with B.cella(["J1b_stretto"], ds, continua=False):
            uscite = modello_per_run(j1b)
            p = {k: v[0] for k, v in uscite.items()}
            nd = {k: v[1] for k, v in uscite.items()}
            f = B.scrivi("J1b_stretto", ds, p, scalare="J1b_stretto, misure_20261024/J.md", pozzo_in_campione=False,
                         nodi=nd, attribuzione="nodo", come="media dei 3 |q| piu' alti fra le serie del nodo (per_nodo)",
                         controllo=B.controllo_max())
    elif voce["modello"] == "D3_theilsen_cpu":
        # main_lancio (s_D_theil_sen.py:50-64), variante cpu: niente nodi, niente pozzo_in_campione
        import s_D_theil_sen as S  # noqa: PLC0415
        import s_D_comune as D  # noqa: PLC0415
        with B.cella(["D3_theilsen_cpu"], ds, continua=False):
            p = modello_per_run(lambda r: S.punteggio(r, "cpu")[0])
            f = B.scrivi("D3_theilsen_cpu", ds, p, scalare="max_serie_pendenza_theil_sen_30_su_mad_rif",
                         variante="cpu", finestra=D.L)
    elif voce["modello"] in ("M2_esaurimento", "M1_margine"):
        import s_S4_macchina as S  # noqa: PLC0415

        def macchina(r):
            try:
                return S.serie_macchina(ds, r)
            except SystemExit as e:                     # ripresa del 24/11: FinestreDiMacchinaDiverse
                if "finestre di macchina contro" in str(e):
                    raise FinestreDiMacchinaDiverse(str(e)) from None
                raise

        if voce["modello"] == "M2_esaurimento":
            def m2(r):
                cpu, mem = macchina(r)
                return S.m2(cpu, mem, r.idx)

            with B.cella(["M2_esaurimento"], ds, continua=False):
                p = modello_per_run(m2)
                f = B.scrivi("M2_esaurimento", ds, p, scalare="M2_esaurimento, S4 di MISURA_IDEE_20261024.md",
                             pozzo_in_campione=False, attribuzione=B.NON_ATTRIBUISCE,
                             come="pendenze Theil-Sen dei totali global_cpu_pct e global_ram_avail_mb della macchina")
        else:
            def m1(r):
                cpu, mem = macchina(r)
                return S.m1(cpu, mem, r.n_rif, r.idx)

            with B.cella(["M1_margine"], ds, continua=False):
                p = modello_per_run(m1)
                f = B.scrivi("M1_margine", ds, p, scalare="M1_margine, S4 di MISURA_IDEE_20261024.md",
                             pozzo_in_campione=False, attribuzione=B.NON_ATTRIBUISCE,
                             come="legge solo global_cpu_pct e global_ram_avail_mb della macchina")
    else:
        raise SystemExit(f"corsia banco: modello {voce['modello']} non previsto")
    return Path(f), dict(det, cache=str(B.CACHE), run_nel_banco=len(dati))


# ---------------------------------------------------------------- corsie del lavoratore (bc e mec)
def cella_del_lancio(voce_valle, corsia):
    f_lancio = Path(voce_valle["file"][0])
    onda = f_lancio.parents[3]
    firma = f_lancio.parent.name
    cella = json.loads((onda / "celle" / f"{firma}.json").read_text())
    if cella.get("firma") != firma:
        raise SystemExit(f"cella {firma}: firma diversa nel JSON")
    ch = dict(cella.get("chiamata") or {})
    if ch.get("esecutore_lancio") != corsia:
        raise SystemExit(f"cella {firma}: esecutore_lancio {ch.get('esecutore_lancio')!r}, atteso {corsia!r}")
    if Path(ch.get("dataset", "")).resolve() != cartella().resolve():
        raise SystemExit(f"cella {firma}: dataset {ch.get('dataset')} diverso da {cartella()}")
    return onda, firma, cella


def esegui_cella(cella, out):
    import lavoratore as L  # noqa: PLC0415
    chiamata = dict(cella.get("chiamata") or {})
    chiamata["perrun_dir"] = str(Path(out) / "esiti" / "perrun")   # uscita = out/esiti/lancio/<firma>
    risultati = []
    L.ada_lancio(chiamata, cella, lambda sotto, res: risultati.append(res))
    if len(risultati) != 1:
        raise SystemExit(f"ada_lancio: {len(risultati)} risultati, atteso uno")
    return risultati[0]


def corsia_bc(voce_valle, out, extra, col_sigillo):
    onda, firma, cella = cella_del_lancio(voce_valle, "bc")
    os.chdir(str(C.REPO))                               # motore.py:1430, cwd del lavoratore
    import lavoratore as L  # noqa: PLC0415
    from ros2_l2_detector import eval_harness as H  # noqa: PLC0415
    installa_sviluppo_esteso(extra)
    if col_sigillo:
        installa_banco_col_sigillo()
    if forzate():                                       # solo in prova (main lo rifiuta col sigillo)
        vera_prep = H._prepare_run

        def prep_forzata(run_dir, *aa, **kk):
            f = forzate()
            if Path(run_dir).name in f:
                C.solleva_forzato(f[Path(run_dir).name])
            return vera_prep(run_dir, *aa, **kk)

        H._prepare_run = prep_forzata
    vero_metro = L._punteggi_del_metro_bc

    def metro_con_regola(**kw):
        """run_fallite del lavoratore: quelle del test escono col motivo (correzione 5), quelle di sviluppo restano e
        fanno fermare _lancio_bc come nel lancio."""
        res = vero_metro(**kw)
        fallite = dict(res.get("run_fallite") or {})
        for r in sorted(fallite):
            if r in extra:
                # seconda revisione, punto 1: il lavoratore registra «Tipo: messaggio» (lavoratore.py:909-910); solo un
                # errore di dato riconosciuto fa uscire la run, ogni altro ferma la corsia (resta la ripresa)
                if not C.e_errore_di_dato_dal_testo(fallite[r]):
                    raise SystemExit(f"FERMO: la run del test {r} e' fallita con un errore che non e' di dato "
                                     f"({fallite[r]}): la corsia si ferma, resta la ripresa prima dei giudizi")
                NON_PUNTEGGIATE[r] = f"lavoratore, run_fallite: {fallite.pop(r)}"[:300]
        res["run_fallite"] = fallite
        res["run_del_test_non_punteggiate"] = {r: v for r, v in NON_PUNTEGGIATE.items()}
        return res

    L._punteggi_del_metro_bc = metro_con_regola
    ris = esegui_cella(cella, out)
    for r in NON_PUNTEGGIATE:
        extra.pop(r, None)
    return Path(ris["file_punteggi"]), dict(firma=firma, onda=str(onda), n_run=ris.get("n_run"),
                                            n_righe=ris.get("n_righe"))


# esiti di _PunteggiatoreM7 che non sono eccezioni (esegui_meccanismi.py:2627-2629, 2650-2675): condizioni del dato
# della run, deterministiche, mai di I/O
ESITI_DI_DATO_MEC = ("senza_stato", "vuota", "test_vuoto")
_ECCEZIONE = re.compile(r"^[A-Z][A-Za-z0-9_.]*\s*:")       # «Tipo: messaggio» (esegui_meccanismi.py:1207, 2398)


def motivo_mec(campo, motivo):
    """Il testo dell'esito del meccanismo dentro le chiavi dell'info (run_senza_finestre lo mette dopo «non letta coi
    bordi: », esegui_meccanismi.py:2454-2455)."""
    t = str(motivo)
    if campo == "run_senza_finestre" and "non letta coi bordi: " in t:
        t = t.split("non letta coi bordi: ", 1)[1]
    return t.strip()


def e_dato_mec(testo):
    """Errore di dato nella corsia mec: un'eccezione di dato («Tipo: messaggio» con Tipo fra NOMI_ERRORI_DI_DATO), o un
    esito del meccanismo che non e' un'eccezione (ESITI_DI_DATO_MEC). Ogni altra eccezione (OSError, PermissionError
    della sorveglianza, MemoryError, ...) e ogni testo sconosciuto non lo sono."""
    t = str(testo).strip()
    if C.e_errore_di_dato_dal_testo(t):
        return True
    if _ECCEZIONE.match(t):
        return False
    return any(t == e or t.startswith(e + ":") or t.startswith(e + " ") for e in ESITI_DI_DATO_MEC)


SBLOCCO = {}                  # corsia mec: che cosa e' uscito da esegui_meccanismi._sigillate (soli conteggi)


def corsia_mec(voce_valle, out, extra, col_sigillo, fingi=None, nel_pozzo=False):
    """mec_quota_fuori (corsia orc_mec_g2): lavoratore.ada_lancio -> _lancio_script -> esegui_meccanismi.main ->
    _esegui_m7 (M7b, aggregatore quota_fuori) -> _metro_pozzo_e_file. Ganci, tutti nello stesso processo:
    - nucleo.sviluppo_lancio con le run del test (come bc), e col sigillo nucleo.carica_accensioni «solo_test»;
    - esegui_meccanismi._sigillate senza le run e le accensioni della strada del test, solo col sigillo (o in prova con
      --fingi-sigillate con_sblocco): prepara (esegui_meccanismi.py:868-879) rifiuta sempre le giudicate sigillate;
      con --fingi-sigillate (solo in prova) perimetro.richiedi_sigillo di esegui_meccanismi non si ferma, al posto del
      sigillo che in prova non c'e';
    - esegui_meccanismi._metro_pozzo_e_file: dopo la scrittura, le run senza punteggio passano dalla regola 7.12;
    - in prova, M7.carica_sessione solleva per le sessioni «<run>__...» delle run forzate."""
    onda, firma, cella = cella_del_lancio(voce_valle, "mec")
    os.chdir(str(C.REPO))                               # motore.py:1430, cwd del lavoratore
    import lavoratore as L  # noqa: PLC0415
    installa_sviluppo_esteso(extra)
    if col_sigillo:
        installa_banco_col_sigillo()
    fermi = []
    vero_ls = L._lancio_script

    def lancio_script_con_regola(ch, cella_, ds, sv, pozzo, giud, uscita, seme, corsia):
        import importlib  # noqa: PLC0415
        import motore  # noqa: F401, PLC0415           # lo stesso ordine d'import di _lancio_script (lavoratore.py:2532-2534)
        EM = importlib.import_module("esegui_meccanismi")
        cart = cartella()
        vere_sig = EM._sigillate

        def sigillate_della_corsia(dataset):
            run_sig, fold_sig = vere_sig(dataset)
            if Path(dataset).resolve() != cart.resolve():
                return run_sig, fold_sig
            run_sig, fold_sig = set(run_sig), set(fold_sig)
            acc_extra = {a for (a, _m, _G) in extra.values()}
            if fingi:                                   # solo in prova: le run del fold di prova fatte «sigillate»
                SBLOCCO["finte_run"] = len(set(extra) - run_sig)
                SBLOCCO["finte_accensioni"] = len(acc_extra - fold_sig)
                run_sig |= set(extra)
                fold_sig |= acc_extra
            if col_sigillo or fingi == "con_sblocco":
                SBLOCCO["run_tolte_da_sigillate"] = len(run_sig & set(extra))
                SBLOCCO["accensioni_tolte_da_sigillate"] = len(fold_sig & acc_extra)
                run_sig -= set(extra)
                fold_sig -= acc_extra
            return run_sig, fold_sig

        if col_sigillo or fingi:
            EM._sigillate = sigillate_della_corsia
        vero_rs = EM.perimetro.richiedi_sigillo
        if fingi:                                       # solo in prova: il sigillo «verificato» per le finte sigillate,
            def rs_finto(motivo):                       # cosi' prepara arriva al controllo delle righe 868-879
                SBLOCCO.setdefault("richiedi_sigillo_finto", []).append(str(motivo)[:200])

            EM.perimetro.richiedi_sigillo = rs_finto
        vero_metro = EM._metro_pozzo_e_file

        def metro_con_regola(ctx, seme_, iface, stato, risultati):
            m = vero_metro(ctx, seme_, iface, stato, risultati)
            for campo in ("run_senza_finestre", "run_senza_punteggio", "base_mancanti"):
                for chiave, motivo in sorted((m.get(campo) or {}).items()):
                    r, _, ruolo = str(chiave).rpartition("/")
                    testo = motivo_mec(campo, motivo)
                    if r not in extra:
                        fermi.append(f"run di sviluppo {r} ({ruolo}) senza punteggio nei meccanismi, {campo}: {motivo}")
                    elif not e_dato_mec(testo):
                        fermi.append(f"la run del test {r} ({ruolo}) e' fallita con un errore che non e' di dato "
                                     f"({campo}: {motivo})")
                    else:
                        NON_PUNTEGGIATE.setdefault(r, f"meccanismi, {campo} {ruolo}: {motivo}"[:300])
            if fermi:
                raise SystemExit("FERMO: " + "; ".join(fermi)[:2000])
            return m

        EM._metro_pozzo_e_file = metro_con_regola
        M7 = None
        if forzate():                                   # solo in prova (main lo rifiuta col sigillo)
            M7 = importlib.import_module("M7_quantili_per_entita")
            vera_cs = M7.carica_sessione

            def cs_forzata(dataset, nome):
                n = M7.nome_sessione(nome)
                for r, tipo in forzate().items():
                    if n.startswith(f"{r}__"):
                        C.solleva_forzato(tipo)
                return vera_cs(dataset, nome)

            M7.carica_sessione = cs_forzata
        try:
            acc_test = {a for (a, _m, _G) in extra.values()}
            if nel_pozzo:                               # R4, solo in prova: un'accensione del fold di prova nel pozzo
                pozzo = list(pozzo) + [sorted(acc_test)[0]]
            if col_sigillo or fingi == "con_sblocco":   # R4: la cintura dello sblocco
                dentro = acc_test & set(pozzo)
                if dentro:
                    fermi.append(f"cintura dello sblocco: {len(dentro)} accensioni della strada del test stanno fra le "
                                 f"accensioni del pozzo passate a prepara (revisione A, difetto 7)")
                    raise SystemExit("FERMO: " + "; ".join(fermi)[:2000])
            return vero_ls(ch, cella_, ds, sv, pozzo, giud, uscita, seme, corsia)
        except RuntimeError as e:
            if fermi:                                   # il SystemExit del gancio esce da esegui_meccanismi come rc 2
                raise SystemExit("FERMO: " + "; ".join(fermi)[:2000]) from e
            raise
        finally:
            EM._sigillate, EM._metro_pozzo_e_file = vere_sig, vero_metro
            EM.perimetro.richiedi_sigillo = vero_rs
            if M7 is not None:
                M7.carica_sessione = vera_cs

    L._lancio_script = lancio_script_con_regola
    ris = esegui_cella(cella, out)
    f = Path(ris["file_punteggi"])
    det = dict(firma=firma, onda=str(onda), n_run=ris.get("n_run"), n_righe=ris.get("n_righe"),
               sigillate_della_corsia=dict(SBLOCCO), fingi_sigillate=fingi)
    if NON_PUNTEGGIATE:                                 # il meccanismo le ha scritte a NaN (o senza righe): fuori
        (Path(out) / "filtrato").mkdir()
        f_filtrato = Path(out) / "filtrato" / f.name
        togli_run_dal_file(f, sorted(NON_PUNTEGGIATE), f_filtrato)
        det.update(file_della_cella=str(f), sha256_file_della_cella=C.sha256(f))
        f = f_filtrato
    for r in NON_PUNTEGGIATE:
        extra.pop(r, None)
    return f, det


# funzioni di esegui_step che girano sulla run corrente: un'eccezione che ne esce si attribuisce a quella run
FUNZIONI_STEP = ("conta_tutti", "decisione", "scalare_metro", "punteggio_nodi_step", "togli_bordi")


def corsia_step(voce_valle, out, extra, col_sigillo):
    """l1_multimetodo (corsia orc_step): lavoratore.ada_lancio -> _lancio_script (corsia «step») -> esegui_step.main.
    Ganci, tutti nello stesso processo: nucleo.sviluppo_lancio con le run del test (come bc), col sigillo
    nucleo.carica_accensioni «solo_test»; in esegui_step: materiale segue la run corrente (e in prova solleva per le
    run forzate), le FUNZIONI_STEP marcano l'eccezione con la run corrente, quali_run salta le run del test gia' uscite.
    Una run del test che fallisce per un errore di dato esce col motivo e la cella si rifa' da capo senza di lei."""
    onda, firma, cella = cella_del_lancio(voce_valle, "step")
    os.chdir(str(C.REPO))                               # motore.py:1430, cwd del lavoratore
    import lavoratore as L  # noqa: PLC0415
    installa_sviluppo_esteso(extra)
    if col_sigillo:
        installa_banco_col_sigillo()
    salta, stato, ultimo = set(), {"run": None}, {}
    vero_ls = L._lancio_script

    def lancio_script_con_regola(ch, cella_, ds, sv, pozzo, giud, uscita, seme, corsia):
        import importlib  # noqa: PLC0415
        import motore  # noqa: F401, PLC0415           # lo stesso ordine d'import di _lancio_script (lavoratore.py:2532-2534)
        ES = importlib.import_module("esegui_step")
        vere = {n: getattr(ES, n) for n in FUNZIONI_STEP + ("materiale", "quali_run")}

        def marca(nome):
            vera = vere[nome]

            def f(*aa, **kk):
                try:
                    return vera(*aa, **kk)
                except Exception as e:                  # noqa: BLE001
                    ultimo.setdefault("errore", (stato["run"], e, nome))
                    raise
            return f

        def materiale(ds_, protocollo, rid, *aa, **kk):
            stato["run"] = rid
            try:
                f = forzate()                           # solo in prova (main lo rifiuta col sigillo)
                if rid in f:
                    C.solleva_forzato(f[rid])
                return vere["materiale"](ds_, protocollo, rid, *aa, **kk)
            except Exception as e:                      # noqa: BLE001
                ultimo.setdefault("errore", (rid, e, "materiale"))
                raise

        def quali_run(ds_, protocollo, giudicati, lettore):
            run, man = vere["quali_run"](ds_, protocollo, giudicati, lettore)
            return [x for x in run if x["run_id"] not in salta], man

        for n in FUNZIONI_STEP:
            setattr(ES, n, marca(n))
        ES.materiale, ES.quali_run = materiale, quali_run
        try:
            return vero_ls(ch, cella_, ds, sv, pozzo, giud, uscita, seme, corsia)
        finally:
            for n, f in vere.items():
                setattr(ES, n, f)

    L._lancio_script = lancio_script_con_regola
    tentativi = []
    for _tentativo in range(len(extra) + 1):
        ultimo.clear()
        stato["run"] = None
        try:
            ris = esegui_cella(cella, out)
            break
        except Exception as e:                          # noqa: BLE001
            if "errore" not in ultimo:
                raise
            rid, err, dove = ultimo["errore"]
            # l'errore e' quello che ha fatto cadere la cella: lo stesso oggetto, o il rc 3 di esegui_step per un Rifiuto
            stessa = e is err or (type(err).__name__ == "Rifiuto" and isinstance(e, RuntimeError))
            if not stessa or rid not in extra:
                raise
            if rid in salta:
                raise SystemExit(f"FERMO: la run del test {rid} e' fallita di nuovo dopo essere stata tolta")
            if not (C.e_errore_di_dato(err) or (type(err).__name__ == "Rifiuto" and dove == "materiale")):
                raise SystemExit(f"FERMO: la run del test {rid} e' fallita con un errore che non e' di dato "
                                 f"({type(err).__name__}: {err}, in {dove}): la corsia si ferma, resta la ripresa "
                                 "prima dei giudizi") from e
            NON_PUNTEGGIATE[rid] = f"esegui_step, {dove}: {type(err).__name__}: {err}"[:300]
            salta.add(rid)
            tentativi.append(dict(run=rid, dove=dove, errore=type(err).__name__))
    else:
        raise SystemExit("corsia step: troppe run del test non punteggiate")
    for r_ in NON_PUNTEGGIATE:
        extra.pop(r_, None)
    return Path(ris["file_punteggi"]), dict(firma=firma, onda=str(onda), n_run=ris.get("n_run"),
                                            n_righe=ris.get("n_righe"), celle_rifatte_senza_run=tentativi)


def togli_run_dal_file(f, run, f_out):
    """Il file della cella senza le righe delle run del test non punteggiate (regola 7.12), il resto al bit."""
    import numpy as np  # noqa: PLC0415
    D = C._senza_run(C.carica_npz(f), set(run))
    info = dict(D.pop("info"))
    info["righe_tolte_run_del_test_non_punteggiate"] = dict(file=str(f), sha256=C.sha256(f), run=sorted(run))
    with open(f_out, "xb") as h:
        np.savez_compressed(h, info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)), **D)
    return Path(f_out)


def lancio_senza_run(f_lancio, tolte, f_test, out):
    """Solo in prova, con run tolte apposta: il file del lancio senza le righe di quelle run E senza le colonne di nodo
    che restano NaN su tutte le altre righe e che il file della corsia non ha (un nodo che compare solo in una run
    tolta; prova J1b_FD del 25/11). comune_esteso.confronta_col_lancio con run_tolte toglie le righe ma non i nodi, e
    vuole ogni nodo del lancio nel file del test. Un nodo assente dal file della corsia che non e' tutto NaN ferma."""
    import numpy as np  # noqa: PLC0415
    L = C._senza_run(C.carica_npz(f_lancio), set(tolte))
    info = dict(L.pop("info"))
    tolti = []
    if "nodi" in L and "punteggio_nodi" in L:
        with np.load(f_test, allow_pickle=False) as z:
            nT = set(str(x) for x in z["nodi"]) if "nodi" in z.files else set()
        nL = [str(x) for x in L["nodi"]]
        tieni = np.ones(len(nL), bool)
        for j, n in enumerate(nL):
            if n not in nT:
                if np.isfinite(L["punteggio_nodi"][:, j]).any():
                    raise SystemExit(f"confronto in prova: il nodo {n} manca dal file della corsia e non e' NaN sulle "
                                     "righe di sviluppo rimaste")
                tieni[j] = False
                tolti.append(n)
        L["nodi"] = np.asarray(L["nodi"])[tieni]
        L["punteggio_nodi"] = np.asarray(L["punteggio_nodi"])[:, tieni]
    (Path(out) / "confronto").mkdir()
    f_out = Path(out) / "confronto" / Path(f_lancio).name
    with open(f_out, "xb") as h:
        np.savez_compressed(h, info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)), **L)
    return f_out, dict(file=str(f_out), run_tolte=sorted(tolte), nodi_tolti_tutti_nan=len(tolti))


def configurazione_attesa(chiave, ds):
    """Il nome della configurazione nell'elenco della valle del dataset (sui dataset per macchina senza «@»)."""
    return chiave if ds in ("L_238", "L_pro", "L_sim") else f"{chiave}@{ds}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--configurazione", required=True,
                    help="come nell'elenco della valle del dataset: <voce>@L_tre, o <voce> per un dataset per macchina")
    ap.add_argument("--dataset", default=C.DS, choices=DATASET_CORSIE)
    ap.add_argument("--protocollo", required=True, choices=("P0",))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gruppo-prova", default="S", choices=("S", "D"))
    ap.add_argument("--fingi-sigillate", choices=("senza_sblocco", "con_sblocco"), default=None,
                    help="solo con --prova-estensione e la corsia mec: le run del fold di prova fatte sigillate")
    ap.add_argument("--fingi-nel-pozzo", action="store_true",
                    help="R4, solo con --fingi-sigillate con_sblocco: un'accensione del fold di prova nel pozzo")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prova", action="store_true")
    g.add_argument("--prova-estensione", type=int, metavar="K")
    g.add_argument("--sigillo")
    a = ap.parse_args(argv)
    chiave = a.configurazione.split("@", 1)[0]
    if chiave not in VOCI:
        raise SystemExit(f"{a.configurazione}: voce non fra le corsie adattate ({sorted(VOCI)})")
    if a.configurazione != configurazione_attesa(chiave, a.dataset):
        raise SystemExit(f"{a.configurazione} con --dataset {a.dataset}: nell'elenco della valle la configurazione e' "
                         f"{configurazione_attesa(chiave, a.dataset)}")
    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"{out} esiste gia': non si riscrive")
    t0 = time.time()
    voce = VOCI[chiave]
    if a.fingi_sigillate and (a.prova_estensione is None or voce["corsia"] != "mec"):
        raise SystemExit("--fingi-sigillate vale solo con --prova-estensione e la corsia mec")
    if a.fingi_nel_pozzo and a.fingi_sigillate != "con_sblocco":
        raise SystemExit("--fingi-nel-pozzo vale solo con --fingi-sigillate con_sblocco")
    CORRENTE.update(conf=a.configurazione, prot=a.protocollo, ds=a.dataset)
    modo = "sigillo" if a.sigillo else ("prova_estensione" if a.prova_estensione is not None else "prova")
    info_sig = None
    if modo == "sigillo":                 # prima di creare qualunque cosa
        for v in ("PERIMETRO_PROVA", "APERTURE_TEST_FINALE", "REGISTRO_LANCIO", "PERIMETRO_ACCENSIONI"):   # R3
            if os.environ.get(v):
                raise SystemExit(f"{v} impostata: col sigillo si lavora nell'ambiente dell'apertura")
        for v in (ENV_FORZA, "TEST_FINALE_FORZA_FALLIMENTO"):
            if os.environ.get(v):
                raise SystemExit(f"{v} vale solo in prova")
        info_sig = C.verifica_sigillo_esteso(a.sigillo)
        C.richiedi_estesa_in_corso(info_sig)
        os.environ["SIGILLO_LANCIO"] = str(Path(a.sigillo).resolve())
    elif os.environ.get("SIGILLO_LANCIO"):
        raise SystemExit("in prova SIGILLO_LANCIO non deve essere impostata: nessuna run chiusa si apre in prova")
    out.mkdir(parents=True)
    ambiente_della_cella(voce["corsia"], a.protocollo, out)
    try:
        return _corsia(a, out, voce, modo, info_sig, t0)
    finally:
        shutil.rmtree(os.environ["TMPDIR"], ignore_errors=True)      # niente resta sul disco locale, errore o no


def _corsia(a, out, voce, modo, info_sig, t0):
    voce_valle, sha_valle = C.voce_della_valle(a.configurazione, a.protocollo, ds=a.dataset)
    f_lancio = Path(voce_valle["file"][0])
    if C.sha256(f_lancio) != sha_valle:
        raise SystemExit(f"{f_lancio}: sha256 diverso da quello giudicato dalla valle")
    if not voce_valle.get("adattato_sulla_run"):
        raise SystemExit(f"{a.configurazione}: l'elenco della valle non la dice adattata sulla run")
    extra, fuori_test = estensione(modo, a.prova_estensione, a.protocollo, a.gruppo_prova)
    tutte_extra = dict(extra)                          # prima che le non punteggiate escano
    if voce["corsia"] == "banco":
        f_test, det = corsia_banco(voce, a.protocollo, out, extra)
    elif voce["corsia"] == "bc":
        f_test, det = corsia_bc(voce_valle, out, extra, modo == "sigillo")
    elif voce["corsia"] == "step":
        f_test, det = corsia_step(voce_valle, out, extra, modo == "sigillo")
    else:
        f_test, det = corsia_mec(voce_valle, out, extra, modo == "sigillo", a.fingi_sigillate, a.fingi_nel_pozzo)
    rif = riferimenti_p1(tutte_extra, a.protocollo)
    attese = sorted(extra) if modo == "sigillo" else []
    tolte = sorted(NON_PUNTEGGIATE) if modo != "sigillo" else []   # in prova: run di sviluppo tolte apposta
    ridotto = None
    if tolte:                                          # solo in prova (modifica 9): righe e nodi delle run tolte fuori
        f_conf, ridotto = lancio_senza_run(f_lancio, tolte, f_test, out)
        conf = C.confronta_col_lancio(f_test, f_conf, attese)
        conf["lancio_ridotto_per_le_run_tolte"] = ridotto
    else:
        conf = C.confronta_col_lancio(f_test, f_lancio, attese, run_tolte=tolte)
    f_finale, conf_finale = None, None
    if conf["ok"] and modo in ("sigillo", "prova_estensione"):
        # il file che il test giudica: le righe del lancio al bit, piu' le righe delle run del test dalla corsia
        (out / "finale").mkdir()
        f_finale = out / "finale" / f_test.name
        C.unisci_col_lancio(f_lancio, f_test, sorted(extra), f_finale,
                            extra_info=dict(modo=modo, confronto_sviluppo_uguale_al_bit=conf["uguale_al_bit"],
                                            run_del_test_non_punteggiate=dict(NON_PUNTEGGIATE)),
                            togli_dal_lancio=sorted(tutte_extra) if modo == "prova_estensione" else ())
        conf_finale = C.confronta_col_lancio(f_finale, f_lancio, attese, run_tolte=tolte)
    esito = dict(regola=REGOLA, configurazione=a.configurazione, dataset=a.dataset,
                 voci_della_lista=voci_della_lista(a.configurazione.split("@", 1)[0]),
                 protocollo=a.protocollo, modo=modo,
                 prova_estensione=a.prova_estensione, gruppo_prova=a.gruppo_prova if modo != "sigillo" else None,
                 sigillo=info_sig, corsia=voce["corsia"], dettagli=det,
                 file_test=str(f_test), sha256_file_test=C.sha256(f_test), file_lancio=str(f_lancio),
                 sha256_file_lancio=sha_valle, voce_valle=voce_valle,
                 run_dalla_strada_del_test={r: list(v) for r, v in sorted(tutte_extra.items())},
                 run_del_test_non_punteggiate=dict(sorted(NON_PUNTEGGIATE.items())),
                 fallimenti_forzati_in_prova=forzate() if modo != "sigillo" else {},
                 riferimenti_p1_delle_run_del_test=rif,
                 run_del_test_fuori=dict(sorted(fuori_test.items())), confronto=conf,
                 file_finale=str(f_finale) if f_finale else None,
                 sha256_file_finale=C.sha256(f_finale) if f_finale else None, confronto_finale=conf_finale,
                 codice={"corsie_estese.py": C.sha256(__file__), "comune_esteso.py": C.sha256(C.__file__)},
                 durata_s=round(time.time() - t0, 1), scritto=C.ora())
    with open(out / "esito_corsia.json", "x") as h:
        json.dump(esito, h, indent=1, default=str)
    ok = conf["ok"] and (conf_finale is None or conf_finale["ok"])
    stato = ("OK al bit" if conf["uguale_al_bit"] else "OK nella tolleranza") if ok else "DIVERSO"
    print(f"{a.configurazione} {a.dataset} {a.protocollo} {modo}: {stato}; righe lancio {conf['righe_lancio']}, test "
          f"{conf['righe_test']}, punteggi diversi {conf.get('punteggi_diversi')} (oltre la tolleranza "
          f"{conf.get('punteggi_oltre_la_tolleranza')}, scarto relativo massimo {conf.get('scarto_relativo_massimo')}), "
          f"celle di nodo diverse {conf.get('celle_di_nodo_diverse')}, run in piu' {conf['run_in_piu']} "
          f"(attese {len(attese)}), non punteggiate {len(NON_PUNTEGGIATE)}"
          + (f"; file finale: {'uguale al bit' if conf_finale['uguale_al_bit'] else 'DIVERSO' if not conf_finale['ok'] else 'nella tolleranza'}"
             if conf_finale else "") + f", {esito['durata_s']} s", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
