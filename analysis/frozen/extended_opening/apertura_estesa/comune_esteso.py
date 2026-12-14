#!/usr/bin/env python3
"""Pezzi comuni dell'apertura estesa (test esteso sulle accensioni chiuse, 25/11/2026): registro delle aperture coi
tipi di riga nuovi, guardia «in corso» dell'apertura estesa, sigillo esteso, run S e D, confronto col lancio.

COPIA di DOPO_LANCIO_20261117/test_finale/comune_test.py
  sha256 dell'originale: 43ffa29489746e71668dd41641e276d3be08d9ad01b2457522d0bdd818e24096
  diff: apertura_estesa/diff/comune_esteso.py.diff
Specifica: test_esteso/PIANO_TEST_ESTESO_20261124.md (sezioni 2.2, 2.3, 2.4 e 8, pacchetto 1) e l'emendamento del
25/11. Interfaccia pubblicata: apertura_estesa/INTERFACCIA_COMUNE.md.

Modifiche rispetto all'originale (tutto il resto e' uguale al byte):
 1. testata (questa) e QUI = apertura_estesa; costanti nuove TF, LISTA, SHA_LISTA, FILE_APERTURE, ENV_APERTURE,
    ENV_FORZA, TIPI_ESTESI, TIPI_TF, PAROLE_RISERVATE, DATASET;
 2. file_aperture non importa metro_test_finale: stessa regola (APERTURE_TEST_FINALE solo con PERIMETRO_PROVA=1),
    confronto fra stringhe (niente resolve() sul registro vero), e in prova APERTURE_TEST_FINALE e' obbligatoria e non
    puo' puntare al registro vero;
 3. motivo_pulito sostituisce le parole riservate (apertura, chiusura, ripresa, interruzione, giudizio) con la parola
    seguita da «_» (piano 2.2), prima del taglio;
 4. scrivi_riga scrive solo righe dei tipi nuovi, controllate da problemi_riga_estesa (tipo nuovo, nessuna parola
    riservata a se', campo lista= prima di motivo=);
 5. nuove: problemi_riga_estesa, righe_estese, chiusure_ufficiali, stato_estesa, richiedi_estesa_in_corso,
    richiedi_passata_nuova, verifica_sigillo_esteso, cartella_dataset, _modulo_tf;
 6. fallimenti_forzati legge TEST_ESTESO_FORZA_FALLIMENTO (quinto campo facoltativo: dataset) e si ferma se e'
    impostata anche TEST_FINALE_FORZA_FALLIMENTO; solleva_forzato nomina la variabile nuova;
 7. gruppi_del_test importa metro_test_finale dal codice congelato di TF per percorso esplicito (_modulo_tf);
 8. voce_della_valle ha il dataset come parametro (ds, predefinito DS = "L_tre").

Riallineamento alla lista v3 (25/11/2026, 13:10; terzo emendamento del piano, E12; copia di prima in
apertura_estesa/prima_del_riallineamento_v3/comune_esteso.py, sha256 ba1964ee..., diff in
apertura_estesa/diff/riallineamento_v3__comune_esteso.py.diff):
 9. LISTA e SHA_LISTA sono la v3 (LISTA_MIGLIORI_PER_AREA_20261125_v3.json, sha256 42a2bd5b..., secondo emendamento);
10. costanti nuove PIANO, SHA_PIANO, EMENDAMENTO, SHA_EMENDAMENTO, EMENDAMENTO_2, SHA_EMENDAMENTO_2, EMENDAMENTO_3,
    SHA_EMENDAMENTO_3 (un solo posto per gli sha256 attesi: prepara_sigillo_esteso li prende da qui); CHIAVI_TEST_ESTESO
    ha in piu' «emendamento_2» ed «emendamento_3»; verifica_sigillo_esteso rifiuta un sigillo senza una di quelle chiavi
    o con uno sha256 del piano o di un emendamento diverso da quello atteso, e con controlla_file ricalcola anche i due
    file nuovi;
11. costanti nuove VOCI_ESTESE e SHA_VOCI_ESTESE (la tabella delle voci del pacchetto 2) e funzioni nuove
    leggi_voci_estese e voce_estesa: la tabella si legge solo con lo sha256 fissato e con la LISTA di questo file;
    nessun numero di voce e' scritto qui.

Seguito del riallineamento (25/11/2026, 13:40; terzo emendamento completato col punto E13; copia di prima in
apertura_estesa/prima_del_riallineamento_v3/comune_esteso.py.prima_E13, sha256 c89c5c6c..., diff in
apertura_estesa/diff/riallineamento_v3__comune_esteso.py.E13.diff):
12. SHA_EMENDAMENTO_3 e' lo sha256 del terzo emendamento completato (ed1c87fb...; 6fc91d00... non vale piu');
13. E13: la voce «modelli» del sigillo esteso porta esattamente i quattro file di MODELLI_DEL_SIGILLO (l'indice
    MODELLI_ADDESTRATI.json e i tre elenchi modelli_bt.json, modelli_sn.json, modelli_rb.json), {nome: sha256}, e la
    voce nuova «modelli_percorsi» {nome: percorso} dice dove stanno; verifica_sigillo_esteso rifiuta un sigillo a cui
    ne manca uno, che ne porta un quinto, con un percorso che non finisce col nome, o (con controlla_file) in cui lo
    sha256 del file al percorso dichiarato non e' quello scritto. I valori di «modelli» restano sha256, come li
    cercano punteggia_bt e punteggia_sn.

Niente qui legge un file sigillato. Le funzioni che toccano le run S e D (run_del_test) leggono solo i NOMI da
folds.json e dal perimetro, e il campo «finta» del manifest; chi le chiama col sigillo esteso lo fa dopo la riga
«apertura_estesa» (richiedi_estesa_in_corso).

Registro delle aperture: lo stesso file dell'apertura ufficiale (TF/metro_test_finale.py:79), che si sposta solo con
PERIMETRO_PROVA=1 e APERTURE_TEST_FINALE (le prove). Le righe nuove hanno tipi che il codice di TF non conosce e
nessuna parola riservata a se', cosi' le guardie di TF non le vedono (prove di non interferenza, piano 5.1).
"""
import sys

sys.dont_write_bytecode = True

import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

QUI = Path(__file__).resolve().parent
ORC = Path("<CAMPAIGN_STORAGE>/campagna_20261017/orchestratore")
RADICE = Path("<CAMPAIGN_STORAGE>/campagna_20261017/datasets_lancio_20261104")
ASS = ORC / "registro_fold_lancio.json"
VALLE = Path("<CAMPAIGN_STORAGE>/campagna_20261017/lancio_unico/valle/2490851e5e9e")
REPO = Path("<AUTHOR_WORKDIR>/ros2_anomaly_detection")
PY = REPO / ".venv" / "bin" / "python3"
DS = "L_tre"                       # solo il valore predefinito del parametro ds (modifica 8)
DATASET = ("L_tre", "L_238", "L_pro", "L_sim", "L_238_pro")
TF = Path("<AUTHOR_WORKDIR>/DOPO_LANCIO_20261117/test_finale")
TE = Path("<AUTHOR_WORKDIR>/DOPO_LANCIO_20261117/test_esteso")   # percorso esplicito, come era LISTA
# la LISTA fissata: la v3 (secondo emendamento, E6); la v2 (9cbcafee...) e' superata (modifica 9)
LISTA = TE / "LISTA_MIGLIORI_PER_AREA_20261125_v3.json"
SHA_LISTA = "42a2bd5b14a97c4dcc6044b4612a63a49c7b31ef77df898863946515431fbb1a"
# il piano e i tre emendamenti che il sigillo esteso lega (terzo emendamento, E12): UN solo posto per gli sha256 attesi.
# Se il coordinatore cambia un emendamento, cambia qui il suo sha256 (modifica 10).
PIANO = TE / "PIANO_TEST_ESTESO_20261124.md"
SHA_PIANO = "7e6a6d3aba1d052608f851b31ee5dc0835e1b53c57430bd0159e7950190e5db1"
EMENDAMENTO = TE / "PIANO_TEST_ESTESO_EMENDAMENTO_20261125.md"
SHA_EMENDAMENTO = "22f8a63b3382ca4039dc122af0d2d8f803db2064dbe1273ff57e9087d432c6b4"
EMENDAMENTO_2 = TE / "PIANO_TEST_ESTESO_EMENDAMENTO_2_20261125.md"
SHA_EMENDAMENTO_2 = "d2d2ed0c613dcca8bda42893ce4b88f543d2c50053322944b320dcfaa6b9687a"
EMENDAMENTO_3 = TE / "PIANO_TEST_ESTESO_EMENDAMENTO_3_20261125.md"
SHA_EMENDAMENTO_3 = "ed1c87fb2a371ee4e48e9b5c14c08359f90953100e5a6957763413afaa2b7637"   # completato con E13 (12)
# la tabella delle voci della lista v3 (pacchetto 2): le voci si leggono solo da qui (modifica 11)
VOCI_ESTESE = QUI / "voci_estese.json"
SHA_VOCI_ESTESE = "7cc1a52a8002a881070f1a9b88065ac59699f609aad08d24c4faa6212f1f29ad"
# il registro delle aperture: gli stessi valori di TF/metro_test_finale.py:79-80 (la prova lo controlla)
FILE_APERTURE = Path("<CAMPAIGN_STORAGE>/campagna_20261017/test_finale/APERTURE_DEL_TEST.txt")
ENV_APERTURE = "APERTURE_TEST_FINALE"
ENV_FORZA = "TEST_ESTESO_FORZA_FALLIMENTO"
ENV_FORZA_TF = "TEST_FINALE_FORZA_FALLIMENTO"
TIPI_ESTESI = ("apertura_estesa", "nota_estesa", "corsie_estese", "cambi_estesi", "coerenza_estesa", "giudizio_esteso",
               "interruzione_estesa", "ripresa_estesa", "chiusura_estesa")
TIPI_TF = ("apertura", "chiusura", "interruzione", "ripresa", "giudizio", "corsie", "cambi", "nota", "passi_principali")
PAROLE_RISERVATE = ("apertura", "chiusura", "ripresa", "interruzione", "giudizio")
if str(ORC) not in sys.path:
    sys.path.insert(0, str(ORC))
if str(QUI) not in sys.path:
    sys.path.insert(0, str(QUI))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ora():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- registro delle aperture
def _modulo_tf(nome):
    """Un modulo del codice congelato di TF, importato per percorso esplicito (modifica 7): mai una copia di AE con lo
    stesso nome. Se e' gia' importato si riusa, ma deve venire da TF."""
    import importlib.util  # noqa: PLC0415
    f = TF / f"{nome}.py"
    m = sys.modules.get(nome)
    if m is not None:
        if Path(getattr(m, "__file__", "") or "").resolve() != f.resolve():
            raise SystemExit(f"{nome} gia' importato da {getattr(m, '__file__', None)}, non da {f}")
        return m
    spec = importlib.util.spec_from_file_location(nome, f)
    m = importlib.util.module_from_spec(spec)
    sys.modules[nome] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        sys.modules.pop(nome, None)
        raise
    return m


def file_aperture():
    """Modifica 2: la regola di TF/metro_test_finale.file_aperture (APERTURE_TEST_FINALE solo con PERIMETRO_PROVA=1),
    senza resolve() sul registro vero; in prova la variabile e' obbligatoria e non puo' nominare il registro vero."""
    import perimetro as PER  # noqa: PLC0415
    v = os.environ.get(ENV_APERTURE, "")
    if PER.in_prova():
        if not v:
            raise SystemExit(f"{PER.ENV_PROVA}=1 senza {ENV_APERTURE}: in prova il registro vero non si usa")
        # prima il confronto senza toccare il disco (un percorso scritto uguale al registro vero non si risolve)
        if os.path.abspath(v) == str(FILE_APERTURE) or str(Path(v).resolve()) == str(FILE_APERTURE):
            raise SystemExit(f"{ENV_APERTURE}={v}: in prova non puo' essere il registro vero")
        return Path(v)
    if v and v != str(FILE_APERTURE):
        raise SystemExit(f"{ENV_APERTURE}={v}: spostare il registro delle aperture e' ammesso solo con "
                         f"{PER.ENV_PROVA}=1 (prove)")
    return FILE_APERTURE


def _campi(riga):
    """I campi chiave=valore di una riga, letti SOLO prima di «motivo=» (seconda revisione, punto 5: un «selezione=»
    dentro un motivo non e' un campo)."""
    out = {}
    for x in riga.split()[2:]:
        if x.startswith("motivo="):
            break
        if "=" in x:
            k, v = x.split("=", 1)
            out.setdefault(k, v)
    return out


def tipo_riga(riga):
    """La prima parola dopo l'ora: apertura, chiusura, interruzione, ripresa, giudizio, corsie, cambi, nota, ..."""
    parole = riga.split()
    return parole[1] if len(parole) > 1 else ""


def motivo_pulito(testo, n=200):
    """Il testo di un motivo: una riga, senza «=» (diventano «:»), corto. Modifica 3: ogni parola che in minuscolo e'
    una delle PAROLE_RISERVATE diventa la parola seguita da «_» (piano 2.2: TF/metro_test_finale.apri cerca la parola
    «apertura» in tutta la riga). La sostituzione si fa prima e dopo il taglio a n caratteri (un «apertura_» tagliato
    in fondo tornerebbe «apertura»): il testo puo' quindi avere n + 1 caratteri."""
    def sostituisci(s):
        return " ".join(p + "_" if p.lower() in PAROLE_RISERVATE else p for p in s.split(" "))
    return sostituisci(sostituisci(riga_pulita(str(testo)).replace("=", ":"))[:n])


def righe_aperture():
    fa = file_aperture()
    return fa.read_text().splitlines() if fa.is_file() else []


def stato_apertura(sha_sigillo, sha_selezione):
    """(aperta, chiusa, giudizi): aperta se c'e' la riga «apertura» di questo sigillo e di questa selezione, o la
    riga «ripresa» col sigillo nuovo (ripresa del 24/11 col codice corretto, ammessa da apri_test_finale.guardia_aperture
    solo se il sigillo nuovo cambia soltanto l'impronta del codice)."""
    aperta = chiusa = False
    giudizi = []
    for r in righe_aperture():
        c, t = _campi(r), tipo_riga(r)
        if t in ("apertura", "ripresa") and c.get("selezione") == sha_selezione and c.get("sigillo") == sha_sigillo:
            aperta = True
        if t == "chiusura" and c.get("selezione") == sha_selezione:
            chiusa = True
        if t == "giudizio" and c.get("selezione") == sha_selezione:
            giudizi.append(r)
    return aperta, chiusa, giudizi


def riga_pulita(testo):
    """Una riga sola: a capo, ritorni e tabulazioni diventano spazi (correzione 6 della revisione del 24/11)."""
    return " ".join(str(testo).replace("\r", " ").replace("\n", " ").replace("\t", " ").split())


def problemi_riga_estesa(testo):
    """Modifica 4: [] se la riga (senza l'ora) e' una riga dell'apertura estesa scrivibile: tipo (prima parola) fra i
    TIPI_ESTESI; nessuna parola a se', in tutta la riga e in minuscolo, fra le PAROLE_RISERVATE; un campo «lista=»
    prima di «motivo=» (piano 2.2: ogni riga porta lista=)."""
    r = riga_pulita(testo)
    parole = r.split()
    out = []
    if not parole or parole[0] not in TIPI_ESTESI:
        out.append(f"tipo {parole[0] if parole else ''!r} non fra i tipi dell'apertura estesa")
    riservate = sorted({p for p in parole if p.lower() in PAROLE_RISERVATE})
    if riservate:
        out.append(f"parole riservate a se' nella riga: {riservate}")
    campi = _campi(f"ORA {r}")
    if not campi.get("lista"):
        out.append("manca il campo lista= prima di motivo=")
    return out


def scrivi_riga(testo):
    """Come TF (ora, una riga sola, fsync), ma solo righe dei tipi nuovi controllate da problemi_riga_estesa: una riga
    sbagliata non si scrive (SystemExit)."""
    problemi = problemi_riga_estesa(testo)
    if problemi:
        raise SystemExit(f"riga non scritta nel registro delle aperture: {problemi}: {riga_pulita(testo)[:200]}")
    fa = file_aperture()
    if not fa.parent.is_dir():
        raise SystemExit(f"la cartella di {fa} non esiste: si crea a mano (decisione del posto, LEGGIMI punto 1)")
    with open(fa, "a") as h:
        h.write(f"{ora()} {riga_pulita(testo)}\n")
        h.flush()
        os.fsync(h.fileno())


def righe_della_selezione(sha_selezione):
    """Tutte le righe «apertura», «chiusura», «interruzione» e «giudizio» di questa selezione, con QUALUNQUE sigillo
    (correzione 3 della revisione del 24/11)."""
    out = dict(aperture=[], chiusure=[], interruzioni=[], giudizi=[], riprese=[])
    tipi = {"apertura": "aperture", "chiusura": "chiusure", "interruzione": "interruzioni", "giudizio": "giudizi",
            "ripresa": "riprese"}
    for r in righe_aperture():
        if _campi(r).get("selezione") != sha_selezione:
            continue
        t = tipo_riga(r)                    # seconda revisione, punto 5: dalla prima parola dopo l'ora
        if t in tipi:
            out[tipi[t]].append(r)
    return out


def richiedi_apertura_in_corso(info_sigillo):
    """Col sigillo: le corsie e i giudizi partono solo dentro un'apertura gia' registrata e non chiusa."""
    aperta, chiusa, _ = stato_apertura(info_sigillo["sha256_sigillo"], info_sigillo["sha256_selezione_fissata"])
    if not aperta:
        raise SystemExit(f"nessuna riga d'apertura per il sigillo {info_sigillo['sha256_sigillo'][:16]} in "
                         f"{file_aperture()}: le sigillate si leggono solo dentro l'apertura (apri_test_finale.py)")
    if chiusa:
        raise SystemExit("l'apertura di questa selezione e' gia' chiusa: non si rilegge niente")


def verifica_sigillo(f_sigillo):
    """perimetro.verifica_sigillo piu' la voce «accanto» di G2 (se c'e'), con il suo sha256 controllato."""
    import perimetro as PER  # noqa: PLC0415
    info = PER.verifica_sigillo(f_sigillo)
    s = json.loads(Path(f_sigillo).read_text())
    accanto = {}
    for v in s.get("accanto") or []:
        f = v.get("selezione")
        if not f or not Path(f).is_file() or sha256(f) != v.get("sha256"):
            raise SystemExit(f"sigillo: la selezione accanto {v.get('giro')} non ha lo sha256 dichiarato ({f})")
        accanto[str(v["giro"])] = dict(v)
    info["accanto"] = accanto
    return info


# ---------------------------------------------------------------- apertura estesa: righe, stato, sigillo (modifica 5)
def righe_estese():
    """Le righe dei tipi nuovi, con QUALUNQUE lista e QUALUNQUE sigillo, nell'ordine del file. {tipo: [righe]} per
    ogni tipo di TIPI_ESTESI, piu' «tutte»: [(indice della riga nel file, tipo, riga)]. Il tipo e' la prima parola
    dopo l'ora (tipo_riga): una parola dentro un motivo non conta."""
    out = {t: [] for t in TIPI_ESTESI}
    out["tutte"] = []
    for i, r in enumerate(righe_aperture()):
        t = tipo_riga(r)
        if t in TIPI_ESTESI:
            out[t].append(r)
            out["tutte"].append((i, t, r))
    return out


def chiusure_ufficiali(sha_selezione):
    """Le righe «chiusura» dell'apertura ufficiale (tipo di TF) di questa selezione."""
    return righe_della_selezione(sha_selezione)["chiusure"]


def stato_estesa(info_esteso):
    """(aperta, chiusa, giudizi). Aperta: c'e' una «apertura_estesa» o «ripresa_estesa» con sigillo_esteso= e lista=
    di questo sigillo esteso; chiusa: c'e' una «chiusura_estesa» qualunque; giudizi: le «giudizio_esteso» con la
    stessa lista."""
    sig, lista = info_esteso["sha256_sigillo"], info_esteso["sha256_lista"]
    rr = righe_estese()
    aperta = any(_campi(r).get("sigillo_esteso") == sig and _campi(r).get("lista") == lista
                 for r in rr["apertura_estesa"] + rr["ripresa_estesa"])
    chiusa = bool(rr["chiusura_estesa"])
    giudizi = [r for r in rr["giudizio_esteso"] if _campi(r).get("lista") == lista]
    return aperta, chiusa, giudizi


def richiedi_estesa_in_corso(info_esteso):
    """Piano 2.3: corsie, cambi, punteggio degli addestrati e giudizi partono col sigillo esteso solo dentro
    un'apertura estesa registrata (con questo sigillo esteso e questa lista) e non chiusa."""
    aperta, chiusa, _ = stato_estesa(info_esteso)
    if not aperta:
        raise SystemExit(f"nessuna riga «apertura_estesa» o «ripresa_estesa» col sigillo esteso "
                         f"{info_esteso['sha256_sigillo'][:16]} e la lista {info_esteso['sha256_lista'][:16]} in "
                         f"{file_aperture()}: le run chiuse si leggono solo dentro l'apertura estesa")
    if chiusa:
        raise SystemExit("c'e' gia' una riga «chiusura_estesa»: l'apertura estesa e' chiusa, non si rilegge niente")


def richiedi_passata_nuova(info_esteso, passata):
    """Piano 2.3: un giudizio che trova la sua passata gia' cominciata (giudizio_esteso passata=<nome> fase=inizio con
    la stessa lista) si rifiuta."""
    _a, _c, giudizi = stato_estesa(info_esteso)
    gia = [r for r in giudizi if _campi(r).get("passata") == passata and _campi(r).get("fase") == "inizio"]
    if gia:
        raise SystemExit(f"la passata {passata} e' gia' cominciata: {gia[0]}")


CHIAVI_TEST_ESTESO = ("lista", "piano", "emendamento", "emendamento_2", "emendamento_3", "codice_esteso", "modelli",
                      "modelli_percorsi", "cambi_sviluppo", "codice_G2", "apertura_ufficiale", "regola")
# E13 (modifica 13): i quattro file della voce «modelli» del sigillo esteso, e solo quelli: una costante sola
MODELLI_DEL_SIGILLO = ("MODELLI_ADDESTRATI.json", "modelli_bt.json", "modelli_sn.json", "modelli_rb.json")
# chiave della sezione test_esteso -> sha256 atteso del file (modifica 10)
ATTESI_TEST_ESTESO = {"lista": SHA_LISTA, "piano": SHA_PIANO, "emendamento": SHA_EMENDAMENTO,
                      "emendamento_2": SHA_EMENDAMENTO_2, "emendamento_3": SHA_EMENDAMENTO_3}
SHA_G2 = "f16698af83233e662eb0b2a563e30121caf7a7c5822c6869ad24c4710593d72d"     # TF/apri_test_finale.py:63


def _sha64(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def verifica_sigillo_esteso(f_sigillo, controlla_file=True):
    """Piano 2.4: perimetro.verifica_sigillo (le due chiavi, il file della selezione), nessuna voce «accanto», e la
    sezione test_esteso completa; la LISTA, il piano e i tre emendamenti con lo sha256 atteso (ATTESI_TEST_ESTESO,
    modifica 10); con controlla_file ricalcola lo sha256 dei file nominati per percorso (LISTA, piano, tre emendamenti,
    cambi di sviluppo, codice di G2). Le impronte del codice e dei modelli le ricontrolla il driver.
    Torna il dict di perimetro.verifica_sigillo piu' sha256_lista, lista, uscite_ufficiali, test_esteso e doc."""
    import perimetro as PER  # noqa: PLC0415
    info = PER.verifica_sigillo(f_sigillo)
    s = json.loads(Path(f_sigillo).read_text())
    if "accanto" in s:
        raise SystemExit("sigillo esteso: la chiave «accanto» non ci va (piano 2.4)")
    if s.get("prova") and not PER.in_prova():
        raise SystemExit("sigillo esteso di prova fuori dalla prova")
    te = s.get("test_esteso")
    if not isinstance(te, dict):
        raise SystemExit("sigillo esteso: manca la sezione test_esteso")
    manca = [k for k in CHIAVI_TEST_ESTESO if not te.get(k)]
    if manca:
        raise SystemExit(f"sigillo esteso: test_esteso senza {manca}")
    lista = te["lista"]
    if lista.get("sha256") != SHA_LISTA:
        raise SystemExit(f"sigillo esteso: lista con sha256 {lista.get('sha256')}, la lista fissata e' {SHA_LISTA}")
    for k, atteso in ATTESI_TEST_ESTESO.items():
        if not isinstance(te[k], dict) or te[k].get("sha256") != atteso:
            avuto = te[k].get("sha256") if isinstance(te[k], dict) else te[k]
            raise SystemExit(f"sigillo esteso: {k} con sha256 {str(avuto)[:16]}, atteso {atteso[:16]} (terzo "
                             "emendamento, E12)")
    if te["codice_G2"].get("sha256") != SHA_G2:
        raise SystemExit(f"sigillo esteso: codice di G2 {te['codice_G2'].get('sha256')}, atteso {SHA_G2}")
    ce = te["codice_esteso"]
    if not isinstance(ce, dict) or len(ce) != 1 or not all(_sha64(v) for v in ce.values()):
        raise SystemExit("sigillo esteso: codice_esteso deve essere {nome del file: sha256} con un solo file")
    _verifica_modelli(te, controlla_file)
    au = te["apertura_ufficiale"]
    if not _sha64(au.get("sha256")) or not au.get("riga_chiusura") or not _sha64(au.get("sha256_riga_chiusura")):
        raise SystemExit("sigillo esteso: apertura_ufficiale senza sha256 di APERTURA.json o senza la riga di chiusura")
    if _campi(au["riga_chiusura"]).get("uscite") != au["sha256"] or tipo_riga(au["riga_chiusura"]) != "chiusura":
        raise SystemExit("sigillo esteso: la riga di chiusura ufficiale non porta uscite= uguale ad APERTURA.json")
    if hashlib.sha256(au["riga_chiusura"].encode()).hexdigest() != au["sha256_riga_chiusura"]:
        raise SystemExit("sigillo esteso: sha256 della riga di chiusura ufficiale diverso")
    if controlla_file:
        for k in ("lista", "piano", "emendamento", "emendamento_2", "emendamento_3", "cambi_sviluppo", "codice_G2"):
            f, atteso = te[k].get("file"), te[k].get("sha256")
            if not f or not Path(f).is_file() or sha256(f) != atteso:
                raise SystemExit(f"sigillo esteso: {k} ({f}) non ha lo sha256 scritto nel sigillo ({str(atteso)[:16]})")
    info.update(sha256_lista=lista["sha256"], lista=lista.get("file"), uscite_ufficiali=au["sha256"], test_esteso=te,
                doc=s)
    return info


def _verifica_modelli(te, controlla_file):
    """E13 (modifica 13): «modelli» = {nome: sha256} coi quattro nomi di MODELLI_DEL_SIGILLO e nessun altro;
    «modelli_percorsi» = {nome: percorso} con gli stessi nomi, ogni percorso che finisce col suo nome; con
    controlla_file lo sha256 del file al percorso dichiarato uguale a quello scritto."""
    mo, pe = te["modelli"], te["modelli_percorsi"]
    if not isinstance(mo, dict) or not isinstance(pe, dict):
        raise SystemExit("sigillo esteso: modelli e modelli_percorsi devono essere {nome del file: ...}")
    attesi = set(MODELLI_DEL_SIGILLO)
    if set(mo) != attesi:
        raise SystemExit(f"sigillo esteso: modelli con {sorted(mo)}, attesi esattamente {sorted(attesi)} (E13): mancano "
                         f"{sorted(attesi - set(mo))}, in piu' {sorted(set(mo) - attesi)}")
    if set(pe) != attesi:
        raise SystemExit(f"sigillo esteso: modelli_percorsi con {sorted(pe)}, attesi esattamente {sorted(attesi)} (E13)")
    for nome in MODELLI_DEL_SIGILLO:
        if not _sha64(mo[nome]):
            raise SystemExit(f"sigillo esteso: modelli, {nome}: sha256 non valido")
        if not isinstance(pe[nome], str) or Path(pe[nome]).name != nome:
            raise SystemExit(f"sigillo esteso: modelli_percorsi, {nome}: il percorso {pe[nome]} non e' di quel file")
        if controlla_file and (not Path(pe[nome]).is_file() or sha256(pe[nome]) != mo[nome]):
            raise SystemExit(f"sigillo esteso: modelli, {nome} ({pe[nome]}) non ha lo sha256 scritto nel sigillo "
                             f"({mo[nome][:16]})")


# ---------------------------------------------------------------- la tabella delle voci (modifica 11)
def leggi_voci_estese(f_voci=None):
    """(tabella, sha256) di AE/voci_estese.json o di f_voci: lo sha256 del file deve essere SHA_VOCI_ESTESE e la tabella
    deve essere scritta dalla LISTA di questo file (SHA_LISTA), con le voci numerate una volta sola. Si ferma
    (SystemExit) se no. Nessun numero di voce e' scritto qui: i numeri sono quelli della tabella."""
    f = Path(f_voci) if f_voci else VOCI_ESTESE
    if not f.is_file():
        raise SystemExit(f"tabella delle voci {f}: assente")
    s = sha256(f)
    if s != SHA_VOCI_ESTESE:
        raise SystemExit(f"tabella delle voci {f}: sha256 {s[:16]}, quella fissata e' {SHA_VOCI_ESTESE[:16]}")
    doc = json.loads(f.read_text())
    if (doc.get("lista") or {}).get("sha256") != SHA_LISTA:
        raise SystemExit(f"tabella delle voci {f}: scritta dalla lista {str((doc.get('lista') or {}).get('sha256'))[:16]}, "
                         f"la lista fissata e' {SHA_LISTA[:16]}")
    numeri = [v.get("voce_n") for v in doc.get("voci") or []]
    if not numeri or len(set(numeri)) != len(numeri):
        raise SystemExit(f"tabella delle voci {f}: voci assenti o numerate due volte")
    return doc, s


def voce_estesa(n, f_voci=None):
    """(voce, sha256 della tabella): la voce numero n della tabella delle voci letta con leggi_voci_estese. I campi
    «dataset», «macchine» e «passate» tornano come liste."""
    import ast  # noqa: PLC0415
    doc, s = leggi_voci_estese(f_voci)
    cand = [v for v in doc["voci"] if str(v.get("voce_n")) == str(n)]
    if len(cand) != 1:
        raise SystemExit(f"tabella delle voci: {len(cand)} voci numero {n}")
    v = dict(cand[0])
    for k in ("dataset", "macchine", "passate"):
        if isinstance(v.get(k), str):
            v[k] = list(ast.literal_eval(v[k]))
    return v, s


# ---------------------------------------------------------------- errori di dato e di I/O (seconda revisione, punto 1)
# Una run S o D esce «non punteggiata» SOLO per un errore di dato o di modello. Un errore di I/O passeggero (errno 24,
# rete su <CAMPAIGN_STORAGE>: OSError che non sia FileNotFoundError), la memoria, o un tipo non riconosciuto fermano la corsia:
# resta la ripresa prima dei giudizi.
ERRORI_DI_DATO = (ValueError, KeyError, IndexError, ArithmeticError, AssertionError, FileNotFoundError)
NOMI_ERRORI_DI_DATO = frozenset({"ValueError", "KeyError", "IndexError", "ArithmeticError", "ZeroDivisionError",
                                 "FloatingPointError", "OverflowError", "LinAlgError", "EmptyDataError", "ParserError",
                                 "AssertionError", "FileNotFoundError", "SessioneNonLeggibile"})


def e_errore_di_dato(e):
    """Vero per un'eccezione di dato o di modello (ValueError e figlie, compresi LinAlgError, EmptyDataError,
    ParserError; KeyError, IndexError, aritmetica, AssertionError, FileNotFoundError); falso per ogni altro OSError,
    MemoryError e il resto."""
    return isinstance(e, ERRORI_DI_DATO)


def e_errore_di_dato_dal_testo(testo):
    """Lo stesso dal testo che il lavoratore registra («Tipo: messaggio», lavoratore.py:910)."""
    return str(testo).split(":", 1)[0].strip() in NOMI_ERRORI_DI_DATO


def fallimenti_forzati(configurazione=None, protocollo=None, dataset=None):
    """In prova: TEST_ESTESO_FORZA_FALLIMENTO = run[:tipo[:configurazione[:protocollo[:dataset]]]], separati da
    virgole; tipo «dato» (ValueError, per difetto), «io» (OSError EIO) o «macchina» (corsie, ripresa del 24/11: una
    finestra di macchina in meno nella chiamata di serie_macchina). {run: tipo} per questa corsia. Modifica 6: la
    variabile e' quella nuova, il quinto campo (dataset) e' facoltativo, e la variabile di TF impostata ferma."""
    if os.environ.get(ENV_FORZA_TF):
        raise SystemExit(f"{ENV_FORZA_TF} impostata: nell'apertura estesa i fallimenti si forzano con {ENV_FORZA}")
    out = {}
    for x in os.environ.get(ENV_FORZA, "").split(","):
        if not x.strip():
            continue
        parti = x.strip().split(":")
        run, tipo = parti[0], (parti[1] if len(parti) > 1 and parti[1] else "dato")
        conf = parti[2] if len(parti) > 2 and parti[2] else None
        prot = parti[3] if len(parti) > 3 and parti[3] else None
        ds = parti[4] if len(parti) > 4 and parti[4] else None
        if (conf is None or configurazione is None or conf == configurazione) and \
                (prot is None or protocollo is None or prot == protocollo) and \
                (ds is None or dataset is None or ds == dataset):
            out[run] = tipo
    return out


def solleva_forzato(tipo):
    import errno  # noqa: PLC0415
    if tipo == "io":
        raise OSError(errno.EIO, f"fallimento di I/O forzato in prova ({ENV_FORZA})")
    raise ValueError(f"fallimento di dato forzato in prova ({ENV_FORZA})")


# ---------------------------------------------------------------- run S e D (solo nomi)
def gruppi_del_test():
    """{accensione: (macchina, gruppo, {blocchi})} dal perimetro (sigillate su S, test della divisione su D)."""
    import perimetro as PER  # noqa: PLC0415
    MTF = _modulo_tf("metro_test_finale")          # modifica 7: il codice congelato di TF, per percorso
    out = {}
    for m, gg in MTF.accensioni_del_test(PER.leggi()).items():
        for G, accs in gg.items():
            for a, blocchi in accs.items():
                if a in out:
                    raise SystemExit(f"accensione {a} in due gruppi del test")
                out[a] = (m, G, set(blocchi))
    return out


def run_del_test_per_nomi(cart, protocollo):
    """Il controllo per soli nomi (correzione 13): run S e D da folds.json e perimetro, e per P1 l'esistenza del file
    P1/<run>/meta.json (nessun contenuto letto, nessun valore del manifest). ({run: (acc, macchina, gruppo)}, {run:
    motivo})."""
    import attribuzione as ATT  # noqa: PLC0415
    cart = Path(cart)
    folds = json.loads((cart / "folds.json").read_text())
    tenute, fuori = {}, {}
    for a, (m, G, blocchi) in sorted(gruppi_del_test().items()):
        for r in sorted(folds.get(a, ())):
            if ATT.blocco(r) not in blocchi:
                fuori[r] = "blocco non del test"
            elif protocollo != "P0" and not (cart / protocollo / r / "meta.json").is_file():
                fuori[r] = f"nessuna gamba {protocollo}"
            else:
                tenute[r] = (a, m, G)
    return tenute, fuori


def run_del_test(cart, protocollo):
    """{run: (accensione, macchina, gruppo)} delle run S e D del dataset: run di folds.json delle accensioni del test,
    coi soli blocchi del perimetro, non finte e non tolte; su P1 solo con la gamba P1. Legge NOMI (folds.json,
    perimetro) e il solo campo «finta» del manifest. Torna anche {run: motivo} delle run lasciate fuori."""
    import attribuzione as ATT  # noqa: PLC0415
    import perimetro as PER  # noqa: PLC0415
    cart = Path(cart)
    gruppi = gruppi_del_test()
    folds = json.loads((cart / "folds.json").read_text())
    man = json.loads((cart / "manifest.json").read_text())["run"]
    tolte = set(PER.run_tolte())
    tenute, fuori = {}, {}
    for a, (m, G, blocchi) in sorted(gruppi.items()):
        for r in sorted(folds.get(a, ())):
            b = ATT.blocco(r)
            if b not in blocchi:
                fuori[r] = f"blocco {b} non fra i blocchi {G} dell'accensione {a}"
                continue
            if r in tolte:
                raise SystemExit(f"{r}: run tolta dal perimetro dentro il dataset registrato")
            mr = man.get(r) or {}
            if mr.get("finta"):
                fuori[r] = "finta"
                continue
            if mr.get("macchina") not in (None, "", m):
                raise SystemExit(f"{r}: macchina {mr.get('macchina')} nel manifest, {m} nel perimetro")
            if protocollo != "P0" and not (cart / protocollo / r / "meta.json").is_file():
                fuori[r] = f"nessuna gamba {protocollo}"
                continue
            tenute[r] = (a, m, G)
    return tenute, fuori


# ---------------------------------------------------------------- il file del lancio di una voce
def cartella_dataset(ds):
    """Modifica 5: RADICE / ds, solo per i cinque dataset del lancio."""
    if ds not in DATASET:
        raise SystemExit(f"dataset {ds!r} non fra {DATASET}")
    return RADICE / ds


def voce_della_valle(configurazione, protocollo, ds=DS):
    """(voce dell'elenco della valle, sha256 del file registrato negli ingressi del metro della valle). Modifica 8: il
    dataset e' un parametro (predefinito L_tre, come la costante DS di TF)."""
    if ds not in DATASET:
        raise SystemExit(f"dataset {ds!r} non fra {DATASET}")
    DS = ds                                                     # noqa: N806 (il corpo resta quello di TF)
    suff = "" if protocollo == "P0" else f"__{protocollo}"
    el = json.loads((VALLE / f"elenco_{DS}{suff}.json").read_text())
    voci = [v for v in el if v["configurazione"] == configurazione and int(v.get("ripetizione", 0)) == 0]
    if len(voci) != 1:
        raise SystemExit(f"{configurazione} {protocollo}: {len(voci)} voci r0 nell'elenco della valle")
    v = voci[0]
    if len(v["file"]) != 1:
        raise SystemExit(f"{configurazione} {protocollo}: {len(v['file'])} file, atteso uno")
    ing = json.loads((VALLE / "metro" / f"{DS}{suff}" / "metro_lancio_ingressi.json").read_text())
    sha = ing["punteggi"].get(v["file"][0])
    if sha is None:
        raise SystemExit(f"{v['file'][0]} non e' fra i punteggi del metro della valle")
    return v, sha


def carica_npz(f):
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["info"] = json.loads(str(d["info"]))
    return d


def _bit(a):
    a = np.asarray(a)
    return a.view(np.int64) if a.dtype == np.float64 else a.view(np.int32)


def _uguali(a, b):
    """Uguaglianza al bit, NaN con NaN."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype:
        return np.zeros(a.shape, bool)
    return (_bit(a) == _bit(b)) | (np.isnan(a) & np.isnan(b))


def _senza_run(D, run):
    """Il contenuto di un npz senza le righe di quelle run (prove della correzione 5)."""
    if not run:
        return D
    tieni = ~np.isin(D["run"].astype(str), sorted(run))
    out = dict(D)
    for k in ("run", "ruolo", "window_id", "punteggio", "punteggio_nodi", "allarmi_griglia"):
        if k in out and k != "soglie_griglia":
            out[k] = out[k][tieni]
    return out


def confronta_col_lancio(f_test, f_lancio, run_attese_extra=(), run_tolte=()):
    """Le righe di sviluppo del file del test contro il file del lancio: chiavi (run, ruolo, window_id), punteggio al
    bit, punteggi di nodo al bit per nome di nodo (i nodi nuovi delle run del test devono essere NaN sulle righe di
    sviluppo), identita' del modello (metro_lancio.identita_modello). Le run in piu' devono essere esattamente
    run_attese_extra."""
    import metro_lancio as ML  # noqa: PLC0415
    L, T = _senza_run(carica_npz(f_lancio), run_tolte), carica_npz(f_test)
    kL = list(zip(L["run"].astype(str), L["ruolo"].astype(str), L["window_id"].astype(int)))
    kT = list(zip(T["run"].astype(str), T["ruolo"].astype(str), T["window_id"].astype(int)))
    out = dict(file_test=str(f_test), file_lancio=str(f_lancio), righe_lancio=len(kL), righe_test=len(kT),
               run_tolte_dal_lancio_nel_confronto=sorted(run_tolte))
    if len(set(kT)) != len(kT) or len(set(kL)) != len(kL):
        out["errore"] = "chiavi (run, ruolo, window_id) doppie"
        out["ok"] = False
        return out
    iT = {k: i for i, k in enumerate(kT)}
    dev = set(L["run"].astype(str))
    mancanti = [k for k in kL if k not in iT]
    sL = set(kL)
    in_piu_dev = [k for k in kT if k[0] in dev and k not in sL]
    extra_run = sorted(set(T["run"].astype(str)) - dev)
    out.update(chiavi_mancanti=len(mancanti), esempio_mancante=(list(mancanti[0]) if mancanti else None),
               chiavi_in_piu_sviluppo=len(in_piu_dev), run_in_piu=len(extra_run),
               run_in_piu_attese=len(run_attese_extra),
               run_in_piu_diverse_dalle_attese=sorted(set(extra_run) ^ set(run_attese_extra))[:6])
    ok = not mancanti and not in_piu_dev and set(extra_run) == set(run_attese_extra)
    if not mancanti:
        idx = np.array([iT[k] for k in kL], dtype=int)
        a, b = L["punteggio"].astype(np.float64), T["punteggio"].astype(np.float64)[idx]
        u = _uguali(a, b)
        out["punteggi_diversi"] = int((~u).sum())
        gruppo = np.char.add(np.char.add(L["run"].astype(str), "|"), L["ruolo"].astype(str))
        oltre = _oltre_tolleranza(a, b, scala=_scala(a, gruppo))
        out["punteggi_oltre_la_tolleranza"] = int(oltre.sum())
        letti = _righe_lette_dal_metro(L)
        out["righe_lette_dal_metro"] = int(letti.sum())
        out["righe_lette_dal_metro_diverse"] = int((~u & letti).sum())
        fl = letti & np.isfinite(a) & np.isfinite(b)
        rl = np.abs(a[fl] - b[fl]) / np.maximum(np.abs(a[fl]), 1e-300) if fl.any() else np.zeros(0)
        out["scarto_relativo_massimo_righe_lette"] = float(rl.max()) if rl.size else 0.0
        fin = np.isfinite(a) & np.isfinite(b)
        rel = np.abs(a[fin] - b[fin]) / np.maximum(np.abs(a[fin]), 1e-300) if fin.any() else np.zeros(0)
        out["scarto_relativo_massimo"] = float(rel.max()) if rel.size else 0.0
        ok_bit = out["punteggi_diversi"] == 0
        ok = ok and out["punteggi_oltre_la_tolleranza"] == 0
        nL = [str(x) for x in L.get("nodi", np.array([]))]
        nT = [str(x) for x in T.get("nodi", np.array([]))]
        colT = {n: j for j, n in enumerate(nT)}
        senza = [n for n in nL if n not in colT]
        out.update(nodi_lancio=len(nL), nodi_test=len(nT), nodi_del_lancio_assenti=len(senza))
        ok = ok and not senza
        if nL and not senza:
            PL = L["punteggio_nodi"]
            PT = T["punteggio_nodi"][idx][:, [colT[n] for n in nL]]
            uu = _uguali(PL, PT)
            out["celle_di_nodo_diverse"] = int((~uu).sum())
            sc = _scala(np.nanmax(np.abs(np.where(np.isfinite(PL), PL, np.nan)), axis=1, initial=0.0), gruppo)
            out["celle_di_nodo_oltre_la_tolleranza"] = int(_oltre_tolleranza(PL.astype(np.float64), PT.astype(np.float64),
                                                                              1e-6, scala=sc[:, None]).sum())
            ok_bit = ok_bit and out["celle_di_nodo_diverse"] == 0
            nuovi = [j for n, j in colT.items() if n not in set(nL)]
            out["nodi_nuovi"] = len(nuovi)
            out["nodi_nuovi_non_nan_sulle_righe_di_sviluppo"] = (int(np.isfinite(T["punteggio_nodi"][idx][:, nuovi]).sum())
                                                                 if nuovi else 0)
            ok = ok and out["celle_di_nodo_oltre_la_tolleranza"] == 0 and \
                out["nodi_nuovi_non_nan_sulle_righe_di_sviluppo"] == 0
        elif nL or nT:
            ok = ok and (nT == nL)
        for g in ("allarmi_griglia",):
            if g in L:
                ok = ok and g in T and bool((L[g] == T[g][idx]).all())
    out["identita_lancio"] = ML.identita_modello(L["info"])
    out["identita_test"] = ML.identita_modello(T["info"])
    out["identita_uguale"] = out["identita_lancio"] == out["identita_test"]
    ok = ok and out["identita_uguale"]
    out["ok"] = bool(ok)
    out["uguale_al_bit"] = bool(ok and not mancanti and ok_bit)
    out["tolleranza"] = TOLLERANZA_COME
    return out


TOLLERANZA_RELATIVA = 1e-12
TOLLERANZA_COME = ("righe di sviluppo rifatte: uguali al bit, oppure |a - b| al piu' 1e-12 volte il piu' grande fra |a| e "
                   "la scala della run (il massimo di |punteggio| della stessa run e dello stesso ruolo nel file del "
                   "lancio); per i punteggi di nodo (float32) 1e-6 con la scala dei nodi della riga; NaN con NaN e "
                   "infiniti uguali; oltre, FERMO. La scala serve alle finestre del riferimento, dove la PCA ricostruisce "
                   "quasi esattamente e il punteggio vale 1e-16-1e-14 (prova del 24/11). Nel file del test le righe di "
                   "sviluppo sono comunque quelle del file del lancio, al bit (unisci_col_lancio)")


def _scala(v, gruppo):
    """Per ogni riga, il massimo di |v| finito sulle righe dello stesso gruppo (run|ruolo)."""
    v = np.abs(np.where(np.isfinite(v), v, np.nan))
    s = pd_series(v).groupby(np.asarray(gruppo)).transform("max").to_numpy()
    return np.nan_to_num(s, nan=0.0)


def pd_series(v):
    import pandas as pd  # noqa: PLC0415
    return pd.Series(v)


def _righe_lette_dal_metro(L):
    """Le righe che metro.segmenti tiene: non _base e, su P0 con la tenuta, dalla finestra ceil(0,6 n_pre) in poi."""
    import metro  # noqa: PLC0415
    info = L["info"]
    man = metro.manifest(info["dataset"])
    ruolo = L["ruolo"].astype(str)
    run = L["run"].astype(str)
    w = L["window_id"].astype(int)
    out = ~np.char.endswith(ruolo, "_base")
    for r in np.unique(run):
        m = (run == r) & out
        mr = man.get(r) or {}
        ruolo_r = ruolo[m][0] if m.any() else ""
        n_pre = int(mr.get("n_pre_windows") or 0)
        out[m] = w[m] >= metro.finestre_in_campione(info, ruolo_r, n_pre)
    return out


def _oltre_tolleranza(a, b, tol=TOLLERANZA_RELATIVA, scala=None):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    fin = np.isfinite(a) & np.isfinite(b)
    rif = np.abs(a) if scala is None else np.maximum(np.abs(a), np.broadcast_to(scala, a.shape))
    diff = np.zeros(a.shape)
    diff[fin] = np.abs(a[fin] - b[fin])
    inf_div = ~na & ~nb & ~fin & (a != b)
    return (na != nb) | inf_div | (fin & (diff > tol * rif))


def unisci_col_lancio(f_lancio, f_corsia, run_test, f_out, extra_info=None, togli_dal_lancio=()):
    """Il file del test: tutte le righe del file del lancio, al bit, piu' le righe delle run del test (S e D) prese dal
    file della corsia; i nodi sono quelli del lancio, nello stesso ordine, piu' i nodi nuovi delle run del test
    (ordinati); celle mancanti NaN. L'info e' quella della corsia (descrive il file intero), con la provenienza."""
    L, T = carica_npz(f_lancio), carica_npz(f_corsia)
    run_test = set(run_test)
    if togli_dal_lancio:                       # solo in prova: le run del fold di prova escono dal lancio e tornano dalla corsia
        L = _senza_run(L, togli_dal_lancio)
    if run_test & set(L["run"].astype(str)):
        raise SystemExit("unisci_col_lancio: run del test gia' nel file del lancio")
    mT = np.isin(T["run"].astype(str), sorted(run_test))
    if set(T["run"].astype(str)[mT]) != run_test:
        raise SystemExit(f"unisci_col_lancio: run del test assenti dal file della corsia "
                         f"{sorted(run_test - set(T['run'].astype(str)[mT]))[:4]}")
    nL = [str(x) for x in L.get("nodi", np.array([]))]
    nT = [str(x) for x in T.get("nodi", np.array([]))]
    nuovi = sorted(set(nT) - set(nL))
    nodi = nL + nuovi
    out = dict(run=np.concatenate([L["run"].astype(str), T["run"].astype(str)[mT]]),
               ruolo=np.concatenate([L["ruolo"].astype(str), T["ruolo"].astype(str)[mT]]),
               window_id=np.concatenate([L["window_id"].astype(np.int64), T["window_id"].astype(np.int64)[mT]]),
               punteggio=np.concatenate([L["punteggio"].astype(np.float64), T["punteggio"].astype(np.float64)[mT]]))
    if "punteggio_nodi" in L or "punteggio_nodi" in T:
        PL = L["punteggio_nodi"].astype(np.float32)
        P = np.full((len(out["run"]), len(nodi)), np.nan, np.float32)
        P[:len(PL), :len(nL)] = PL
        colT = {n: j for j, n in enumerate(nT)}
        if nT:
            P[len(PL):, [nodi.index(n) for n in nT]] = T["punteggio_nodi"][mT].astype(np.float32)
        out["nodi"] = np.array(nodi, dtype=str) if nodi else np.array([], dtype="<U1")
        out["punteggio_nodi"] = P
        del colT
    for g in ("allarmi_griglia", "soglie_griglia"):
        if g in L or g in T:
            raise SystemExit("unisci_col_lancio: file dello Slow Drift a griglia non previsto qui")
    info = dict(T["info"])
    info["unione_col_lancio"] = dict(file_lancio=str(f_lancio), sha256_lancio=sha256(f_lancio),
                                     file_corsia=str(f_corsia), sha256_corsia=sha256(f_corsia),
                                     run_del_test=sorted(run_test), righe_del_test=int(mT.sum()),
                                     righe_del_lancio=int(len(L["run"])), nodi_nuovi=len(nuovi), **(extra_info or {}))
    with open(f_out, "xb") as h:
        np.savez_compressed(h, info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)), **out)
    return Path(f_out)
