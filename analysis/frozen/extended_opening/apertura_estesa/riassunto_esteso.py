#!/usr/bin/env python3
"""Il riassunto del test esteso: conteggi, aree, che cosa non si puo' giudicare e RISULTATI_TEST_ESTESO.md (25/11/2026).

Specifica: PIANO_TEST_ESTESO_20261124.md, sezione 6 (scritta prima dei numeri) e sezione 3.4 (presa col nodo giusto);
l'emendamento del 25/11: E1 (colonna giudizio: ribasato e non_ribasato per le voci di Step e Broken Correlation,
non_ribasato per quelle dello Slow Drift; nel .md per le prime la tabella del giudizio ribasato e accanto quella non
ribasata) ed E2 (la prima voce di ogni classe e' lo specialista della classe); il secondo emendamento del 25/11 (E6:
accanto all'area per macchina la colonna area_media_armonica sulle macchine giudicate del gruppo, che e' il numero con
cui la lista v3 e' ordinata sullo sviluppo; area_macchina_peggiore resta come colonna in piu'). Nessun numero di voce
e' scritto a mano qui: voci, classi, specialisti e macchine vengono dalla tabella delle voci.

Legge soltanto le uscite di giudizio_esteso.py (test_per_giudizio.csv, test_per_run.csv, test_ingressi.json, con gli
sha256 ricontrollati) e la tabella delle voci (voci_estese.json). Non legge punteggi, telemetria, manifest ne' il
registro delle aperture. Passate: G2_con e G2_senza_179_01 (voci di Step e Broken Correlation, giudizio ribasato),
uff_con e uff_senza_179_01 (tutte le voci, giudizio non ribasato); in prova bastano quelle che ci sono.

Uscite, nella cartella --out (nuova):
- conteggi.csv: una riga per voce, giudizio, variante, macchina, gruppo, ripetizione e punto (piano, sezione 6);
- aree.csv: una riga per voce, giudizio, variante, macchina e gruppo, con l'area, l'area per ripetizione, il minimo
  sulle ripetizioni, l'area di sviluppo della stessa macchina, la media armonica dell'area sulle macchine giudicate
  del gruppo (zero se una macchina e' a zero, n.d. se una macchina non ha run della classe) con accanto quella di
  sviluppo, e in piu' l'area sulla macchina peggiore del gruppo;
- non_giudicabili.csv: quello che non si puo' giudicare, col motivo;
- RISULTATI_TEST_ESTESO.md e riassunto_esteso.json (impronte delle uscite e degli ingressi).

L'area. Per ripetizione y = prese col nodo giusto / guasti e x = falsi episodi / ore pulite a ognuno dei quattro punti;
media dei due rapporti sulle ripetizioni; poi l'integrale in scala logaritmica fra 1/6 e 6, coi punti oltre 6 ignorati
e quelli sotto 1/6 contati a 1/6. Le funzioni area e vero e le costanti SAT, L, U sono COPIATE da
  <AUTHOR_WORKDIR>/RISULTATI_24_NOVEMBRE/verifica_metrica/01_area.py
  sha256 dell'originale: 9371f117a7fa1507d669db69ef8cf79da81570ca2303012933a9ba10e7a3f128 (righe 12-13, 17-18, 21-31)
senza cambiare un carattere (controlla_copia lo ricontrolla a ogni corsa contro il file originale). Il resto del conto
segue calcola() dello stesso file (righe 60-106): somme per ripetizione, rapporti, media sulle ripetizioni. Sulle run
chiuse c'e' una riga sola per ripetizione e punto; la stessa funzione aree_da_conteggi, data in ingresso l'unione dei
conteggi dei cinque fold di prova, rifa' l'area «sull'unione» della classifica (prova del piano 5.2).

La media armonica. La funzione armonica e' COPIATA da
  <AUTHOR_WORKDIR>/DOPO_LANCIO_20261117/test_esteso/fissa_lista_area_v3.py
  sha256 dell'originale: 4a1d8459394ce8545c79e75a455c77e88aa5113d7cf264ce9f136167d565aa36 (righe 45-48)
cioe' dallo script che ha scritto la lista v3: n diviso la somma dei reciproci, zero se un'area e' zero.

Correzioni dopo la revisione indipendente (25/11/2026, fatte dal pacchetto 9 su richiesta del coordinatore; il file e'
del pacchetto 2: copia di prima in apertura_estesa/prima_delle_correzioni_revisione/riassunto_esteso.py, sha256
57534e375e687600051647f7ee6d31586e4eb8dbdd34b99044226bdf6e2845eb, diff in
apertura_estesa/diff/correzioni_revisione__riassunto_esteso.py.diff). Il resto e' uguale al byte.
 R1 (revisione B 2.1, C 2.1; terzo emendamento E7): argomento nuovo --non-finiti FILE, l'esito del conto E7
    (non_finiti_esteso.py, non_finiti.json), obbligatorio fuori dalla prova; deve riferirsi alle stesse passate (lo
    sha256 degli ingressi di uff_con e di uff_senza_179_01 nel conto uguale a quello di queste passate). In testa a
    RISULTATI_TEST_ESTESO.md, prima delle regole, la sezione del conto: l'avviso se una voce diversa dalla 18 ha righe
    non finite sulle run giudicate, i conteggi per voce, macchina e gruppo (righe lette, righe non finite, run con righe
    non finite, run senza nessun punteggio e quante di queste sono guasti della classe), e per la voce 18 l'area per
    macchina e la media armonica adottate e senza le ore pulite delle run senza nessun punteggio. Lo sha256 del file
    entra in riassunto_esteso.json. Senza l'argomento (solo in prova) il documento e' quello di prima.
 R2 (revisione C 3.1): la nota «soglia tarata su righe che il modello ha visto in addestramento» si scrive solo per le
    voci per cui il piano 3.3 dice che la taratura e' in campione, cioe' le addestrate senza etichette che non sono la
    Rete B (con la v3: C5 e M14); per i supervisionati (taratura sui «tutti meno t», fuori campione) e per la Rete B
    (pozzo fuori campione delle reti di piega, decisione D2) il campo taratura_su_addestramento del metro e' vero ma la
    nota sarebbe falsa, e non si scrive.

Uso:
  $V -I -B riassunto_esteso.py --passata G2_con=DIR --passata G2_senza_179_01=DIR --passata uff_con=DIR \\
      --passata uff_senza_179_01=DIR --voci voci_estese.json --non-finiti non_finiti.json --out DIR
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QUI = Path(__file__).resolve().parent
if str(QUI) not in sys.path:
    sys.path.insert(0, str(QUI))
import comune_esteso as C  # noqa: E402
import voci_estese as VE  # noqa: E402

AREA_ORIGINE = Path("<AUTHOR_WORKDIR>/RISULTATI_24_NOVEMBRE/verifica_metrica/01_area.py")
SHA_AREA_ORIGINE = "9371f117a7fa1507d669db69ef8cf79da81570ca2303012933a9ba10e7a3f128"
RIGHE_COPIATE = ((12, 13), (17, 18), (21, 31))         # righe dell'originale, da 1, estremi compresi
ARMONICA_ORIGINE = QUI.parent / "fissa_lista_area_v3.py"
SHA_ARMONICA_ORIGINE = "4a1d8459394ce8545c79e75a455c77e88aa5113d7cf264ce9f136167d565aa36"
RIGHE_ARMONICA = ((45, 48),)

# ==== COPIA da verifica_metrica/01_area.py ====
SAT = {"satura_cpu", "satura_mem", "satura_cpu_ombra", "satura_mem_ombra"}
L, U = 1 / 6, 6.0


def vero(s):
    return s.astype(object).where(s.notna(), False).astype(str).str.lower().isin(("true", "1", "1.0"))


def area(x, y):
    """Integrale di Y(x) in d(ln x) fra L e U diviso ln(U/L); Y = massimo degli y con max(x, L) <= x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x <= U)
    if not ok.any():
        return 0.0
    xs, ys = np.maximum(x[ok], L), y[ok]
    o = np.argsort(xs, kind="stable")
    xs, ys = xs[o], np.maximum.accumulate(ys[o])
    bordi = np.r_[xs, U]
    return float(np.sum(ys * (np.log(bordi[1:]) - np.log(bordi[:-1]))) / np.log(U / L))
# ==== FINE DELLA COPIA ====


# ==== COPIA da fissa_lista_area_v3.py ====
def armonica(v):
    """Media armonica delle aree sulle macchine giudicate; zero se una macchina e' a zero."""
    v = [float(x) for x in v if x == x]
    return 0.0 if min(v) <= 0 else len(v) / sum(1 / x for x in v)
# ==== FINE DELLA COPIA DELLA MEDIA ARMONICA ====


ETICHETTE = ("p1su6", "p1su3", "p1", "p6")             # i quattro punti, nell'ordine di 01_area.py (PUNTI, riga 9)
NOME_PUNTO = {"p1su6": "1/6", "p1su3": "1/3", "p1": "1", "p6": "6"}
VARIANTI = ("con", "senza_179_01")
PASSATE = ("G2_con", "G2_senza_179_01", "uff_con", "uff_senza_179_01")
PRO = "<MACHINE_TIAGO_PRO>"
NOME_MACCHINA = {"<MACHINE_TIAGO>": "TIAGo", "<MACHINE_TIAGO_PRO>": "TIAGo Pro", "<MACHINE_SIMULATION>": "simulazione"}
CHIAVI_RIGA = ["dataset", "macchina", "schema", "ripetizione", "etichetta_punto"]
CHIAVI_AREA = ("voce_n", "giudizio", "variante", "macchina", "gruppo")


def _controlla_blocco(origine, sha_atteso, righe, inizio, fine):
    if not origine.is_file():
        raise SystemExit(f"{origine} non si trova: la copia non si puo' ricontrollare")
    sha = C.sha256(origine)
    if sha != sha_atteso:
        raise SystemExit(f"{origine}: sha256 {sha}, la copia viene da {sha_atteso}")
    orig = origine.read_text().splitlines()
    attese = [r for a, b in righe for r in orig[a - 1:b] if r.strip()]
    mie = Path(__file__).read_text().splitlines()
    i, j = mie.index(inizio), mie.index(fine)
    copiate = [r for r in mie[i + 1:j] if r.strip()]
    if copiate != attese:
        raise SystemExit(f"le righe copiate da {origine.name} non sono piu' quelle dell'originale")
    return dict(file=str(origine), sha256=sha, righe=[list(x) for x in righe], righe_confrontate=len(attese))


def controlla_copia():
    """Le righe copiate (SAT, L e U, vero, area da 01_area.py; armonica da fissa_lista_area_v3.py) sono ancora quelle
    degli originali, e gli originali hanno lo sha256 scritto in testa. Confronto riga per riga senza le righe vuote.
    Torna la provenienza dell'area, con dentro quella della media armonica."""
    out = _controlla_blocco(AREA_ORIGINE, SHA_AREA_ORIGINE, RIGHE_COPIATE,
                            "# ==== COPIA da verifica_metrica/01_area.py ====", "# ==== FINE DELLA COPIA ====")
    out["media_armonica"] = _controlla_blocco(ARMONICA_ORIGINE, SHA_ARMONICA_ORIGINE, RIGHE_ARMONICA,
                                              "# ==== COPIA da fissa_lista_area_v3.py ====",
                                              "# ==== FINE DELLA COPIA DELLA MEDIA ARMONICA ====")
    return out


# ---------------------------------------------------------------- lettura delle passate
def nome_passata(nome):
    """(giro, variante) dal nome: G2_con, G2_senza_179_01, uff_con, uff_senza_179_01."""
    for pref, giro in (("G2_", "G2"), ("uff_", "ufficiale")):
        if nome.startswith(pref) and nome[len(pref):] in VARIANTI:
            return giro, nome[len(pref):]
    raise SystemExit(f"passata {nome!r}: il nome deve essere uno di {PASSATE}")


def _tabella(f):
    try:
        return pd.read_csv(f, low_memory=False, dtype={"voce_n": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def leggi_passata(nome, cartella, sha_tabella):
    d = Path(cartella)
    ing = json.loads((d / "test_ingressi.json").read_text())
    for f, sha in ing["uscite"].items():
        if C.sha256(d / f) != sha:
            raise SystemExit(f"{d / f}: sha256 diverso da quello di test_ingressi.json")
    giro, variante = nome_passata(nome)
    if ing.get("giro") != giro:
        raise SystemExit(f"{d}: giro {ing.get('giro')}, il nome della passata dice {giro}")
    if (ing.get("tabella_delle_voci") or {}).get("sha256") != sha_tabella:
        raise SystemExit(f"{d}: giudicata con un'altra tabella delle voci")
    if list(ing.get("etichette_dei_punti") or []) != list(ETICHETTE):
        raise SystemExit(f"{d}: punti {ing.get('etichette_dei_punti')}, attesi {list(ETICHETTE)}")
    if bool(ing.get("escluse")) != (variante != "con"):
        raise SystemExit(f"{d}: run escluse {ing.get('escluse')}, la variante e' «{variante}»")
    return dict(nome=nome, giro=giro, variante=variante, giudizio=VE.GIUDIZIO_DEL_GIRO[giro], cartella=str(d), ing=ing,
                sha256_ingressi=C.sha256(d / "test_ingressi.json"), pg=_tabella(d / "test_per_giudizio.csv"),
                pr=_tabella(d / "test_per_run.csv"))


def _della_voce(t, n):
    """Le righe che servono la voce n: la colonna voce_n porta una o piu' voci, separate da uno spazio."""
    if not len(t):
        return t
    return t[[str(n) in str(x).split() for x in t["voce_n"]]]


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x


# ---------------------------------------------------------------- conteggi
def _colonna(r, nome):
    """La colonna, o tutta vuota se la tabella non l'ha: una passata con soli modelli che non attribuiscono (per esempio
    D3_theilsen_cpu, senza punteggi di nodo) non porta att_proc_K5. Vuoto vale falso, come in 01_area.vero."""
    return r[nome] if nome in r.columns else pd.Series(np.nan, index=r.index, dtype=object)


def presa_col_nodo_giusto(r, classe):
    """Piano 3.4, come 01_area.py:40-46. Step e Broken Correlation: att_proc_K5. Slow Drift (solo saturazioni): A10
    vero e, se il modello non attribuisce o il braccio e' ombra, sat_giusta, altrimenti att_proc_K5. Le colonne
    attribuzione e braccio ci sono sempre quando il giudizio e' fatto con l'attribuzione (col sigillo e' obbligatoria)."""
    if classe != "Slow Drift":
        return vero(_colonna(r, "att_proc_K5"))
    via_sat = (r["attribuzione"].astype(str) == "non_attribuisce") | (r["braccio"].astype(str) == "ombra")
    return vero(r["A10"]) & np.where(via_sat, vero(_colonna(r, "sat_giusta")), vero(_colonna(r, "att_proc_K5")))


# R2: le voci tarate in campione secondo il piano 3.3 (addestrate senza etichette, non la Rete B: decisione D2)
TARATURA_FUORI_CAMPIONE = ("RB_max_ins",)


def taratura_in_campione(v):
    return v.get("tipo") == "addestrata_senza_etichette" and v.get("modello") not in TARATURA_FUORI_CAMPIONE


def sezione_non_finiti(e7, voci_di_tab):
    """R1: le righe in testa a RISULTATI_TEST_ESTESO.md dal conto E7 (non_finiti.json)."""
    md = ["## Righe col punteggio non finito sulle run giudicate (terzo emendamento, E7)", ""]
    altre = e7.get("voci_diverse_dalla_18_con_righe_non_finite") or []
    if altre:
        md += [f"ATTENZIONE: voci diverse dalla 18 con righe non finite sulle run giudicate: "
               f"{', '.join(str(n) for n in altre)}. Il metro tratta un punteggio non finito come nessun allarme.", ""]
    else:
        md += ["Nessuna voce diversa dalla 18 ha righe non finite sulle run giudicate.", ""]
    if e7.get("ore_dei_segmenti_diverse_dal_giudizio") or e7.get("errori_di_scelta"):
        md += [f"ATTENZIONE: nel conto {e7.get('ore_dei_segmenti_diverse_dal_giudizio')} righe con ore diverse dal "
               f"giudizio e {e7.get('errori_di_scelta')} errori di scelta dei file.", ""]
    md += ["Per voce: righe non finite su righe lette dal metro (somma sulle ripetizioni), e per passata, macchina e "
           "gruppo le run con righe non finite, le run senza nessun punteggio e quante di queste sono guasti della classe "
           "della voce (solo conteggi).", ""]
    for n in sorted(e7.get("per_voce") or {}, key=int):
        v = e7["per_voce"][n]
        det = "; ".join(f"{k.replace('|', ' ')}: {x['righe_non_finite']} righe, {x['run_con_righe_non_finite']} run con "
                        f"righe non finite, {x['run_senza_nessun_punteggio']} senza nessun punteggio (guasti della "
                        f"classe {x.get('run_senza_punteggio_guasti_della_classe', 'n.d.')})"
                        for k, x in sorted(v["per_macchina"].items()) if x["righe_non_finite"])
        md.append(f"- voce {n}: {v['righe_non_finite']} su {v['righe_lette']}" + (f"; {det}" if det else ""))
    md.append("")
    aree = pd.DataFrame(e7.get("aree") or [])
    if len(aree):
        md += ["Area per macchina e media armonica della voce senza punteggio sulle run (voce 18 e ogni voce con run "
               "senza nessun punteggio), adottata e senza le ore pulite delle run senza nessun punteggio:", ""]
        for (n, var, G, conto), g in aree.groupby(["voce_n", "variante", "gruppo", "conto"], sort=True):
            md.append(f"- voce {n}, variante {var}, gruppo {G}, {conto.replace('_', ' ')}: " + ", ".join(
                f"{NOME_MACCHINA.get(m, m)} {_n(x, 3)}" for m, x in zip(g["macchina"], g["area"]))
                + f"; media armonica {_n(g['area_media_armonica'].iloc[0], 3)}")
        md.append("")
    return md


def conteggi_della_passata(P, tab):
    """Le righe di conteggi.csv di una passata, le voci del giro che la passata non ha, e le terne (voce, macchina,
    gruppo) in cui il metro non aveva niente da giudicare."""
    pg, pr, ing = P["pg"], P["pr"], P["ing"]
    sha_file = ing.get("punteggi") or {}
    non_punt = ing.get("non_punteggiate_tolte_dalle_attese_per_file") or {}
    escluse = ing.get("run_escluse_col_motivo") or {}
    righe, assenti, vuote = [], [], []
    for v in VE.voci_del_giro(tab, P["giro"]):
        n, cl = v["voce_n"], v["classe"]
        g = _della_voce(pg, n)
        if len(g):
            g = g[g["regola"].astype(str) == v["regola"]]
        if not len(g):
            assenti.append(n)
            continue
        r = _della_voce(pr, n)
        if len(r):
            r = r[(r["regola"].astype(str) == v["regola"]) & (r["classe"].astype(str) == cl)]
            if cl == "Slow Drift":                                  # contano solo le saturazioni
                r = r[r["tipo"].astype(str).isin(SAT)]
        if len(r):
            r = r.assign(_preso=presa_col_nodo_giusto(r, cl), _presa=vero(r["presa"]))
            cont = r.groupby(CHIAVI_RIGA).agg(guasti=("run", "size"), run_unici=("run", "nunique"),
                                              prese_nodo_giusto=("_preso", "sum"), prese_grezze=("_presa", "sum"))
            if not (cont["guasti"] == cont["run_unici"]).all():
                raise SystemExit(f"{P['nome']}, voce {n}: run doppie nelle righe per run")
        else:
            cont = None
        if g.duplicated(CHIAVI_RIGA).any():
            raise SystemExit(f"{P['nome']}, voce {n}: giudizi doppi")
        for _, x in g.iterrows():
            k = tuple(x[c] for c in CHIAVI_RIGA)
            c = cont.loc[k] if cont is not None and k in cont.index else None
            ep, ore = _num(x.get("ep")), _num(x.get("ore"))
            fg = x.get("file_giudizio")
            fg = None if fg is None or (isinstance(fg, float) and math.isnan(fg)) else str(fg)
            np_file = non_punt.get(fg) or {} if fg else {}
            err = x.get("errore")
            err = None if err is None or (isinstance(err, float) and math.isnan(err)) or str(err).strip() == "" else str(err)
            if err is None and c is None and _num(x.get("n_run")) == 0 and ore == 0 and not _num(x.get("n_pulite_lunghe")) > 0:
                # il metro scrive una riga anche dove non c'e' niente da giudicare (n_run 0 e 0 ore: per esempio il
                # TIAGo Pro sul gruppo D): non e' una riga di conteggi, finisce fra i non giudicabili col suo motivo
                vuote.append((n, str(x["macchina"]), str(x["schema"])[len("test_"):]))
                continue
            note = []
            if v["specialista_della_classe"]:
                note.append("specialista della classe (prima voce della lista, E2)")
            if str(x.get("taratura_su_addestramento")).lower() == "true" and taratura_in_campione(v):     # R2
                note.append("soglia tarata su righe che il modello ha visto in addestramento (convenzione del lancio)")
            if escluse:
                note.append(f"run escluse in questa passata: {len(escluse)}")
            if ing.get("prova"):
                note.append(f"PROVA: fold di sviluppo {ing.get('prova_fold')} come gruppo {ing.get('gruppo_prova')}")
            righe.append(dict(
                voce_n=n, classe=cl, specialista=bool(v["specialista_della_classe"]), modello=v["modello"],
                configurazione=v["configurazione"], regola=v["regola"], addestramento=v["addestramento"],
                giudizio=P["giudizio"], giudizio_adottato=(P["giudizio"] == v["giudizio_adottato"]),
                file_giudizio=fg, sha256_file_giudizio=sha_file.get(fg) if fg else None,
                dataset=str(x["dataset"]), macchina=str(x["macchina"]), gruppo=str(x["schema"])[len("test_"):],
                variante=P["variante"], ripetizione=int(x["ripetizione"]), etichetta_punto=str(x["etichetta_punto"]),
                guasti=int(c["guasti"]) if c is not None else 0,
                prese_nodo_giusto=int(c["prese_nodo_giusto"]) if c is not None else 0,
                prese_grezze=int(c["prese_grezze"]) if c is not None else 0,
                ep=ep, ore=ore, falsi_ora=(ep / ore if ore and ore > 0 else math.nan), theta=_num(x.get("theta")),
                ore_taratura=_num(x.get("ore_taratura")), falsi_ammessi_taratura=_num(x.get("falsi_ammessi_taratura")),
                taratura_su_addestramento=str(x.get("taratura_su_addestramento")).lower() == "true",
                run_non_punteggiate="; ".join(f"{run}: {m}" for run, m in sorted(np_file.items())),
                nota="; ".join(note),
                errore=err, punto=_num(x.get("punto")), n_run=_num(x.get("n_run")),
                n_pulite_lunghe=_num(x.get("n_pulite_lunghe")), configurazione_giudicata=str(x["configurazione"]),
                forma_della_voce=str(x.get("forma_della_voce")), giro=P["giro"], passata=P["nome"]))
    return righe, assenti, sorted(set(vuote))


COLONNE_CONTEGGI = ["voce_n", "classe", "specialista", "modello", "configurazione", "regola", "addestramento", "giudizio",
                    "giudizio_adottato", "file_giudizio", "sha256_file_giudizio", "dataset", "macchina", "gruppo",
                    "variante", "ripetizione", "etichetta_punto", "guasti", "prese_nodo_giusto", "prese_grezze", "ep",
                    "ore", "falsi_ora", "theta", "ore_taratura", "falsi_ammessi_taratura", "taratura_su_addestramento",
                    "run_non_punteggiate", "nota", "errore", "punto", "n_run", "n_pulite_lunghe",
                    "configurazione_giudicata", "forma_della_voce", "giro", "passata"]


# ---------------------------------------------------------------- aree
def aree_da_conteggi(cont, per=CHIAVI_AREA):
    """Una riga per gruppo di `per`, col conto di 01_area.calcola: per ripetizione e punto le somme di prese, guasti,
    falsi episodi e ore (sulle chiuse una riga sola; nell'unione delle prove una per fold), y = prese / guasti e
    x = ep / ore, media dei due rapporti sulle ripetizioni, area. Senza guasti, senza ore o con un giudizio con errore
    l'area non si da' (n.d., mai 0)."""
    out = []
    if not len(cont):
        return pd.DataFrame(out)
    for chiave, g in cont.groupby(list(per), sort=True):
        chiave = chiave if isinstance(chiave, tuple) else (chiave,)
        riga = dict(zip(per, chiave))
        s = g.groupby(["ripetizione", "etichetta_punto"]).agg(
            prese=("prese_nodo_giusto", "sum"), grezze=("prese_grezze", "sum"), guasti=("guasti", "sum"),
            ep=("ep", "sum"), ore=("ore", "sum"), righe=("ep", "size"), ep_validi=("ep", "count"),
            ore_valide=("ore", "count")).reset_index()
        errori = sorted({str(e) for e in g["errore"].dropna()}) if "errore" in g else []
        rip = sorted(s["ripetizione"].unique())
        guasti = sorted(s["guasti"].unique())
        punti = sorted(s["etichetta_punto"].unique())
        motivo = None
        if errori:
            motivo = f"giudizio con errore: {errori[0]}"
        elif (s["ep_validi"] != s["righe"]).any() or (s["ore_valide"] != s["righe"]).any():
            motivo = "falsi episodi o ore mancanti in un giudizio"
        elif punti != sorted(ETICHETTE) or len(s) != len(rip) * len(ETICHETTE):
            motivo = f"punti di lavoro incompleti: {punti}"
        elif len(guasti) != 1:
            motivo = f"guasti diversi fra ripetizioni o punti: {guasti}"
        elif guasti[0] == 0:
            motivo = "nessuna run della classe"
        elif not (s["ore"] > 0).all():
            motivo = "nessuna ora pulita giudicata"
        riga.update(ripetizioni=len(rip), guasti=int(guasti[0]) if len(guasti) == 1 else None,
                    ore=float(s.groupby("ripetizione")["ore"].first().mean()) if len(s) else math.nan,
                    giudicabile=motivo is None, motivo=motivo or "")
        with np.errstate(divide="ignore", invalid="ignore"):
            s["y"] = s["prese"] / s["guasti"]
            s["x"] = s["ep"] / s["ore"]
        um = s.groupby("etichetta_punto").agg(y=("y", "mean"), x=("x", "mean"), prese=("prese", "mean"),
                                              grezze=("grezze", "mean"), ep=("ep", "mean")).reindex(list(ETICHETTE))
        for p in ETICHETTE:
            riga[f"prese_nodo_giusto_{p}"] = _num(um["prese"].get(p))
            riga[f"prese_grezze_{p}"] = _num(um["grezze"].get(p))
            riga[f"ep_{p}"] = _num(um["ep"].get(p))
            riga[f"falsi_ora_{p}"] = _num(um["x"].get(p))
        if motivo is None:
            riga["area"] = area(um["x"].values, um["y"].values)
            per_rip = {}
            for r_, q in s.groupby("ripetizione"):
                q = q.set_index("etichetta_punto").reindex(list(ETICHETTE))
                per_rip[int(r_)] = area(q["x"].values, q["y"].values)
            riga["area_per_ripetizione"] = " ".join(f"r{r_}:{a:.6f}" for r_, a in sorted(per_rip.items()))
            riga["area_minima_sulle_ripetizioni"] = min(per_rip.values())
        else:
            riga.update(area=math.nan, area_per_ripetizione="", area_minima_sulle_ripetizioni=math.nan)
        out.append(riga)
    return pd.DataFrame(out)


def media_armonica_del_gruppo(righe):
    """Secondo emendamento (E6): la media armonica dell'area sulle macchine GIUDICATE del gruppo, cioe' quelle che in
    quel gruppo hanno righe di conteggi (sul gruppo D il TIAGo Pro non c'e'). `righe`: le righe di aree_da_conteggi di
    una voce, un giudizio, una variante e un gruppo. Torna (valore, quante macchine, nota): n.d. (NaN) se una macchina
    giudicata non ha run della classe o non ha un'area per un altro motivo; zero se una macchina e' a zero (lo fa
    armonica); altrimenti la media armonica."""
    if not len(righe):
        return math.nan, 0, "n.d.: nessuna macchina giudicata nel gruppo"
    macchine = sorted(righe["macchina"])
    senza = sorted(righe[~righe["giudicabile"].astype(bool)]["macchina"])
    if senza:
        motivi = sorted({str(m) for m in righe[~righe["giudicabile"].astype(bool)]["motivo"]})
        return math.nan, len(macchine), (f"n.d.: {', '.join(NOME_MACCHINA.get(m, m) for m in senza)} senza area "
                                         f"({'; '.join(motivi)})")
    return (armonica(righe["area"].tolist()), len(macchine),
            f"media armonica su {len(macchine)} macchine ({', '.join(NOME_MACCHINA.get(m, m) for m in macchine)})")


def aree_del_test(cont, tab):
    """aree.csv: aree_da_conteggi piu' le colonne della voce, l'area di sviluppo, la media armonica del gruppo (E6) e,
    in piu', la macchina peggiore del gruppo."""
    a = aree_da_conteggi(cont)
    if not len(a):
        return a
    voci = {v["voce_n"]: v for v in tab["voci"]}
    righe = []
    for _, x in a.iterrows():
        v = voci[int(x["voce_n"])]
        if x["giudizio"] == v["giudizio_adottato"]:
            svil, fonte = v["area_sviluppo"]["per_macchina"].get(x["macchina"]), "LISTA"
        elif v.get("area_sviluppo_non_ribasato"):
            svil = v["area_sviluppo_non_ribasato"]["per_macchina"].get(x["macchina"])
            fonte = "area_due_bracci/area_primo_giro (giudizio del lancio, senza ribasamento)"
        else:
            svil, fonte = None, ""
        # la media armonica di sviluppo, sulle macchine dello sviluppo: quella della lista per il giudizio adottato,
        # quella rifatta dalle tre aree del primo giro per il giudizio non ribasato delle voci di Step e Broken Correlation
        if x["giudizio"] == v["giudizio_adottato"]:
            svil_arm = v["area_sviluppo"].get("media_armonica")
        elif v.get("area_sviluppo_non_ribasato"):
            per_m = [v["area_sviluppo_non_ribasato"]["per_macchina"].get(m) for m in v["macchine"]]
            svil_arm = armonica(per_m) if all(y is not None for y in per_m) else None
        else:
            svil_arm = None
        righe.append(dict(classe=v["classe"], specialista=bool(v["specialista_della_classe"]), modello=v["modello"],
                          configurazione=v["configurazione"], regola=v["regola"], addestramento=v["addestramento"],
                          giudizio_adottato=(x["giudizio"] == v["giudizio_adottato"]),
                          area_sviluppo=math.nan if svil is None else float(svil), fonte_area_sviluppo=fonte,
                          area_sviluppo_media_armonica=math.nan if svil_arm is None else float(svil_arm),
                          macchine_dello_sviluppo=len(v["macchine"])))
    a = pd.concat([a.reset_index(drop=True), pd.DataFrame(righe)], axis=1)
    # la media armonica del gruppo (E6) e, in piu', la macchina peggiore: quest'ultima solo dove la voce ha un'area su
    # tutte le macchine su cui e' giudicata nello sviluppo (piano, sezione 6)
    peggiore, nota, arm, arm_n, arm_nota = [], [], [], [], []
    for _, x in a.iterrows():
        v = voci[int(x["voce_n"])]
        gruppo = a[(a["voce_n"] == x["voce_n"]) & (a["giudizio"] == x["giudizio"]) & (a["variante"] == x["variante"])
                   & (a["gruppo"] == x["gruppo"])]
        val, quante, testo = media_armonica_del_gruppo(gruppo)
        arm.append(val)
        arm_n.append(quante)
        arm_nota.append(testo)
        q = gruppo[gruppo["giudicabile"].astype(bool)]
        con_area = sorted(q["macchina"])
        if con_area == sorted(v["macchine"]):
            peggiore.append(float(q["area"].min()))
            nota.append(f"minimo su {len(con_area)} macchine")
        else:
            peggiore.append(math.nan)
            nota.append(f"n.d.: area su {len(con_area)} delle {len(v['macchine'])} macchine dello sviluppo")
    a["area_media_armonica"] = arm
    a["macchine_della_media_armonica"] = arm_n
    a["nota_media_armonica"] = arm_nota
    a["area_macchina_peggiore"] = peggiore
    a["nota_macchina_peggiore"] = nota
    testa = ["voce_n", "classe", "specialista", "modello", "configurazione", "regola", "addestramento", "giudizio",
             "giudizio_adottato", "macchina", "gruppo", "variante", "area", "area_per_ripetizione",
             "area_minima_sulle_ripetizioni", "area_sviluppo", "fonte_area_sviluppo", "area_media_armonica",
             "macchine_della_media_armonica", "area_sviluppo_media_armonica", "macchine_dello_sviluppo",
             "nota_media_armonica", "guasti", "ore", "giudicabile", "motivo", "area_macchina_peggiore",
             "nota_macchina_peggiore", "ripetizioni"]
    return a[testa + [c for c in a.columns if c not in testa]]


# ---------------------------------------------------------------- che cosa non si puo' giudicare
def non_giudicabili(passate, cont, aree, tab, assenti_per_passata):
    """Piano, sezione 6: le sei ragioni. «atteso» dice se il piano l'aveva scritto prima (punti 1, 2, 3, 5), se dipende
    dai dati (punto 4) o se e' una voce lasciata fuori (punto 6). In prova i punti 1 e 2 non valgono (un fold di
    sviluppo fa da gruppo) e la colonna lo dice."""
    righe = []
    voci = {v["voce_n"]: v for v in tab["voci"]}
    for P in passate:
        ing = P["ing"]
        prova = bool(ing.get("prova"))
        fuori = {int(n): m for n, m in (ing.get("voci_fuori") or {}).items()}
        for v in VE.voci_del_giro(tab, P["giro"]):
            n = v["voce_n"]
            base = dict(voce_n=n, classe=v["classe"], configurazione=v["configurazione"], regola=v["regola"],
                        giudizio=P["giudizio"], variante=P["variante"])
            if n in fuori:
                righe.append(dict(base, macchina="tutte", gruppo="tutti", che_cosa="tutta la voce",
                                  motivo=f"voce fuori dall'apertura estesa: {fuori[n]}", punto_del_piano=6,
                                  atteso="dichiarata dal driver (D4)"))
                continue
            if n in assenti_per_passata.get(P["nome"], ()):
                righe.append(dict(base, macchina="tutte", gruppo="tutti", che_cosa="tutta la voce",
                                  motivo="nessuna riga di giudizio in questa passata" + (" (prova parziale)" if prova else ""),
                                  punto_del_piano="", atteso="no" if not prova else "prova"))
                continue
            c = cont[(cont["voce_n"] == n) & (cont["passata"] == P["nome"])] if len(cont) else cont
            a = aree[(aree["voce_n"] == n) & (aree["giudizio"] == P["giudizio"]) & (aree["variante"] == P["variante"])] \
                if len(aree) else aree
            for G in ing.get("gruppi") or []:
                for m in VE.MACCHINE:
                    cm = c[(c["macchina"] == m) & (c["gruppo"] == G)] if len(c) else c
                    if not len(cm):
                        if m not in v["macchine"]:
                            motivo, punto, atteso = (f"voce addestrata e giudicata solo su "
                                                     f"{' e '.join(NOME_MACCHINA[x] for x in v['macchine'])}", 3, "si")
                        elif m == PRO and G == "D":
                            motivo, punto, atteso = "il TIAGo Pro non ha test della divisione", 1, "si"
                        else:
                            motivo, punto, atteso = "nessuna riga di giudizio per questa macchina e questo gruppo", "", "no"
                        righe.append(dict(base, macchina=m, gruppo=G, che_cosa="tutto", motivo=motivo,
                                          punto_del_piano=punto, atteso=atteso))
                        continue
                    am = a[(a["macchina"] == m) & (a["gruppo"] == G)] if len(a) else a
                    if len(am) and bool(am["giudicabile"].iloc[0]):
                        continue
                    motivo_area = str(am["motivo"].iloc[0]) if len(am) else "nessuna riga nelle aree"
                    if motivo_area == "nessuna run della classe" and v["classe"] == "Slow Drift" and G == "D":
                        motivo, punto, atteso = ("nel test della divisione non ci sono saturazioni: niente area e niente "
                                                 "prese, solo falsi all'ora"), 2, "si"
                    elif motivo_area == "nessuna run della classe":
                        motivo, punto, atteso = ("nessuna run della classe su questa macchina in questo gruppo: area "
                                                 "n.d., restano i falsi all'ora"), 4, "dipende dai dati"
                    else:
                        motivo, punto, atteso = motivo_area, "", "no"
                    righe.append(dict(base, macchina=m, gruppo=G, che_cosa="area e prese", motivo=motivo,
                                      punto_del_piano=punto, atteso=atteso if not prova else f"{atteso} (prova)"))
            # punto 5: run del test non punteggiate dalla corsia della voce
            np_voce = sorted({x for x in c["run_non_punteggiate"].dropna().astype(str) if x.strip()}) if len(c) else []
            for x in np_voce:
                righe.append(dict(base, macchina="", gruppo="", che_cosa="run non punteggiate", motivo=x,
                                  punto_del_piano=5, atteso="si per la 140/02 su M1 e M2, altrimenti no"))
    col = ["voce_n", "classe", "configurazione", "regola", "giudizio", "variante", "macchina", "gruppo", "che_cosa",
           "motivo", "punto_del_piano", "atteso"]
    out = pd.DataFrame(righe, columns=col)
    out["punto_del_piano"] = out["punto_del_piano"].astype(str)          # «1», non «1.0», anche accanto a celle vuote
    return out


# ---------------------------------------------------------------- il documento
def _n(v, cifre=2):
    """Numero per il .md: virgola decimale, interi senza decimali, «n.d.» se manca."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n.d."
    if isinstance(v, (bool, np.bool_)):
        return "si" if v else "no"
    v = float(v)
    if abs(v - round(v)) < 1e-9 and cifre <= 2:
        return str(int(round(v)))
    return f"{v:.{cifre}f}".replace(".", ",")


def _tabella_md(aree, tab, classe, giudizio, gruppo, variante="con"):
    q = aree[(aree["classe"] == classe) & (aree["giudizio"] == giudizio) & (aree["gruppo"] == gruppo)
             & (aree["variante"] == variante)] if len(aree) else aree
    if not len(q):
        return ["Nessuna riga.", ""]
    righe = ["| voce | modello, regola | macchina | guasti | prese col nodo giusto a 1/6, 1/3, 1, 6 | falsi episodi a "
             "1/6, 1/3, 1, 6 | ore pulite | area | area di sviluppo |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in q.sort_values(["voce_n", "macchina"]).iterrows():
        nome = f"{int(x['voce_n'])}{' (specialista)' if x['specialista'] else ''}"
        prese = " · ".join(_n(x[f"prese_nodo_giusto_{p}"]) for p in ETICHETTE)
        falsi = " · ".join(_n(x[f"ep_{p}"]) for p in ETICHETTE)
        righe.append(f"| {nome} | {x['configurazione']}, {x['regola']} | {NOME_MACCHINA.get(x['macchina'], x['macchina'])} "
                     f"| {_n(x['guasti'])} | {prese} | {falsi} | {_n(x['ore'])} | {_n(x['area'], 3)} | "
                     f"{_n(x['area_sviluppo'], 3)} |")
    peg = q.drop_duplicates("voce_n").sort_values("voce_n")
    arm = "; ".join(f"voce {int(x['voce_n'])}: {_n(x['area_media_armonica'], 3)} su "
                    f"{int(x['macchine_della_media_armonica'])} macchine (sviluppo {_n(x['area_sviluppo_media_armonica'], 3)}"
                    f" su {int(x['macchine_dello_sviluppo'])})" for _, x in peg.iterrows())
    testo = "; ".join(f"voce {int(x['voce_n'])}: {_n(x['area_macchina_peggiore'], 3)}" for _, x in peg.iterrows())
    return righe + ["", "Media armonica dell'area sulle macchine giudicate del gruppo, il numero con cui la lista e' "
                        "ordinata sullo sviluppo (zero se una macchina e' a zero, n.d. se una macchina non ha run della "
                        f"classe; fra parentesi la media armonica di sviluppo): {arm}.", "",
                    f"In piu', l'area sulla macchina peggiore del gruppo (n.d. dove manca l'area di una macchina dello "
                    f"sviluppo): {testo}.", ""]


def documento(passate, cont, aree, ng, tab, copia, sha_tabella, e7=None):
    prova = any(P["ing"].get("prova") for P in passate)
    # numeri e gruppi di voci dalla tabella, mai scritti a mano (secondo emendamento: la numerazione e' cambiata)
    due_giudizi = [v["voce_n"] for v in tab["voci"] if "G2" in v["passate"]]
    un_giudizio = [v["voce_n"] for v in tab["voci"] if "G2" not in v["passate"]]
    specialisti = [v["voce_n"] for v in tab["voci"] if v["specialista_della_classe"]]
    meno_macchine = [v["voce_n"] for v in tab["voci"] if len(v["macchine"]) < len(VE.MACCHINE)]

    def elenco(numeri):
        return ", ".join(str(n) for n in numeri) if numeri else "nessuna"
    md = ["# Risultati del test esteso sulle accensioni chiuse" + (" (PROVA sullo sviluppo)" if prova else ""), ""]
    if prova:
        md += ["Questo file viene da una PROVA: un fold di sviluppo fa da gruppo chiuso, nessuna run chiusa e' stata "
               "letta. I numeri servono solo a controllare il codice.", ""]
    if e7 is not None:                                                    # R1: in testa al riassunto
        md += sezione_non_finiti(e7, tab["voci"])
    md += ["## Regole e impronte", "",
           "Le diciotto voci sono quelle della lista fissata sullo sviluppo, ognuna nella sua configurazione e con la "
           "sua sola regola d'allarme. Il giudizio e' quello che ha prodotto la classifica: metro del lancio, quattro "
           "punti di lavoro (1/6, 1/3, 1, 6 falsi episodi per ora pulita), soglia per macchina tarata sullo sviluppo, "
           "attribuzione del nodo a K = 5 per processo, P0. Le voci di Step e Broken Correlation "
           f"({elenco(due_giudizi)}) si riportano due volte: col giudizio ribasato (G2, quello adottato) e, accanto, "
           f"senza ribasamento; le voci dello Slow Drift ({elenco(un_giudizio)}) solo senza ribasamento. La prima voce "
           f"di ogni classe ({elenco(specialisti)}) e' lo specialista della classe. La lista e' ordinata con la media "
           "armonica dell'area sulle macchine: per questo, accanto all'area per macchina, c'e' la media armonica sulle "
           "macchine giudicate del gruppo; l'area sulla macchina peggiore resta come numero in piu'.", "",
           f"Lista: sha256 {tab['lista']['sha256']}. Tabella delle voci: sha256 {sha_tabella}. Funzione dell'area "
           f"copiata da verifica_metrica/01_area.py, sha256 {copia['sha256']}; media armonica copiata da "
           f"fissa_lista_area_v3.py, sha256 {copia['media_armonica']['sha256']}.", ""]
    for P in passate:
        ing = P["ing"]
        md.append(f"Passata {P['nome']} ({P['giudizio']}): {P['cartella']}, ingressi sha256 {P['sha256_ingressi']}; "
                  f"run escluse {len(ing.get('escluse') or [])}; gruppi {', '.join(ing.get('gruppi') or [])}.")
    md += ["", "## Come si legge", "",
           "I numeri sono conteggi piccoli: poche run per classe, macchina e gruppo, e circa un'ora o un'ora e mezza di "
           "pulito, quindi un solo falso episodio vale da 0,6 a 1,1 all'ora e i punti 1/6 e 1/3 della curva quasi mai "
           "si risolvono. L'area sulle chiuse salta a gradini grandi e serve da riassunto, non da classifica: si "
           "leggono prima i conteggi. Nessuna scelta si rifa' su questi numeri e nessuna voce cambia posto per loro: "
           "la lista resta quella dello sviluppo. S sono le accensioni sigillate, D il test della divisione.", ""]
    for classe in VE.CLASSI:
        giudizi = ("ribasato", "non_ribasato") if classe in VE.CLASSI_DI_G2 else ("non_ribasato",)
        for G, nome_g in (("S", "gruppo S"), ("D", "gruppo D")):
            for giud in giudizi:
                accanto = " (adottato)" if giud == "ribasato" or classe not in VE.CLASSI_DI_G2 else " (accanto)"
                md += [f"## {classe}, {nome_g}, giudizio {giud.replace('_', ' ')}{accanto}", ""]
                md += _tabella_md(aree, tab, classe, giud, G)
    # differenze della variante senza la 179/01
    md += ["## Differenze della variante senza la 179/01", ""]
    diff = []
    if len(cont) and {"con", "senza_179_01"} <= set(cont["variante"]):
        ch = ["voce_n", "giudizio", "macchina", "gruppo", "ripetizione", "etichetta_punto"]
        a_ = cont[cont["variante"] == "con"].set_index(ch)
        b_ = cont[cont["variante"] == "senza_179_01"].set_index(ch)
        for k in sorted(set(a_.index) | set(b_.index)):
            if k not in a_.index or k not in b_.index:
                diff.append(f"voce {k[0]}, {k[1]}, {NOME_MACCHINA.get(k[2], k[2])}, {k[3]}, r{k[4]}, {NOME_PUNTO[k[5]]}: "
                            f"riga presente solo {'con' if k in a_.index else 'senza'}")
                continue
            x, y = a_.loc[k], b_.loc[k]
            cambi = [f"{c} {_n(x[c])} -> {_n(y[c])}" for c in ("guasti", "prese_nodo_giusto", "prese_grezze", "ep", "ore")
                     if not (x[c] == y[c] or (pd.isna(x[c]) and pd.isna(y[c])))]
            if cambi:
                diff.append(f"voce {k[0]}, {k[1]}, {NOME_MACCHINA.get(k[2], k[2])}, {k[3]}, r{k[4]}, punto "
                            f"{NOME_PUNTO[k[5]]}: " + ", ".join(cambi))
        md += ([f"Righe che cambiano: {len(diff)}.", ""] + [f"- {x}" for x in diff] if diff
               else ["Nessuna riga cambia fra le due varianti."]) + [""]
    else:
        md += ["La variante senza la 179/01 non c'e' fra le passate date" + (" (in prova non si fa)." if prova else "."), ""]
    # ripetizioni e minimo
    md += ["## Ripetizioni e minimo", "",
           "Per le voci con piu' ripetizioni: l'area di ogni ripetizione e il minimo (variante con).", ""]
    if len(aree):
        q = aree[(aree["variante"] == "con") & (aree["ripetizioni"] > 1) & aree["giudicabile"]]
        if len(q):
            md += ["| voce | giudizio | macchina | gruppo | area | per ripetizione | minimo |", "|---|---|---|---|---|---|---|"]
            for _, x in q.sort_values(["voce_n", "giudizio", "gruppo", "macchina"]).iterrows():
                md.append(f"| {int(x['voce_n'])} | {x['giudizio'].replace('_', ' ')} | "
                          f"{NOME_MACCHINA.get(x['macchina'], x['macchina'])} | {x['gruppo']} | {_n(x['area'], 3)} | "
                          f"{str(x['area_per_ripetizione']).replace('.', ',')} | "
                          f"{_n(x['area_minima_sulle_ripetizioni'], 3)} |")
        else:
            md.append("Nessuna voce con piu' ripetizioni e un'area.")
    md += ["", "## Che cosa non si puo' giudicare", "",
           "Scritto prima dei numeri (piano, sezione 6): il TIAGo Pro non ha test della divisione, quindi sul gruppo D "
           "la media armonica e' su due macchine e l'area sulla macchina peggiore non si da'; nel test della "
           "divisione non ci sono saturazioni, quindi per lo Slow Drift su D ci sono solo falsi all'ora; una voce "
           "giudicata nello sviluppo su meno di tre macchine si giudica solo su quelle (con questa lista: "
           f"{elenco(meno_macchine)}); una macchina e un gruppo senza run della classe danno area n.d., mai 0, e allora "
           "anche la media armonica del gruppo e' n.d.; una run che la corsia di una voce non ha punteggiato esce da "
           "quella voce col motivo; una voce che non ha passato le sue prove resta fuori e si elenca.", ""]
    if len(ng):
        q = ng[ng["variante"] == "con"] if "variante" in ng else ng
        md += [f"Righe in non_giudicabili.csv: {len(ng)} ({len(q)} nella variante con). Non attese dal piano: "
               f"{int((q['atteso'].astype(str) == 'no').sum())}.", ""]
        for (motivo, atteso), g in q.groupby(["motivo", "atteso"], sort=True):
            dove = sorted({f"{int(v)}" for v in g["voce_n"]}, key=int)
            md.append(f"- {motivo} (atteso: {atteso}): {len(g)} righe, voci {', '.join(dove)}.")
    else:
        md.append("Niente da elencare.")
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--passata", action="append", required=True, help=f"NOME=DIR, NOME fra {PASSATE}")
    ap.add_argument("--voci", default=str(QUI / "voci_estese.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--non-finiti", help="R1: non_finiti.json del conto E7 (obbligatorio fuori dalla prova)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"{out} esiste gia'")
    copia = controlla_copia()
    tab = VE.leggi(a.voci)
    sha_tab = C.sha256(a.voci)
    cartelle = dict(x.split("=", 1) for x in a.passata)
    if len(cartelle) != len(a.passata):
        raise SystemExit("la stessa passata data due volte")
    passate = [leggi_passata(n, cartelle[n], sha_tab) for n in PASSATE if n in cartelle]
    if len(passate) != len(cartelle):
        raise SystemExit(f"passate {sorted(cartelle)}: i nomi ammessi sono {PASSATE}")
    prove = {bool(P["ing"].get("prova")) for P in passate}
    if len(prove) != 1:
        raise SystemExit("passate di prova e passate vere insieme")
    prova = prove.pop()
    if not prova and [P["nome"] for P in passate] != list(PASSATE):
        raise SystemExit(f"fuori dalla prova servono le quattro passate {PASSATE}")
    # le due varianti di un giro giudicano gli stessi file con la stessa lista: cambiano solo le run escluse
    per_nome = {P["nome"]: P for P in passate}
    for pref in ("G2", "uff"):
        con, senza = per_nome.get(f"{pref}_con"), per_nome.get(f"{pref}_senza_179_01")
        if con and senza:
            for chiave in ("punteggi", "lista", "voci_fuori", "gruppi"):
                if con["ing"].get(chiave) != senza["ing"].get(chiave):
                    raise SystemExit(f"{pref}: le passate con e senza differiscono in «{chiave}»: devono giudicare gli "
                                     "stessi file")
            if (con["ing"].get("elenco") or {}).get("sha256") != (senza["ing"].get("elenco") or {}).get("sha256"):
                raise SystemExit(f"{pref}: le passate con e senza hanno elenchi diversi")
            if (con["ing"].get("cambi") or {}).get("sha256") != (senza["ing"].get("cambi") or {}).get("sha256"):
                raise SystemExit(f"{pref}: le passate con e senza hanno tabelle dei cambi diverse")
    liste = {P["ing"].get("lista", {}).get("sha256") for P in passate}
    if liste != {tab["lista"]["sha256"]}:
        raise SystemExit(f"le passate vengono da liste diverse da quella della tabella delle voci: {sorted(map(str, liste))}")
    e7 = None                                                            # R1
    if a.non_finiti:
        e7 = json.loads(Path(a.non_finiti).read_text())
        for nome in ("uff_con", "uff_senza_179_01"):
            if nome in per_nome:
                ingr = {str(Path(c).resolve()): s for c, s in (e7.get("ingressi") or {}).items()}
                dir_ = str(Path(per_nome[nome]["cartella"]).resolve())
                if ingr.get(dir_) != per_nome[nome]["sha256_ingressi"]:
                    raise SystemExit(f"--non-finiti: il conto E7 non viene dalla passata {nome} di questo riassunto")
    elif not prova:
        raise SystemExit("fuori dalla prova serve --non-finiti (conto E7, terzo emendamento)")
    righe, assenti, vuote = [], {}, {}
    for P in passate:
        r, ass, vuo = conteggi_della_passata(P, tab)
        righe += r
        assenti[P["nome"]] = ass
        vuote[P["nome"]] = vuo
        fuori = {int(n) for n in (P["ing"].get("voci_fuori") or {})}
        if not prova and set(ass) - fuori:
            raise SystemExit(f"{P['nome']}: voci senza righe e non dichiarate fuori {sorted(set(ass) - fuori)}")
    cont = pd.DataFrame(righe, columns=COLONNE_CONTEGGI)
    aree = aree_del_test(cont, tab)
    ng = non_giudicabili(passate, cont, aree, tab, assenti)
    md = documento(passate, cont, aree, ng, tab, copia, sha_tab, e7)
    out.mkdir(parents=True)
    uscite = {}
    for nome, t in (("conteggi.csv", cont), ("aree.csv", aree), ("non_giudicabili.csv", ng)):
        with open(out / nome, "x") as h:
            t.to_csv(h, index=False)
        uscite[nome] = C.sha256(out / nome)
    with open(out / "RISULTATI_TEST_ESTESO.md", "x") as h:
        h.write(md)
    uscite["RISULTATI_TEST_ESTESO.md"] = C.sha256(out / "RISULTATI_TEST_ESTESO.md")
    doc = dict(che_cosa="riassunto del test esteso (piano del 24/11, sezione 6; emendamento E1 ed E2)", prova=prova,
               lista=tab["lista"], tabella_delle_voci={"file": a.voci, "sha256": sha_tab}, funzione_area=copia,
               passate={P["nome"]: dict(cartella=P["cartella"], giro=P["giro"], giudizio=P["giudizio"],
                                        variante=P["variante"], ingressi=P["sha256_ingressi"],
                                        voci_senza_righe=assenti[P["nome"]],
                                        macchine_e_gruppi_senza_niente_da_giudicare=[list(x) for x in vuote[P["nome"]]],
                                        voci_fuori=P["ing"].get("voci_fuori") or {}) for P in passate},
               righe=dict(conteggi=len(cont), aree=len(aree), non_giudicabili=len(ng),
                          non_giudicabili_non_attesi=int((ng["atteso"].astype(str) == "no").sum()) if len(ng) else 0),
               non_finiti=(dict(file=str(Path(a.non_finiti).resolve()), sha256=C.sha256(a.non_finiti))
                           if a.non_finiti else None),
               codice={"riassunto_esteso.py": C.sha256(__file__), "voci_estese.py": C.sha256(VE.__file__),
                       "comune_esteso.py": C.sha256(C.__file__)},
               uscite=uscite)
    with open(out / "riassunto_esteso.json", "x") as h:
        json.dump(doc, h, indent=1, ensure_ascii=False, default=str)
    print(f"scritto {out}: {len(cont)} righe di conteggi, {len(aree)} aree, {len(ng)} righe non giudicabili "
          f"({doc['righe']['non_giudicabili_non_attesi']} non attese)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
