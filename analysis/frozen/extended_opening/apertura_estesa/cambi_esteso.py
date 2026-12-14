#!/usr/bin/env python3
"""COPIA per l'apertura estesa (piano del test esteso, sezioni 2.5 punto 3, 2.6 a e 5.6; pacchetto 8) di
DOPO_LANCIO_20261117/test_finale/cambi_test.py
  sha256 dell'originale: ee02ea6d49356b5752bd53909ac94e05e52e8c5b923faddd60247f41ed56cebb
  diff: apertura_estesa/diff/cambi_esteso.py.diff
Modifiche rispetto all'originale (la regola, la lettura e il confronto col passo 1 sono uguali al byte):
 1. questa testata; import di comune_esteso al posto di comune_test;
 2. guardia: --sigillo vuole il SIGILLO_ESTESO.json (comune_esteso.verifica_sigillo_esteso) e un'apertura estesa in
    corso (comune_esteso.richiedi_estesa_in_corso), al posto di verifica_sigillo e richiedi_apertura_in_corso;
 3. riga del registro: col sigillo l'esito porta il testo della riga «cambi_estesi» (piano 2.2) con lo sha256 del file
    dei cambi e uguale_ufficiale=si|no (piano 2.6 a: confronto con lo sha256 dei cambi ufficiali scritto nella riga
    «cambi» dell'apertura ufficiale; se diverso, le righe delle run del test confrontate campo per campo col file dei
    cambi ufficiale nominato in APERTURA.json ufficiale). La riga la scrive il driver, come in TF; questo script non
    scrive nel registro delle aperture;
 4. nomi nell'esito: «cambi_esteso.py» nelle impronte del codice;
 5. PASSO1 e SCRIPT_PASSO1 con percorso esplicito (in TF erano relativi a QUI.parent, che qui e' test_esteso).

Testo dell'originale:
G2 al test finale (registro 3.34, «Uso al test sigillato»: «per G2 la stessa regola di cambio applicata alla
telemetria delle run sigillate»): la regola del passo 1 sulle run S e D, accanto alle righe di sviluppo del passo 1.

La regola e' quella di secondo_giro/passo1_regola_cambio.py (22/11), riga per riga (cambio_della_sessione qui sotto
e' il corpo del suo ciclo, senza cambiamenti): un nodo cambia regime alla finestra c quando, per 30 finestre di fila da
c, cb_count oppure pub_count sta fuori da [m/3, 3m], con m la mediana sul riferimento R (le prime ceil(0,6 x
n_pre_windows) finestre) e m >= 10; conta il primo cambio della run, cercato dopo R. Il passo 1 leggeva una cache
locale dei CSV aggregati delle sessioni __test (colonne window_id, node_name, cb_count, pub_count); qui si leggono gli
stessi CSV dal dataset (<macchina>/sessions/<run>__test/aggregated_*.csv). Il manifest e' quello della macchina
(L_sim, L_238, L_pro), come nel passo 1.

Modi:
  --prova                 le sole run di sviluppo, rifatte dai CSV del dataset e confrontate con passo1_cambi.csv:
                          devono coincidere campo per campo (dimostra che la lettura dal dataset e' quella della cache);
  --sigillo SIGILLO.json  dentro l'apertura: le run S e D (perimetro), piu' lo stesso controllo sulle run di sviluppo;
                          scrive cambi_test.csv = le 177 righe del passo 1 com'erano, piu' le righe delle run S e D.
Uso: $V -I -B cambi_test.py --out DIR (--prova | --sigillo SIGILLO.json) [--processi 8]

Correzione dopo la revisione indipendente (25/11/2026, 16:30; copia di prima in
apertura_estesa/prima_delle_correzioni_revisione/cambi_esteso.py, sha256 f4ad2502..., diff in
apertura_estesa/diff/correzioni_revisione__cambi_esteso.py.diff): R3 (revisione A, difetto 2) con --sigillo, come prima
cosa e prima di qualunque lettura, si rifiutano PERIMETRO_PROVA, APERTURE_TEST_FINALE, REGISTRO_LANCIO e
PERIMETRO_ACCENSIONI, come giudizio_esteso.py e punteggia_bt.py.
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import comune_esteso as C  # noqa: E402

DL = Path("<AUTHOR_WORKDIR>/DOPO_LANCIO_20261117")        # modifica 5: in TF era QUI.parent
PASSO1 = DL / "secondo_giro" / "passo1" / "passo1_cambi.csv"
SCRIPT_PASSO1 = DL / "secondo_giro" / "passo1_regola_cambio.py"
P, F, MMIN = 30, 3.0, 10.0                      # passo1_regola_cambio.py:20
DS_MACCHINA = {"<MACHINE_TIAGO>": "L_238", "<MACHINE_TIAGO_PRO>": "L_pro", "<MACHINE_SIMULATION>": "L_sim"}
CAMPI = ("finestre", "nR", "onset_w", "fine_w", "cambio_w", "nodo", "segnale", "rapporto", "dove", "minuti_dopo_onset",
         "tipo", "pulita_lunga")


def leggi_sessione(ds, sess_test):
    cart = C.RADICE / ds / "sessions" / sess_test
    parti = sorted(cart.glob("aggregated_*.csv"))
    if not parti:
        raise SystemExit(f"{cart}: nessun aggregated_*.csv")
    d = pd.concat([pd.read_csv(f, usecols=["window_id", "node_name", "cb_count", "pub_count"]) for f in parti],
                  ignore_index=True)
    return d, [str(f) for f in parti]


def cambio_della_sessione(ds, sess, info, d):
    """passo1_regola_cambio.py:30-77, il corpo del ciclo per una sessione (d gia' letto)."""
    if "window_id" not in d.columns:
        d = d.reset_index()
    d["w"] = d["window_id"] - d["window_id"].min()
    npre = int(info.get("n_pre_windows") or 0)
    nR = math.ceil(0.6 * npre)
    pulita = bool(info.get("pulita_lunga")) or "pulita_lunga" in sess
    on = (info.get("start_seconds") or 0) / 10.0
    off = (info.get("end_seconds") or 0) / 10.0
    primo = None
    for col in ("cb_count", "pub_count"):
        piv = d.pivot_table(index="w", columns="node_name", values=col, aggfunc="first", observed=True)
        piv = piv.reindex(range(int(d["w"].max()) + 1))
        m = piv.iloc[:nR].median()
        nodi = m[m >= MMIN].index
        if len(nodi) == 0 or nR == 0:
            continue
        x = piv[nodi]
        fuori = ((x < m[nodi] / F) | (x > m[nodi] * F)) & x.notna()
        fuori.iloc[:nR] = False
        somma = fuori.astype(int).rolling(P).sum()
        for nodo in nodi:
            hit = np.where(somma[nodo].to_numpy() >= P)[0]
            if len(hit):
                c = int(hit[0]) - P + 1
                if primo is None or c < primo[0]:
                    dopo = float(x[nodo].iloc[c:c + P].median())
                    primo = (c, nodo, col, round(dopo / float(m[nodo]), 2))
    if primo is None:
        dove = "mai"
    elif pulita:
        dove = "pulito lungo"
    elif primo[0] < on:
        dove = "prologo"
    elif primo[0] <= off:
        dove = "guasto"
    else:
        dove = "coda"
    return dict(dataset=ds, sessione=sess, tipo=info.get("anomaly_type"), pulita_lunga=pulita,
                bersaglio=info.get("target"), finestre=int(d["w"].max()) + 1, nR=nR, onset_w=round(on, 1),
                fine_w=round(off, 1), cambio_w=None if primo is None else primo[0],
                nodo=None if primo is None else primo[1], segnale=None if primo is None else primo[2],
                rapporto=None if primo is None else primo[3], dove=dove,
                minuti_dopo_onset=None if primo is None or pulita else round((primo[0] - on) / 6, 1))


def una(lavoro):
    ds, run, gruppo = lavoro
    try:
        man = json.loads((C.RADICE / ds / "manifest.json").read_text())["run"]
        info = man[run]
        sess_test = info.get("test_session") or f"{run}__test"
        if sess_test != f"{run}__test":
            raise SystemExit(f"{run}: test_session {sess_test} diversa da {run}__test")
        d, parti = leggi_sessione(ds, sess_test)
        r = cambio_della_sessione(ds, run, info, d)
        r.update(gruppo=gruppo, csv_letti=len(parti))
        return r
    except Exception as e:                       # noqa: BLE001
        # lo sviluppo deve ridare il passo 1: un errore ferma; e per le run del test un errore di I/O passeggero
        # (OSError che non sia FileNotFoundError) o di altro tipo ferma (seconda revisione, punto 1): resta la ripresa
        if gruppo == "sviluppo" or not C.e_errore_di_dato(e):
            raise
        # correzione 5: una run del test non letta esce da G2 col motivo, il driver lo scrive nel registro
        return dict(dataset=ds, sessione=run, gruppo=gruppo, esito=f"non letta: {type(e).__name__}: {e}"[:300],
                    cambio_w=None)


def _norm(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    try:
        f = float(v)
        return repr(round(f, 6))
    except (TypeError, ValueError):
        return str(v)


def confronta(righe, passo1):
    """Le righe di sviluppo rifatte contro passo1_cambi.csv, per (dataset, sessione), sui CAMPI."""
    p1 = passo1[passo1["esito"].isna()].set_index(["dataset", "sessione"])
    diversi, mancanti = [], []
    for r in righe:
        k = (r["dataset"], r["sessione"])
        if k not in p1.index:
            mancanti.append(k)
            continue
        q = p1.loc[k]
        for c in CAMPI:
            a = _norm(r.get(c))
            b = _norm(q.get(c)) if c in q else ""
            if c == "pulita_lunga":
                a, b = str(a == "True"), str(b in ("True", "1.0", "1"))
            if a != b:
                diversi.append(dict(dataset=k[0], sessione=k[1], campo=c, rifatto=a, passo1=b))
    attese = set(p1.index)
    rifatte = {(r["dataset"], r["sessione"]) for r in righe}
    return dict(sessioni_passo1=len(attese), sessioni_rifatte=len(rifatte), mancanti_nel_passo1=len(mancanti),
                non_rifatte=sorted(map(list, attese - rifatte))[:6], n_non_rifatte=len(attese - rifatte),
                campi_diversi=len(diversi), esempi=diversi[:10])


def cambi_ufficiali_dal_registro(sha_selezione):
    """Modifica 3: lo sha256 dei cambi dell'apertura ufficiale, dalla riga «cambi» della selezione fissata che viene
    per ultima prima della sua riga «chiusura» (la passata che ha chiuso). Torna (sha, tutte le righe «cambi»)."""
    righe = C.righe_aperture()
    i_ch = [i for i, r in enumerate(righe) if C.tipo_riga(r) == "chiusura" and C._campi(r).get("selezione") == sha_selezione]
    if len(i_ch) != 1:
        raise SystemExit(f"registro: {len(i_ch)} righe «chiusura» della selezione fissata, attesa una")
    cambi = [(i, r) for i, r in enumerate(righe) if C.tipo_riga(r) == "cambi" and C._campi(r).get("selezione") == sha_selezione]
    prima = [r for i, r in cambi if i < i_ch[0]]
    if not prima:
        raise SystemExit("registro: nessuna riga «cambi» della selezione fissata prima della chiusura")
    return C._campi(prima[-1]).get("cambi"), [r for _i, r in cambi]


def confronta_righe_del_test(f_test, f_ufficiale):
    """Le righe delle run del test (gruppo diverso da «sviluppo») dei due file dei cambi, campo per campo su (dataset,
    sessione) e su CAMPI piu' gruppo ed esito, con la normalizzazione di confronta. Nessun valore stampato: conteggi."""
    a = pd.read_csv(f_test, low_memory=False)
    b = pd.read_csv(f_ufficiale, low_memory=False)
    a, b = a[a["gruppo"].astype(str) != "sviluppo"], b[b["gruppo"].astype(str) != "sviluppo"]
    ka, kb = list(zip(a["dataset"], a["sessione"])), list(zip(b["dataset"], b["sessione"]))
    out = dict(righe_test=len(ka), righe_ufficiali=len(kb), chiavi_doppie=len(ka) - len(set(ka)) + len(kb) - len(set(kb)),
               solo_nel_test=len(set(ka) - set(kb)), solo_nell_ufficiale=len(set(kb) - set(ka)))
    ia, ib = a.set_index(["dataset", "sessione"]), b.set_index(["dataset", "sessione"])
    diversi = 0
    for k in ([] if out["chiavi_doppie"] else sorted(set(ka) & set(kb))):
        for c in CAMPI + ("gruppo", "esito"):
            x = _norm(ia.loc[k].get(c)) if c in ia.columns else ""
            y = _norm(ib.loc[k].get(c)) if c in ib.columns else ""
            if c == "pulita_lunga":
                x, y = str(x in ("True", "1.0", "1")), str(y in ("True", "1.0", "1"))
            diversi += x != y
    out["campi_diversi"] = diversi
    out["uguali"] = (diversi == 0 and out["chiavi_doppie"] == 0 and out["solo_nel_test"] == 0
                     and out["solo_nell_ufficiale"] == 0 and len(ka) > 0)
    return out


def confronta_con_ufficiale(f_test, info):
    """Piano 2.6 a: lo sha256 del file dei cambi rifatto contro quello dei cambi ufficiali (riga «cambi» del registro).
    Se diverso: APERTURA.json ufficiale (percorso e sha256 dal sigillo esteso) nomina il file dei cambi ufficiale, che
    deve avere lo sha256 del registro; poi le righe delle run del test campo per campo."""
    sha_reg, tutte = cambi_ufficiali_dal_registro(info["sha256_selezione_fissata"])
    sha_test = C.sha256(f_test)
    out = dict(sha256_cambi_test=sha_test, sha256_cambi_ufficiali=sha_reg, righe_cambi_nel_registro=len(tutte),
               uguale_ufficiale=sha_test == sha_reg)
    if out["uguale_ufficiale"]:
        return out
    au = info["test_esteso"]["apertura_ufficiale"]
    if C.sha256(au["file"]) != au["sha256"]:
        raise SystemExit("APERTURA.json ufficiale con sha256 diverso da quello del sigillo esteso")
    cambi_uff = (json.loads(Path(au["file"]).read_text()).get("cambi") or {})
    f_uff = cambi_uff.get("file")
    if not f_uff or C.sha256(f_uff) != sha_reg or cambi_uff.get("sha256") != sha_reg:
        raise SystemExit("il file dei cambi ufficiale di APERTURA.json non ha lo sha256 della riga «cambi» del registro")
    out["file_cambi_ufficiali"] = f_uff
    out["righe_del_test"] = confronta_righe_del_test(f_test, f_uff)
    return out


def riga_cambi_estesi(info, f_test, ufficiale):
    """Modifica 3: il testo della riga «cambi_estesi» (piano 2.2), che il driver scrive con comune_esteso.scrivi_riga."""
    righe = ""
    if not ufficiale["uguale_ufficiale"]:
        righe = f" righe_del_test_uguali={'si' if ufficiale['righe_del_test']['uguali'] else 'no'}"
    return (f"cambi_estesi fase=fine esito=ok lista={info['sha256_lista']} cambi={C.sha256(f_test)} "
            f"uguale_ufficiale={'si' if ufficiale['uguale_ufficiale'] else 'no'}{righe}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--processi", type=int, default=8)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prova", action="store_true")
    g.add_argument("--sigillo")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"{out} esiste gia'")
    t0 = time.time()
    info_sig = None
    if a.sigillo:
        for v in ("PERIMETRO_PROVA", "APERTURE_TEST_FINALE", "REGISTRO_LANCIO", "PERIMETRO_ACCENSIONI"):   # R3
            if os.environ.get(v):
                raise SystemExit(f"{v} impostata: col sigillo si lavora nell'ambiente dell'apertura")
        info_sig = C.verifica_sigillo_esteso(a.sigillo)            # modifica 2
        C.richiedi_estesa_in_corso(info_sig)
        os.environ["SIGILLO_LANCIO"] = str(Path(a.sigillo).resolve())
    elif os.environ.get("SIGILLO_LANCIO"):
        raise SystemExit("in prova SIGILLO_LANCIO non deve essere impostata")
    passo1 = pd.read_csv(PASSO1)
    import nucleo  # noqa: PLC0415
    lavori = []
    for ds in ("L_238", "L_pro", "L_sim"):                # le run di sviluppo, come il passo 1
        sv = nucleo.sviluppo_lancio(C.RADICE / ds, str(C.ASS))
        lavori += [(ds, r, "sviluppo") for r in sv["run"]]
    if a.sigillo:
        tenute, _fuori = C.run_del_test(C.RADICE / C.DS, "P0")
        lavori += [(DS_MACCHINA[m], r, G) for r, (_a, m, G) in sorted(tenute.items())]
    with ProcessPoolExecutor(max_workers=a.processi) as ex:
        righe = list(ex.map(una, lavori))
    dev = [r for r in righe if r["gruppo"] == "sviluppo"]
    test = [r for r in righe if r["gruppo"] != "sviluppo"]
    non_lette = {r["sessione"]: r["esito"] for r in test if str(r.get("esito") or "").startswith("non letta")}
    conf = confronta(dev, passo1)
    ok = conf["campi_diversi"] == 0 and conf["n_non_rifatte"] == 0 and conf["mancanti_nel_passo1"] == 0
    out.mkdir(parents=True)
    pd.DataFrame(dev).to_csv(out / "cambi_sviluppo_rifatti.csv", index=False)
    f_test = None
    if a.sigillo:
        tab = pd.concat([passo1.assign(gruppo="sviluppo"), pd.DataFrame(test)], ignore_index=True)
        f_test = out / "cambi_test.csv"
        with open(f_test, "x") as h:
            tab.to_csv(h, index=False)
    ufficiale = confronta_con_ufficiale(f_test, info_sig) if f_test else None      # modifica 3 (piano 2.6 a)
    esito = dict(regola="registro 3.34, regola di cambio di G2 (passo1_regola_cambio.py) sulle run del test",
                 modo="sigillo" if a.sigillo else "prova", sigillo=info_sig, ok=ok, confronto_sviluppo=conf,
                 run_del_test=len(test), cambi_nel_test=int(sum(r["cambio_w"] is not None for r in test)),
                 run_del_test_non_lette=non_lette,
                 file_cambi_test=str(f_test) if f_test else None,
                 sha256_cambi_test=C.sha256(f_test) if f_test else None,
                 passo1={"file": str(PASSO1), "sha256": C.sha256(PASSO1)},
                 codice={"cambi_esteso.py": C.sha256(__file__), "passo1_regola_cambio.py": C.sha256(SCRIPT_PASSO1)},
                 confronto_ufficiale=ufficiale,
                 riga_registro=riga_cambi_estesi(info_sig, f_test, ufficiale) if f_test else None,
                 durata_s=round(time.time() - t0, 1), scritto=C.ora())
    with open(out / "esito_cambi.json", "x") as h:
        json.dump(esito, h, indent=1, default=str)
    print(f"cambi: sviluppo rifatto {conf['sessioni_rifatte']} sessioni, campi diversi dal passo 1 "
          f"{conf['campi_diversi']}, non rifatte {conf['n_non_rifatte']}; run del test {len(test)}; "
          f"{'OK' if ok else 'DIVERSO'}", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
