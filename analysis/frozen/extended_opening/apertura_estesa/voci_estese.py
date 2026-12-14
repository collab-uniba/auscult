#!/usr/bin/env python3
"""La tabella delle diciotto voci dell'apertura estesa, scritta dalla LISTA (25/11/2026; lista v3 dalle 11:10).

Specifica: PIANO_TEST_ESTESO_20261124.md, sezioni 3.2, 5.2 e 8 (pacchetto 2); l'emendamento del 25/11 (E1: le voci di
Step e Broken Correlation si giudicano con e senza ribasamento; E2: la prima voce di ogni classe e' lo specialista
della classe); il secondo emendamento del 25/11 (E6: la lista e' la v3, ordinata con la media armonica dell'area sulle
macchine, LISTA_MIGLIORI_PER_AREA_20261125_v3.json).

Che cosa fa. Legge la LISTA (percorso e sha256 scritti QUI sotto, LISTA e SHA_LISTA: la v3), numera le voci da 1 a 18
nell'ordine della LISTA (Step, Broken Correlation, Slow Drift, sei per classe). Nessun numero di voce e nessun elenco
di voci e' scritto a mano in questo file: numeri, specialisti, passate e voci adattate vengono tutti dalla LISTA e
dagli elenchi della valle (dal secondo emendamento, che ha cambiato l'ordine).
Per ogni voce scrive: configurazione, regola, classe, modello, addestramento, dataset, macchine, passate (G2 e ufficiale
per le voci di Step e Broken Correlation, ufficiale per quelle dello Slow Drift), il giudizio adottato, le aree di
sviluppo della LISTA (per macchina, media armonica, macchina peggiore) e, per le voci di Step e Broken Correlation, le
aree di sviluppo senza ribasamento (area_due_bracci/area_primo_giro_<classe>.csv.gz, riferimento della prova E1), e le
«forme» in cui la voce puo' stare in un elenco del giudizio:
- forma «lista»: la configurazione della LISTA sui suoi dataset (ogni macchina da sola: L_238, L_pro, L_sim; tre
  macchine insieme: L_tre; TIAGo + TIAGo Pro: L_238_pro), cioe' l'unita' della classifica;
- forma «pool_L_tre», solo per le voci adattate sulla run (dieci con la v3): la stessa configurazione col suffisso
  @L_tre sul dataset L_tre (piano 4.2: ammessa nell'apertura solo se la prova di equivalenza del pacchetto 3 passa per
  quella voce).
Per ogni forma e dataset: l'elenco della valle (file e sha256), le voci dell'elenco per ripetizione, i file del lancio
con lo sha256 preso dagli ingressi del metro della valle (non ricalcolato qui), e quello che dice l'info di ogni file
(braccio, supervisionato, fold d'addestramento, chiave «rinumerato»).

Il controllo del piano 5.2: nessun file del lancio delle 18 voci ha info.braccio == "slow_drift" senza la chiave
«rinumerato» (e nessuno e' assottigliato). Se uno c'e' la tabella non si scrive e lo script esce 1.

La LISTA di comune_esteso.py (pacchetto 1) non si usa qui: se punta a un'altra lista lo script lo dice in un avviso;
col sigillo esteso il giudizio si ferma comunque se la lista del sigillo non e' quella di questa tabella.

Legge solo: la LISTA, gli elenchi e gli ingressi del metro della valle, la chiave «info» e i nomi delle chiavi dei file
di punteggi del lancio (solo run di sviluppo: gli ingressi della valle hanno 0 run fuori perimetro), i due file delle
aree del primo giro. Non legge manifest, folds.json, meta.json ne' telemetria. Non scrive sotto <CAMPAIGN_STORAGE>.

Uso:
  $V -I -B voci_estese.py --out voci_estese.json            (scrive la tabella; non riscrive un file che c'e')
  $V -I -B voci_estese.py --verifica voci_estese.json       (la rifa' in memoria e la confronta al byte: 0 se uguale)
Funzioni per gli altri script: leggi(f), voci_del_giro(tabella, giro), scelte(tabella, giro),
voci_di_una_riga(tabella, giro, configurazione, dataset), elenco_del_lancio(tabella, giro, solo_voci, forma) per le
prove coi file del lancio, riga_elenco(tabella, voce_n, dataset, ripetizione, file, forma) per l'elenco dell'apertura.
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

QUI = Path(__file__).resolve().parent
if str(QUI) not in sys.path:
    sys.path.insert(0, str(QUI))
import comune_esteso as C  # noqa: E402

PIANO = QUI.parent / "PIANO_TEST_ESTESO_20261124.md"
EMENDAMENTO = QUI.parent / "PIANO_TEST_ESTESO_EMENDAMENTO_20261125.md"
EMENDAMENTO_2 = QUI.parent / "PIANO_TEST_ESTESO_EMENDAMENTO_2_20261125.md"
# la lista fissata: la v3 del secondo emendamento (E6), col suo sha256
LISTA = QUI.parent / "LISTA_MIGLIORI_PER_AREA_20261125_v3.json"
SHA_LISTA = "42a2bd5b14a97c4dcc6044b4612a63a49c7b31ef77df898863946515431fbb1a"
AREA_PRIMO_GIRO = Path("<AUTHOR_WORKDIR>/RISULTATI_24_NOVEMBRE/area_due_bracci")
SCHEMA = "voci_estese/2"                       # 2: lista v3, media armonica, secondo emendamento
CLASSI = ("Step", "Broken Correlation", "Slow Drift")
VOCI_PER_CLASSE = 6                            # cinque con nomi piu' il migliore senza nomi (regola della lista)
CLASSI_DI_G2 = ("Step", "Broken Correlation")            # come TF/giudizio_test_finale.py:175
GIRI = ("G2", "ufficiale")
GIUDIZIO_DEL_GIRO = {"G2": "ribasato", "ufficiale": "non_ribasato"}      # emendamento E1
MACCHINE = ("<MACHINE_TIAGO>", "<MACHINE_TIAGO_PRO>", "<MACHINE_SIMULATION>")
# chiave dell'area nella LISTA e sigla dei file delle aree per ogni macchina
AREA_LISTA = {"<MACHINE_TIAGO>": "area_tiago", "<MACHINE_TIAGO_PRO>": "area_tiago_pro",
              "<MACHINE_SIMULATION>": "area_simulazione"}
SIGLA = {"<MACHINE_TIAGO>": "238", "<MACHINE_TIAGO_PRO>": "pro", "<MACHINE_SIMULATION>": "sim"}
DATASET_DI = {"ogni macchina da sola": ("L_238", "L_pro", "L_sim"), "tre macchine insieme": ("L_tre",),
              "TIAGo + TIAGo Pro": ("L_238_pro",)}
MACCHINE_DI = {"L_238": ("<MACHINE_TIAGO>",), "L_pro": ("<MACHINE_TIAGO_PRO>",), "L_sim": ("<MACHINE_SIMULATION>",),
               "L_238_pro": ("<MACHINE_TIAGO>", "<MACHINE_TIAGO_PRO>"), "L_tre": MACCHINE}
SUFFISSO_DI = {"ogni macchina da sola": "", "tre macchine insieme": "@L_tre", "TIAGo + TIAGo Pro": "@L_238_pro"}
PROCESSI = 8


def _json(f):
    return json.loads(Path(f).read_text())


def info_del_file(f):
    """Dal file di punteggi: la chiave «info» e i nomi delle chiavi (nessun punteggio letto)."""
    import numpy as np  # noqa: PLC0415
    with np.load(f, allow_pickle=False) as z:
        chiavi = sorted(z.files)
        info = json.loads(str(z["info"]))
    fa = info.get("fold_addestramento")
    return dict(braccio=info.get("braccio"), rinumerato="rinumerato" in chiavi, assottigliato="assottigliato" in chiavi,
                supervisionato=bool(info.get("supervisionato")), adattato_sulla_run=info.get("adattato_sulla_run"),
                fold_addestramento=(None if fa is None else [x if isinstance(x, int) else str(x) for x in fa]),
                dataset=Path(str(info.get("dataset"))).name, protocollo=info.get("protocollo"),
                modello=info.get("modello"), attribuzione=info.get("attribuzione"),
                con_nodi=("nodi" in chiavi and "punteggio_nodi" in chiavi),
                sha256_assegnazione=info.get("sha256_assegnazione"))


def _elenco(ds, cache):
    if ds not in cache:
        f_el = C.VALLE / f"elenco_{ds}.json"
        f_in = C.VALLE / "metro" / ds / "metro_lancio_ingressi.json"
        ing = _json(f_in)
        sha_el = C.sha256(f_el)
        if ing["elenco"]["sha256"] != sha_el:
            raise SystemExit(f"{f_el}: sha256 {sha_el}, gli ingressi del metro della valle dicono "
                             f"{ing['elenco']['sha256']}")
        if ing.get("prova") or ing.get("run_fuori_perimetro"):
            raise SystemExit(f"{f_in}: ingressi di prova o con run fuori perimetro: non sono quelli della valle")
        cache[ds] = dict(voci=_json(f_el), file_elenco=str(f_el), sha256_elenco=sha_el, file_ingressi=str(f_in),
                         sha256_ingressi=C.sha256(f_in), punteggi=ing["punteggi"],
                         sha256_assegnazione=(ing.get("assegnazione") or {}).get("sha256_contenuto"))
    return cache[ds]


def forma(nome, configurazione, dataset, cache, infos):
    """Una forma di una voce: per ogni dataset le voci dell'elenco della valle di quella configurazione."""
    out = dict(forma=nome, configurazione=configurazione, dataset=list(dataset), elenco_della_valle={})
    for ds in dataset:
        e = _elenco(ds, cache)
        voci = sorted((v for v in e["voci"] if v["configurazione"] == configurazione),
                      key=lambda v: int(v.get("ripetizione", 0)))
        if not voci:
            raise SystemExit(f"{configurazione}: nessuna voce in {e['file_elenco']}")
        rip = [int(v.get("ripetizione", 0)) for v in voci]
        if rip != list(range(len(rip))):
            raise SystemExit(f"{configurazione} su {ds}: ripetizioni {rip}, attese 0..n-1 senza doppi")
        righe = []
        for v in voci:
            file = []
            for f in v["file"]:
                sha = e["punteggi"].get(f)
                if sha is None:
                    raise SystemExit(f"{f} non e' fra i punteggi del metro della valle ({e['file_ingressi']})")
                file.append(dict(file=f, sha256_dagli_ingressi_della_valle=sha, info=infos[f]))
            righe.append(dict(ripetizione=int(v.get("ripetizione", 0)), modello=v.get("modello"),
                              adattato_sulla_run=bool(v.get("adattato_sulla_run", False)), ruolo=v.get("ruolo"),
                              fuga=bool(v.get("fuga", False)), n_file=len(file), file=file))
        out["elenco_della_valle"][ds] = dict(file=e["file_elenco"], sha256=e["sha256_elenco"],
                                            ingressi_del_metro=e["file_ingressi"],
                                            sha256_ingressi_del_metro=e["sha256_ingressi"],
                                            macchine=list(MACCHINE_DI[ds]), ripetizioni=len(righe), voci=righe)
    return out


def _file_delle_configurazioni(coppie, cache):
    """Tutti i file del lancio delle (configurazione, dataset) date, senza doppi."""
    out = []
    for conf, ds in coppie:
        for v in _elenco(ds, cache)["voci"]:
            if v["configurazione"] == conf:
                out += list(v["file"])
    return sorted(set(out))


def aree_primo_giro(classe, configurazione, regola, cache):
    """Emendamento E1: l'area di sviluppo senza ribasamento dell'unita', per macchina e sulla peggiore."""
    import pandas as pd  # noqa: PLC0415
    f = AREA_PRIMO_GIRO / f"area_primo_giro_{classe.replace(' ', '_')}.csv.gz"
    if f not in cache:
        cache[f] = (pd.read_csv(f), C.sha256(f))
    t, sha = cache[f]
    q = t[(t.configurazione.astype(str) == configurazione) & (t.regola.astype(str) == regola)]
    if len(q) != 1:
        raise SystemExit(f"{f}: {len(q)} righe per {configurazione}|{regola}, attesa una")
    r = q.iloc[0]

    def num(x):
        return None if x != x else float(x)
    return dict(per_macchina={m: num(r[f"area_{SIGLA[m]}"]) for m in MACCHINE},
                macchina_peggiore=num(r["area_macchina_peggiore"]), macchine_giudicate=int(r["macchine_giudicate"]),
                fonte=str(f), sha256_fonte=sha)


def costruisci(processi=PROCESSI, senza_file=False):
    """La tabella intera (dict). senza_file: non riapre i file di punteggi (le info restano vuote: solo per prove)."""
    sha_lista = C.sha256(LISTA)
    if sha_lista != SHA_LISTA:
        raise SystemExit(f"{LISTA}: sha256 {sha_lista}, la lista fissata e' {SHA_LISTA}")
    lista = _json(LISTA)
    if tuple(lista["classi"]) != CLASSI:
        raise SystemExit(f"la LISTA ha le classi {list(lista['classi'])}, attese {list(CLASSI)}")
    quante = {cl: len(lista["classi"][cl]["voci"]) for cl in CLASSI}
    if set(quante.values()) != {VOCI_PER_CLASSE}:
        raise SystemExit(f"la LISTA ha {quante} voci per classe, attese {VOCI_PER_CLASSE} per ognuna")
    grezze = [(cl, v) for cl in CLASSI for v in lista["classi"][cl]["voci"]]
    unita = [(cl, v["configurazione"], v["regola"]) for cl, v in grezze]
    if len(set(unita)) != len(unita):
        raise SystemExit("la LISTA ha la stessa unita' due volte nella stessa classe")
    cache, cache_aree = {}, {}
    # prima tutti i file, in parallelo (letture della sola chiave info)
    coppie = []
    for cl, v in grezze:
        ds_lista = DATASET_DI[v["addestramento"]]
        coppie += [(v["configurazione"], ds) for ds in ds_lista]
        if v["adattato_sulla_run_stesso_rilevatore_sotto_le_etichette"] and v["addestramento"] == "ogni macchina da sola":
            coppie.append((v["configurazione"] + "@L_tre", "L_tre"))
    tutti = _file_delle_configurazioni(coppie, cache)
    if senza_file:
        infos = {f: None for f in tutti}
    else:
        with ThreadPoolExecutor(max_workers=max(1, min(int(processi), PROCESSI))) as ex:
            infos = dict(zip(tutti, ex.map(info_del_file, tutti)))
    voci, primo_della_classe = [], {}
    for n, (cl, v) in enumerate(grezze, start=1):
        conf, regola, add = v["configurazione"], v["regola"], v["addestramento"]
        if add not in DATASET_DI:
            raise SystemExit(f"voce {n}: addestramento {add!r} sconosciuto")
        suff = "@" + conf.split("@", 1)[1] if "@" in conf else ""
        if suff != SUFFISSO_DI[add]:
            raise SystemExit(f"voce {n}: la configurazione {conf} non ha il suffisso dell'addestramento «{add}»")
        ds_lista = DATASET_DI[add]
        macchine = sorted({m for ds in ds_lista for m in MACCHINE_DI[ds]})
        area = {m: v[AREA_LISTA[m]] for m in MACCHINE}
        con_area = sorted(m for m in MACCHINE if area[m] is not None)
        if con_area != macchine or int(v["macchine_giudicate"]) != len(macchine):
            raise SystemExit(f"voce {n}: la LISTA da' l'area su {con_area}, i dataset di «{add}» coprono {macchine}")
        forme = [forma("lista", conf, ds_lista, cache, infos)]
        adattata_lista = bool(v["adattato_sulla_run_stesso_rilevatore_sotto_le_etichette"])
        if adattata_lista and add == "ogni macchina da sola":
            forme.append(forma("pool_L_tre", conf + "@L_tre", ("L_tre",), cache, infos))
            forme[-1]["condizione"] = ("piano 4.2: questa forma si usa nell'apertura solo se la prova di equivalenza "
                                       "fra pool e per macchina (pacchetto 3) passa al bit per questa voce")
        # che cosa dicono elenco e file, per la forma della lista
        righe = [r for ds in ds_lista for r in forme[0]["elenco_della_valle"][ds]["voci"]]
        adattata = {r["adattato_sulla_run"] for r in righe}
        if len(adattata) != 1:
            raise SystemExit(f"voce {n}: adattato_sulla_run diverso fra le voci dell'elenco della valle")
        adattata = adattata.pop()
        if adattata != adattata_lista:     # le due fonti devono concordare: l'elenco della valle e la LISTA
            raise SystemExit(f"voce {n}: adattata sulla run secondo l'elenco della valle {adattata}, secondo la LISTA "
                             f"{adattata_lista}")
        rip = {ds: forme[0]["elenco_della_valle"][ds]["ripetizioni"] for ds in ds_lista}
        if len(set(rip.values())) != 1:
            raise SystemExit(f"voce {n}: ripetizioni diverse fra i dataset {rip}")
        info_file = [x["info"] for r in righe for x in r["file"] if x["info"] is not None]
        sup = {i["supervisionato"] for i in info_file}
        if len(sup) > 1:
            raise SystemExit(f"voce {n}: file supervisionati e non nella stessa voce")
        supervisionato = sup.pop() if sup else None
        tipo = "adattata_sulla_run" if adattata else ("non verificato" if supervisionato is None else
                                                      "addestrata_supervisionata" if supervisionato
                                                      else "addestrata_senza_etichette")
        specialista = cl not in primo_della_classe
        primo_della_classe.setdefault(cl, n)
        passate = [g for g in GIRI if g == "ufficiale" or cl in CLASSI_DI_G2]
        voce = dict(voce_n=n, classe=cl, specialista_della_classe=specialista, modello=v["modello"],
                    senza_nomi=bool(v["senza_nomi"]), configurazione=conf, regola=regola, addestramento=add,
                    tipo=tipo, adattato_sulla_run=adattata, supervisionato=supervisionato,
                    ripetizioni=next(iter(rip.values())), dataset=list(ds_lista), macchine=macchine,
                    passate=passate, giudizio_per_passata={g: GIUDIZIO_DEL_GIRO[g] for g in passate},
                    giudizio_adottato=GIUDIZIO_DEL_GIRO["G2" if cl in CLASSI_DI_G2 else "ufficiale"],
                    area_sviluppo=dict(per_macchina=area, media_armonica=v["area_media_armonica"],
                                       macchina_peggiore=v["area_macchina_peggiore"],
                                       giudizio=GIUDIZIO_DEL_GIRO["G2" if cl in CLASSI_DI_G2 else "ufficiale"],
                                       fonte="LISTA"),
                    area_sviluppo_non_ribasato=(aree_primo_giro(cl, conf, regola, cache_aree)
                                                if cl in CLASSI_DI_G2 else None),
                    braccio_dei_file=sorted({str(i["braccio"]) for i in info_file}),
                    attribuzione_dei_file=sorted({str(i["attribuzione"]) for i in info_file}),
                    file_con_i_nodi=sorted({bool(i["con_nodi"]) for i in info_file}),
                    forme=forme)
        voci.append(voce)
    # il controllo del piano 5.2 su tutti i file (forma della lista e forma pool)
    slow_senza, assottigliati, protocolli = [], [], set()
    for f, i in sorted(infos.items()):
        if i is None:
            continue
        protocolli.add(str(i["protocollo"]))
        if i["braccio"] == "slow_drift" and not i["rinumerato"]:
            slow_senza.append(f)
        if i["assottigliato"]:
            assottigliati.append(f)
    controllo = dict(che_cosa="piano 5.2: nessun file del lancio delle 18 voci con info.braccio == slow_drift senza la "
                              "chiave «rinumerato»; nessun file assottigliato",
                     file_controllati=sum(1 for i in infos.values() if i is not None), file_elencati=len(infos),
                     braccio={b: sum(1 for i in infos.values() if i is not None and str(i["braccio"]) == b)
                              for b in sorted({str(i["braccio"]) for i in infos.values() if i is not None})},
                     file_slow_drift=sum(1 for i in infos.values() if i is not None and i["braccio"] == "slow_drift"),
                     slow_drift_senza_rinumerato=slow_senza, assottigliati=assottigliati,
                     protocolli=sorted(protocolli),
                     esito=("non verificato" if senza_file else "ok" if not slow_senza and not assottigliati
                            else "FERMO"))
    doc = dict(schema=SCHEMA,
               che_cosa="le diciotto voci dell'apertura estesa, dalla LISTA; scritta da voci_estese.py",
               lista=dict(file=str(LISTA), sha256=sha_lista, numero_che_ordina=(lista.get("regola") or {}).get("numero")),
               piano=dict(file=str(PIANO), sha256=C.sha256(PIANO)),
               emendamento=dict(file=str(EMENDAMENTO), sha256=C.sha256(EMENDAMENTO)),
               emendamento_2=dict(file=str(EMENDAMENTO_2), sha256=C.sha256(EMENDAMENTO_2)),
               adattate_sulla_run=[v["voce_n"] for v in voci if v["adattato_sulla_run"]],
               valle=str(C.VALLE),
               passate=dict(G2=[v["voce_n"] for v in voci if "G2" in v["passate"]],
                            ufficiale=[v["voce_n"] for v in voci if "ufficiale" in v["passate"]]),
               giudizio_del_giro=GIUDIZIO_DEL_GIRO, specialisti={cl: n for cl, n in primo_della_classe.items()},
               controllo_braccio=controllo, voci=voci)
    return doc


def testo(doc):
    return json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=False) + "\n"


# ---------------------------------------------------------------- lettura, per il giudizio e per il riassunto
def leggi(f, sha_lista=None):
    """La tabella, con lo schema, le voci e la LISTA controllati (sha_lista: quello atteso, predefinito SHA_LISTA di
    questo file, cioe' la lista v3)."""
    doc = _json(f)
    if doc.get("schema") != SCHEMA:
        raise SystemExit(f"{f}: schema {doc.get('schema')!r}, atteso {SCHEMA!r}")
    atteso = sha_lista or SHA_LISTA
    if (doc.get("lista") or {}).get("sha256") != atteso:
        raise SystemExit(f"{f}: scritta dalla lista {(doc.get('lista') or {}).get('sha256')}, la lista fissata e' {atteso}")
    voci = doc.get("voci") or []
    n_voci = len(CLASSI) * VOCI_PER_CLASSE
    if [v.get("voce_n") for v in voci] != list(range(1, n_voci + 1)):
        raise SystemExit(f"{f}: le voci non sono numerate da 1 a {n_voci}")
    if [v["classe"] for v in voci] != [cl for cl in CLASSI for _ in range(VOCI_PER_CLASSE)]:
        raise SystemExit(f"{f}: le voci non sono {VOCI_PER_CLASSE} per classe nell'ordine {list(CLASSI)}")
    if [n for cl in CLASSI for n in [(doc.get("specialisti") or {}).get(cl)]] != \
            [min(v["voce_n"] for v in voci if v["classe"] == cl) for cl in CLASSI]:
        raise SystemExit(f"{f}: gli specialisti non sono la prima voce di ogni classe")
    if (doc.get("controllo_braccio") or {}).get("esito") != "ok":
        raise SystemExit(f"{f}: il controllo del braccio dei file del lancio non e' «ok»")
    for v in voci:
        if v["passate"] != [g for g in GIRI if g == "ufficiale" or v["classe"] in CLASSI_DI_G2]:
            raise SystemExit(f"{f}: voce {v['voce_n']} con passate {v['passate']}")
    return doc


def voci_del_giro(tabella, giro):
    if giro not in GIRI:
        raise SystemExit(f"giro {giro!r} sconosciuto: {GIRI}")
    return [v for v in tabella["voci"] if giro in v["passate"]]


def voci_di_una_riga(tabella, giro, configurazione, dataset):
    """Le voci del giro che una riga dell'elenco serve: [(voce, forma)] per (configurazione, dataset). Una riga puo'
    servire piu' voci (E9_costo_max e C5_tcn_max_ins@L_tre una dello Step e una della Broken Correlation;
    B1_lgbm@L_tre, con la lista v3, tre voci con due regole)."""
    out = []
    for v in voci_del_giro(tabella, giro):
        for fo in v["forme"]:
            if fo["configurazione"] == configurazione and dataset in fo["dataset"]:
                out.append((v, fo))
    return out


def scelte(tabella, giro):
    """{configurazione: {regola: [voce_n, ...]}} per il giro, su tutte le forme ammesse: e' quello che in TF veniva
    dalla selezione fissata (TF/giudizio_test_finale.py:190-207)."""
    out = {}
    for v in voci_del_giro(tabella, giro):
        for fo in v["forme"]:
            out.setdefault(fo["configurazione"], {}).setdefault(v["regola"], [])
            if v["voce_n"] not in out[fo["configurazione"]][v["regola"]]:
                out[fo["configurazione"]][v["regola"]].append(v["voce_n"])
    return out


def elenco_del_lancio(tabella, giro, solo_voci=None, forma="lista"):
    """L'elenco del giudizio coi FILE DEL LANCIO (per le prove del piano 5.2: solo sviluppo): una riga per
    configurazione, dataset e ripetizione, come le voci dell'elenco della valle. Le righe non portano il protocollo:
    come nella valle lo dice l'info dei file. Una configurazione che serve due voci esce una volta sola."""
    righe, visti = [], set()
    for v in voci_del_giro(tabella, giro):
        if solo_voci is not None and v["voce_n"] not in solo_voci:
            continue
        fo = [x for x in v["forme"] if x["forma"] == forma]
        if not fo:
            raise SystemExit(f"voce {v['voce_n']}: nessuna forma «{forma}»")
        fo = fo[0]
        for ds in fo["dataset"]:
            for r in fo["elenco_della_valle"][ds]["voci"]:
                chiave = (fo["configurazione"], ds, r["ripetizione"])
                if chiave in visti:
                    continue
                visti.add(chiave)
                righe.append(dict(configurazione=fo["configurazione"], ripetizione=r["ripetizione"],
                                  modello=r["modello"], adattato_sulla_run=r["adattato_sulla_run"], ruolo=r["ruolo"],
                                  fuga=r["fuga"], file=[x["file"] for x in r["file"]]))
    return righe


def riga_elenco(tabella, voce_n, dataset, ripetizione, file, forma="lista"):
    """Una riga dell'elenco del giudizio per l'APERTURA (la usa il driver): la configurazione della forma scelta per la
    voce, coi file del test dati dal driver (per un'adattata o un'addestrata senza etichette il solo file del test; per
    una supervisionata il file addestrato su tutti i fold piu' i cinque «tutti meno t»). Modello, adattato_sulla_run,
    ruolo e fuga vengono dalla voce dell'elenco della valle di quel dataset e di quella ripetizione; il protocollo e'
    P0 (decisione D1). Si ferma se la forma, il dataset o la ripetizione non sono quelli della tabella."""
    v = [x for x in tabella["voci"] if x["voce_n"] == int(voce_n)]
    if not v:
        raise SystemExit(f"voce {voce_n}: non e' nella tabella")
    fo = [x for x in v[0]["forme"] if x["forma"] == forma]
    if not fo:
        raise SystemExit(f"voce {voce_n}: nessuna forma «{forma}» (ammesse {[x['forma'] for x in v[0]['forme']]})")
    fo = fo[0]
    if dataset not in fo["dataset"]:
        raise SystemExit(f"voce {voce_n}, forma {forma}: dataset {dataset!r} non fra {fo['dataset']}")
    r = [x for x in fo["elenco_della_valle"][dataset]["voci"] if x["ripetizione"] == int(ripetizione)]
    if not r:
        raise SystemExit(f"voce {voce_n} su {dataset}: ripetizione {ripetizione} non nell'elenco della valle")
    file = [str(f) for f in ([file] if isinstance(file, (str, Path)) else file)]
    if not file:
        raise SystemExit(f"voce {voce_n} su {dataset}: nessun file")
    return dict(configurazione=fo["configurazione"], ripetizione=int(ripetizione), modello=r[0]["modello"],
                adattato_sulla_run=r[0]["adattato_sulla_run"], ruolo=r[0]["ruolo"], fuga=r[0]["fuga"], protocollo="P0",
                file=file)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="scrive la tabella (il file non deve esistere)")
    g.add_argument("--verifica", help="rifa' la tabella in memoria e la confronta al byte con questo file")
    ap.add_argument("--processi", type=int, default=PROCESSI)
    a = ap.parse_args(argv)
    doc = costruisci(a.processi)
    if getattr(C, "SHA_LISTA", None) != SHA_LISTA:
        print(f"AVVISO: comune_esteso.py porta la lista {str(getattr(C, 'SHA_LISTA', None))[:12]}, questa tabella viene "
              f"dalla lista {SHA_LISTA[:12]} (secondo emendamento): finche' i due non concordano il sigillo esteso non "
              "passa il giudizio", file=sys.stderr, flush=True)
    c = doc["controllo_braccio"]
    print(f"voci {len(doc['voci'])}; file del lancio controllati {c['file_controllati']}; braccio {c['braccio']}; "
          f"slow_drift senza «rinumerato» {len(c['slow_drift_senza_rinumerato'])}; assottigliati "
          f"{len(c['assottigliati'])}; protocolli {c['protocolli']}", flush=True)
    if c["esito"] != "ok":
        print("FERMO: file dello Slow Drift senza «rinumerato» o assottigliati:",
              *(c["slow_drift_senza_rinumerato"] + c["assottigliati"]), sep="\n  ", file=sys.stderr)
        return 1
    t = testo(doc)
    if a.verifica:
        uguale = Path(a.verifica).read_text() == t
        print(f"{a.verifica}: {'uguale al byte alla tabella rifatta' if uguale else 'DIVERSA dalla tabella rifatta'} "
              f"(sha256 rifatta {hashlib.sha256(t.encode()).hexdigest()})", flush=True)
        return 0 if uguale else 1
    with open(a.out, "x") as h:
        h.write(t)
    print(f"scritto {a.out} (sha256 {C.sha256(a.out)})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
