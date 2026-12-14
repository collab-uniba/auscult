#!/usr/bin/env python3
"""Rete B (RB_max_ins) addestrata su tutto lo sviluppo: la fase che punteggia per l'apertura estesa (pacchetto 7 del
piano del test esteso; 25/11/2026). Lista di riferimento: la v3 (secondo emendamento del 25/11, E6), dove la Rete B e'
una voce sola, RB_max_ins per macchina (L_238, L_pro, L_sim); RB_max_ins@L_238_pro non e' piu' nella lista e si rifiuta.

Specifica: test_esteso/PIANO_TEST_ESTESO_20261124.md, sezioni 3.3 (Rete B), 4.3 (Rete B), 5.5 e pacchetto 7;
emendamento del 25/11 (E3: soglia dal pozzo fuori campione delle reti di piega; E4: rilievi 3, 4, 5, 6 e 9 della
rilettura indipendente). Strada: rete_b_tutto/LEGGIMI.md, sezione 6.

Interfaccia comune ai modelli addestrati:
  punteggia_rb.py --voce N --dataset DS --ripetizione R --run-elenco FILE --modo prova|sigillo --out NPZ --esito JSON
La voce N si legge da AE/voci_estese.json (tabella delle voci del pacchetto 2), che deve essere quella della lista v3
(sha256 della LISTA controllato): la sua configurazione deve essere una Rete B di cui ci sono i modelli, e il dataset uno
dei suoi. Nessun numero di voce e' scritto nel codice. Le run dell'elenco si punteggiano come «giudicate» con rete_tutto.pt dei semi 2R e 2R+1 (percorsi espliciti e sha256 da
modelli/modelli_rb.json, ricontrollati prima di torch.load): Rete() con load_state_dict, nodi_s per seme, media dei due
semi, finestra(S, r.idx)["max"] e odds (RB_max_ins), nodi_rete e attr_rete, scrittura con banco_misure.scrivi. Il file
--out e' il file del test: le righe del file di sviluppo (sviluppo_rb.py) al bit, piu' le righe delle run richieste;
l'info e' quella del file di sviluppo con in piu' modello_sha256, file_sviluppo_sha256, d3_escluse e la provenienza.

Modi.
  prova    nessun sigillo, SIGILLO_LANCIO assente: le run dell'elenco devono essere run di sviluppo del dataset; entrano
           dalla stessa strada delle run chiuse col gruppo --gruppo-prova (S o D) e le loro righe di sviluppo escono dal
           file di sviluppo e tornano dalla corsia (come --prova-estensione di TF). Con --rete piega (solo in prova) ogni
           run si punteggia con la rete di piega del suo fold (rete_<fold>.pt) invece di rete_tutto.pt: e' la prova T1
           contro i file s__ dell'addestramento, e il file finale deve tornare al bit col file di sviluppo.
  sigillo  SIGILLO_LANCIO (messa dal driver) e' il sigillo esteso: comune_esteso.verifica_sigillo_esteso e
           richiedi_estesa_in_corso; le run dell'elenco devono essere run S o D del dataset (comune_esteso.run_del_test)
           e nessuna puo' stare fra le run o le accensioni d'addestramento della rete (rilievo 3). NON ESEGUITO in
           questa fase del lavoro: nessuna run chiusa e' stata letta.

Run richieste che non si punteggiano (regola 7.12, come TF/corsie_test.py): un errore di dato su una run richiesta la fa
uscire col motivo (esito: run_non_punteggiate) e la corsia va avanti; ogni altro errore ferma (rc diverso da 0). In
prova i fallimenti si forzano con TEST_ESTESO_FORZA_FALLIMENTO (comune_esteso.fallimenti_forzati), rifiutata col sigillo.

Ambiente del processo (prima di importare il banco): BANCO_INSIEME=v1_lancio, BANCO_DATASETS, BANCO_ASSEGNAZIONE,
BANCO_DATASET, BANCO_FOLD=0,1,2,3,4 con l'interruttore BANCO_TUTTI_I_FOLD=1 messo da qui (rifiutato se ereditato),
BANCO_RIPETIZIONE, BANCO_RADICE e BANCO_USCITA in cartelle private, MLFLOW_LANCIO=0. Codice: banco_misure.py e
s_RB_rete_b.py della copia di rete_b_tutto (sha256 di RB/SHA256SUMS.txt controllati), i moduli dell'orchestratore dal
posto vivo come in TF. percorsi_banco._impronta e' sostituita da una funzione che non elenca P0/ (il glob dei meta.json di
P0 elencherebbe e leggerebbe quelli delle run chiuse) e da' l'md5 del vuoto, come sotto la guardia dell'addestramento:
la chiave della cache e il nome delle cartelle tornano quelli dell'addestramento, e cambia solo p0_meta_md5 nell'info.
La GPU e' quella di CUDA_VISIBLE_DEVICES (1, oppure 0 con GPU_0_CONCESSA=1), come per s_RB_rete_b.py.

Uso (prova):
  CUDA_VISIBLE_DEVICES=1 nice -n 10 $PY -I -B punteggia_rb.py --voce 8 --dataset L_pro --ripetizione 0 \
      --run-elenco elenco.txt --modo prova --out DIR/finale.npz --esito DIR/esito.json
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

QUI = Path(__file__).resolve().parent
TE = QUI.parent
RB = TE / "rete_b_tutto"
RB_ORC = RB / "ambiente" / "codice_rete_b_tutto" / "mnt" / "dati" / "campagna_20261017" / "orchestratore"
RB_BANCO = RB_ORC / "onde" / "screening_20261021" / "tabelle" / "classifica_20261022"
ORC_VIVO = Path("<CAMPAIGN_STORAGE>/campagna_20261017/orchestratore")
RADICE = Path("<CAMPAIGN_STORAGE>/campagna_20261017/datasets_lancio_20261104")
ASS = ORC_VIVO / "registro_fold_lancio.json"
PESI = RB / "pesi" / "cache_banco"
# le cartelle dei pesi per percorso esplicito (RB/LEGGIMI.md sezione 5; RB/PROBLEMI.md punto 4)
CARTELLE = {"L_238": "rete_b__039a3fee842d__fa0-1-2-3-4_2998776e",
            "L_pro": "rete_b__fd5ddc359c06__fa0-1-2-3-4_2998776e",
            "L_sim": "rete_b__442a48f7ee9d__fa0-1-2-3-4_2998776e",
            "L_238_pro": "rete_b__b91bf93acfc3__fa0-1-2-3-4_2998776e"}
# le configurazioni della Rete B di cui ci sono i modelli addestrati su tutto lo sviluppo, coi loro dataset; quale sia
# nella lista lo dicono la LISTA v3 e voci_estese.json (RB_max_ins@L_238_pro non c'e' piu': secondo emendamento, E6)
CONFIGURAZIONI = {"RB_max_ins": ("L_238", "L_pro", "L_sim"), "RB_max_ins@L_238_pro": ("L_238_pro",)}
LISTA_V3 = TE / "LISTA_MIGLIORI_PER_AREA_20261125_v3.json"
SHA_LISTA_V3 = "42a2bd5b14a97c4dcc6044b4612a63a49c7b31ef77df898863946515431fbb1a"
VOCI_ESTESE = QUI / "voci_estese.json"
MODELLO = "RB_max_ins"
FOLD_TUTTI = (0, 1, 2, 3, 4)
MODELLI_RB = QUI / "modelli" / "modelli_rb.json"
SVILUPPO = QUI / "modelli" / "rb" / "sviluppo"
CARTA = Path("<AUTHOR_WORKDIR>/ANALISI_NOTTE_20261125/07_modelli_addestrati/carta_identita_modelli.json")
SECCO = RB / "uscite" / "secco"
# il codice dell'addestramento (RB/SHA256SUMS.txt): si ricontrolla a ogni avvio (rilievi 6 e 9)
SHA_CODICE_RB = {"banco_misure.py": "648aed4781f00f2a88930ea19f38c9ebaf6471af37b560034a30a60d69a59eac",
                 "s_RB_rete_b.py": "1e07483c3eaff2548585d21bcea1e70d3e39cd0587171e6c1c713fa4702f8673"}
MD5_VUOTO = hashlib.md5(b"").hexdigest()
VIETATE_EREDITATE = ("PERIMETRO_PROVA", "APERTURE_TEST_FINALE", "REGISTRO_LANCIO", "PERIMETRO_ACCENSIONI",
                     "TEST_FINALE_FORZA_FALLIMENTO", "BANCO_TUTTI_I_FOLD", "RB_PASSI", "PROVA_CODICE",
                     "PROVA_GPU_FRAZIONE", "LANCIO_RIGENERA")
ENV_FORZA = "TEST_ESTESO_FORZA_FALLIMENTO"
REGOLA = ("piano del test esteso 3.3 e 4.3 (Rete B), emendamento E3 (D2: soglia dal pozzo fuori campione delle reti di "
          "piega) ed E4, secondo emendamento E6 (lista v3); strada di rete_b_tutto/LEGGIMI.md sezione 6")
NON_PUNTEGGIATE = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_byte(b):
    return hashlib.sha256(b).hexdigest()


def ora():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def semi_di(r):
    return (2 * r, 2 * r + 1)


def cartella_seme(ds, seme):
    return PESI / CARTELLE[ds] / f"seme{seme}"


def file_sviluppo(ds, r):
    return SVILUPPO / ds / f"r{r}" / f"{MODELLO}__{ds}__fa0-1-2-3-4__v1_lancio.npz"


def leggi_elenco(f):
    run = [x.strip() for x in Path(f).read_text().splitlines() if x.strip() and not x.strip().startswith("#")]
    if not run:
        raise SystemExit(f"{f}: elenco vuoto")
    if len(set(run)) != len(run):
        raise SystemExit(f"{f}: run ripetute nell'elenco")
    return run


# ---------------------------------------------------------------- ambiente e GPU
def controlla_gpu():
    """La scheda di CUDA_VISIBLE_DEVICES: 1, o 0 con GPU_0_CONCESSA=1 (come s_RB_rete_b.py); nessun processo di calcolo
    di un altro utente sulla scheda (nvidia-smi). Ritorna lo stato letto, che va nell'esito."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (cvd == "1" or (cvd == "0" and os.environ.get("GPU_0_CONCESSA") == "1")):
        raise SystemExit("serve CUDA_VISIBLE_DEVICES=1 (o 0 con GPU_0_CONCESSA=1), come per s_RB_rete_b.py")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    bus = {i.strip(): b.strip() for i, b in (x.split(",") for x in gpu.strip().splitlines())}
    app = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    io_ = os.environ.get("USER") or subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip()
    sulla = []
    for x in app.strip().splitlines():
        b, pid, mem = [y.strip() for y in x.split(",")]
        if b != bus.get(cvd):
            continue
        u = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
        sulla.append(dict(pid=int(pid), utente=u, memoria=mem))
        if u and u != io_:
            raise SystemExit(f"scheda {cvd}: processo di calcolo {pid} dell'utente {u}: non si usa")
    return dict(scheda=cvd, bus=bus.get(cvd), processi_prima=sulla)


def prepara_ambiente(ds, r, modo, tmp, uscita):
    """Le variabili del processo, prima di importare il banco (che le legge all'import)."""
    for v in VIETATE_EREDITATE:
        if os.environ.get(v):
            raise SystemExit(f"{v} impostata nell'ambiente: vietata (la mette, se serve, questo modulo)")
    if os.environ.get("MLFLOW_LANCIO") not in (None, "", "0"):
        raise SystemExit("MLFLOW_LANCIO diversa da 0: niente MLflow nell'apertura estesa")
    if modo == "prova" and os.environ.get("SIGILLO_LANCIO"):
        raise SystemExit("in prova SIGILLO_LANCIO non deve essere impostata: nessuna run chiusa si apre in prova")
    if modo == "sigillo" and os.environ.get(ENV_FORZA):
        raise SystemExit(f"{ENV_FORZA} vale solo in prova")
    for v in list(os.environ):
        if v.startswith("BANCO_") or v in ("LANCIO_PROTOCOLLO", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.pop(v)
    os.environ.update(BANCO_INSIEME="v1_lancio", BANCO_DATASETS=str(RADICE), BANCO_ASSEGNAZIONE=str(ASS),
                      BANCO_DATASET=ds, BANCO_FOLD=",".join(map(str, FOLD_TUTTI)), BANCO_TUTTI_I_FOLD="1",
                      BANCO_RIPETIZIONE=str(r), BANCO_RADICE=str(tmp / "radice"), BANCO_USCITA=str(uscita),
                      MLFLOW_LANCIO="0", OMP_NUM_THREADS="2", TMPDIR=str(tmp), PYTHONUNBUFFERED="1")


def _impronta_senza_p0(radice, ds, proto="P0"):
    """Come percorsi_banco._impronta, senza elencare <ds>/<proto>/ ne' leggere i meta.json: (radice risolta, md5 del
    manifest, md5 del vuoto). E' l'impronta che la guardia di rete_b_tutto faceva dare all'addestramento (RB/PROBLEMI.md
    punto 4), quindi la chiave della cache e il nome delle cartelle della Rete B tornano quelli dell'addestramento."""
    import percorsi_banco as PB  # noqa: PLC0415
    if proto != "P0":
        raise SystemExit("punteggia_rb: solo P0")
    rad = str(Path(radice).resolve())
    man = Path(rad) / ds / "manifest.json"
    if not man.exists():
        raise SystemExit(f"FERMO: {man} non esiste, la cache del banco non ha una chiave")
    return rad, PB.md5_file(man), MD5_VUOTO


def importa_banco(con_gpu=True):
    """banco_misure e s_RB_rete_b dalla copia di rete_b_tutto, con gli sha256 dell'addestramento; senza GPU (solo per
    sviluppo_rb.py) la chiamata a torch.cuda.set_per_process_memory_fraction dell'import diventa vuota: nessuna rete
    gira in quel processo. Ritorna (B, PB, I, S)."""
    for n, s in SHA_CODICE_RB.items():
        if sha256(RB_BANCO / n) != s:
            raise SystemExit(f"{RB_BANCO / n}: sha256 diverso da quello dell'addestramento (RB/SHA256SUMS.txt)")
    sys.argv[0] = str(RB_BANCO / "s_RB_rete_b.py")       # md5_script: lo script dell'addestramento
    sys.path.insert(0, str(RB_BANCO))
    import banco_misure as B  # noqa: PLC0415
    import percorsi_banco as PB  # noqa: PLC0415
    import i_varianti_ingresso as I  # noqa: PLC0415
    if Path(B.__file__).resolve() != (RB_BANCO / "banco_misure.py").resolve():
        raise SystemExit(f"banco_misure importato da {B.__file__}, atteso dalla copia di rete_b_tutto")
    PB._impronta = _impronta_senza_p0
    import torch  # noqa: PLC0415
    vera = torch.cuda.set_per_process_memory_fraction
    if not con_gpu:
        torch.cuda.set_per_process_memory_fraction = lambda *a, **k: None
    try:
        import s_RB_rete_b as S  # noqa: PLC0415
    finally:
        torch.cuda.set_per_process_memory_fraction = vera
    if Path(S.__file__).resolve() != (RB_BANCO / "s_RB_rete_b.py").resolve():
        raise SystemExit(f"s_RB_rete_b importato da {S.__file__}, atteso dalla copia di rete_b_tutto")
    if tuple(B.FOLD or ()) != FOLD_TUTTI or S.N_PIEGHE != 5:
        raise SystemExit(f"fold attivi {B.FOLD}, pieghe {S.N_PIEGHE}: attesi tutti e cinque")
    if S.SCRATCH.name != CARTELLE[B.DATASET[0]]:
        raise SystemExit(f"la chiave calcolata della cartella dei pesi e' {S.SCRATCH.name}, quella dell'addestramento "
                         f"{CARTELLE[B.DATASET[0]]}: dataset o impronta diversi")
    return B, PB, I, S


def moduli_caricati():
    """sha256 dei moduli caricati dal codice del lancio (posto vivo o copie), per l'esito."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        f = str(Path(f).resolve())
        if f.startswith(("<CAMPAIGN_STORAGE>/", str(RB / "ambiente"), "<AUTHOR_WORKDIR>/PROVA_COLONNE_20261110",
                         "<AUTHOR_WORKDIR>/DOPO_LANCIO_20261117/test_finale", str(QUI))) and f.endswith(".py"):
            out[f] = sha256(f)
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- voce, modelli e carta d'identita'
def _lista_di(x):
    """Un campo di voci_estese.json che e' una lista, scritto come lista o come testo di una lista."""
    import ast  # noqa: PLC0415
    return list(ast.literal_eval(x)) if isinstance(x, str) else list(x)


def configurazioni_della_lista_v3():
    """Le configurazioni scelte nella LISTA v3 (classi -> voci -> configurazione), sha256 controllato."""
    if sha256(LISTA_V3) != SHA_LISTA_V3:
        raise SystemExit(f"{LISTA_V3}: sha256 diverso da quello della lista fissata (secondo emendamento)")
    d = json.loads(LISTA_V3.read_text())
    return {v["configurazione"] for c in d["classi"].values() for v in c["voci"]}


def voce_della_lista(n, f_voci, ds):
    """La voce n della tabella delle voci (pacchetto 2): tabella della lista v3, una sola voce n, modello RB_max_ins,
    configurazione fra quelle di cui ci sono i modelli e nella LISTA v3, dataset fra i suoi. Ritorna (voce, sha256 del
    file delle voci)."""
    doc = json.loads(Path(f_voci).read_text())
    lista = doc.get("lista") or {}
    if lista.get("sha256") != SHA_LISTA_V3:
        raise SystemExit(f"{f_voci}: tabella delle voci della lista {str(lista.get('sha256'))[:16]}, non della v3 "
                         f"({SHA_LISTA_V3[:16]})")
    cand = [v for v in doc["voci"] if str(v.get("voce_n")) == str(n)]
    if len(cand) != 1:
        raise SystemExit(f"{f_voci}: {len(cand)} voci numero {n}")
    v = cand[0]
    conf = v.get("configurazione")
    if v.get("modello") != MODELLO or conf not in CONFIGURAZIONI:
        raise SystemExit(f"voce {n}: {v.get('modello')} {conf}, non una Rete B di cui ci sono i modelli")
    if conf not in configurazioni_della_lista_v3():
        raise SystemExit(f"voce {n}: {conf} non e' nella LISTA v3")
    dss = _lista_di(v.get("dataset"))
    if ds not in dss or not set(dss) <= set(CONFIGURAZIONI[conf]):
        raise SystemExit(f"voce {n} ({conf}): dataset {ds} non fra i suoi {dss}")
    return dict(voce_n=n, configurazione=conf, regola=v.get("regola"), classe=v.get("classe"), dataset=dss), \
        sha256(f_voci)


def voce_modelli(conf, ds, r):
    """La voce di modelli_rb.json per (configurazione, dataset, ripetizione), con i controlli dei rilievi 4 e 5 e il
    rifiuto dei modelli che la lista v3 non usa."""
    doc = json.loads(MODELLI_RB.read_text())
    if (doc.get("lista") or {}).get("sha256") != SHA_LISTA_V3:
        raise SystemExit("modelli_rb.json non e' scritto sulla lista v3")
    cand = [v for v in doc["voci"] if v["configurazione"] == conf and v["dataset"] == ds and int(v["ripetizione"]) == r]
    if len(cand) != 1:
        raise SystemExit(f"modelli_rb.json: {len(cand)} voci per {conf}, {ds}, ripetizione {r}")
    v = cand[0]
    if not v.get("nella_lista_v3"):
        raise SystemExit(f"modelli_rb.json: {conf} su {ds} e' segnato «non usato dalla lista v3»")
    if tuple(int(s) for s in v["semi"]) != semi_di(r):
        raise SystemExit(f"modelli_rb.json: semi {v['semi']} per la ripetizione {r}, attesi {semi_di(r)}")
    if list(v["fold_addestramento"]) != list(FOLD_TUTTI):
        raise SystemExit("modelli_rb.json: fold d'addestramento non sono tutti e cinque")
    return v, sha256(MODELLI_RB)


def carta_rb():
    """{percorso assoluto: sha256} delle reti della Rete B nella carta d'identita' della notte del 25/11."""
    out = {}
    for x in json.loads(CARTA.read_text()):
        if x.get("famiglia") == "RB":
            out[str(TE / x["file"])] = x["sha256"]
    return out


def leggi_pesi(f, sha_atteso, carta):
    """I byte del file di pesi, controllati con lo sha256 di modelli_rb.json e della carta d'identita' (gli stessi
    byte vanno a torch.load: nessuna finestra fra controllo e lettura)."""
    b = Path(f).read_bytes()
    s = sha256_byte(b)
    if s != sha_atteso:
        raise SystemExit(f"{f}: sha256 {s[:16]} diverso da quello di modelli_rb.json {sha_atteso[:16]}")
    if carta.get(str(f)) != s:
        raise SystemExit(f"{f}: sha256 diverso da quello della carta d'identita' ({CARTA})")
    return b, s


def run_d_addestramento(ds):
    """Run e accensioni del pozzo d'addestramento della rete (corsa a secco completa, RB/uscite/secco), controllate coi
    file s__ della cartella dei pesi."""
    d = json.loads((SECCO / f"completa_{ds}_fa0-1-2-3-4.json").read_text())["dataset"][ds]
    run = {x["run"]: x for x in d["pozzo"]}
    for seme in range(8):
        nomi = {f.name[len(f"s__{ds}__"):-4] for f in cartella_seme(ds, seme).glob(f"s__{ds}__*.npz")}
        if nomi != set(run):
            raise SystemExit(f"{cartella_seme(ds, seme)}: le run dei file s__ non sono quelle della corsa a secco")
    return run, {x["accensione"] for x in run.values()}


# ---------------------------------------------------------------- unione col file di sviluppo
def unisci_con_sviluppo(f_svil, f_corsia, run_test, f_out, info_in_piu, togli_dal_sviluppo=()):
    """Copia di comune_test.unisci_col_lancio (TF) col file di sviluppo al posto di quello del lancio: tutte le righe
    del file di sviluppo, al bit (tolte in prova quelle delle run richieste), piu' le righe delle run richieste dal file
    della corsia; i nodi del file di sviluppo nello stesso ordine, piu' i nodi nuovi ordinati; celle mancanti NaN.
    Diverso da TF: l'info e' quella del file di sviluppo (che descrive il modello e le righe di sviluppo), con
    run_giudicate, run_pozzo e fold_accensioni aggiornate e le chiavi in piu' di info_in_piu."""
    import comune_esteso as C  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    L, T = C.carica_npz(f_svil), C.carica_npz(f_corsia)
    run_test = set(run_test)
    if togli_dal_sviluppo:
        L = C._senza_run(L, togli_dal_sviluppo)
    if run_test & set(L["run"].astype(str)):
        raise SystemExit("unisci_con_sviluppo: run richieste gia' nel file di sviluppo")
    mT = np.isin(T["run"].astype(str), sorted(run_test))
    if set(T["run"].astype(str)[mT]) != run_test:
        raise SystemExit(f"unisci_con_sviluppo: run richieste assenti dal file della corsia "
                         f"{sorted(run_test - set(T['run'].astype(str)[mT]))[:4]}")
    nL = [str(x) for x in L["nodi"]]
    nT = [str(x) for x in T["nodi"]]
    nuovi = sorted(set(nT) - set(nL))
    nodi = nL + nuovi
    out = dict(run=np.concatenate([L["run"].astype(str), T["run"].astype(str)[mT]]),
               ruolo=np.concatenate([L["ruolo"].astype(str), T["ruolo"].astype(str)[mT]]),
               window_id=np.concatenate([L["window_id"].astype(np.int64), T["window_id"].astype(np.int64)[mT]]),
               punteggio=np.concatenate([L["punteggio"].astype(np.float64), T["punteggio"].astype(np.float64)[mT]]))
    PL = L["punteggio_nodi"].astype(np.float32)
    P = np.full((len(out["run"]), len(nodi)), np.nan, np.float32)
    P[:len(PL), :len(nL)] = PL
    P[len(PL):, [nodi.index(n) for n in nT]] = T["punteggio_nodi"][mT].astype(np.float32)
    out["nodi"] = np.array(nodi, dtype=str)
    out["punteggio_nodi"] = P
    import metro_lancio as ML  # noqa: PLC0415
    if ML.identita_modello(L["info"]) != ML.identita_modello(T["info"]):
        raise SystemExit("unisci_con_sviluppo: identita' del modello diversa fra file di sviluppo e corsia")
    info = dict(L["info"])
    tolte = set(togli_dal_sviluppo)
    info["run_pozzo"] = [x for x in info.get("run_pozzo", []) if x not in tolte]
    info["run_giudicate"] = sorted(set(info.get("run_giudicate", [])) | run_test)
    info["fold_accensioni"] = {**info.get("fold_accensioni", {}), **T["info"].get("fold_accensioni", {})}
    info["unione_con_sviluppo"] = dict(file_sviluppo=str(f_svil), sha256_sviluppo=C.sha256(f_svil),
                                       file_corsia=str(f_corsia), sha256_corsia=C.sha256(f_corsia),
                                       run_richieste=sorted(run_test), righe_richieste=int(mT.sum()),
                                       righe_del_sviluppo=int(len(L["run"])), run_tolte_dal_sviluppo=sorted(tolte),
                                       nodi_nuovi=len(nuovi),
                                       info_corsia={k: T["info"].get(k) for k in (
                                           "md5_banco_misure", "md5_script", "md5_codice", "md5_dataset",
                                           "registro_lancio_sha256", "attribuzione_controllo", "chiave_cache",
                                           "p0_meta_md5", "seme", "ripetizione", "fold_giudicati")})
    info.update(info_in_piu)
    with open(f_out, "xb") as h:
        np.savez_compressed(h, info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)), **out)
    return Path(f_out)


def confronta_righe(f_a, f_b, run=None, ignora_ruolo=False):
    """Righe (run, window_id) di due file: punteggio e punteggio_nodi (per nome di nodo) al bit; sulle sole run date
    se run non e' None. Ritorna i conti e lo scarto massimo (assoluto e relativo) dove non sono uguali."""
    import comune_esteso as C  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    A, Bf = C.carica_npz(f_a), C.carica_npz(f_b)

    def chiavi(D):
        k = list(zip(D["run"].astype(str), D["window_id"].astype(int)))
        return k if ignora_ruolo else [(r, w, u) for (r, w), u in zip(k, D["ruolo"].astype(str))]
    kA, kB = chiavi(A), chiavi(Bf)
    if run is not None:
        sel = set(run)
        iA = [i for i, k in enumerate(kA) if k[0] in sel]
        iB = [i for i, k in enumerate(kB) if k[0] in sel]
    else:
        iA, iB = list(range(len(kA))), list(range(len(kB)))
    pos = {kB[i]: i for i in iB}
    manca = [kA[i] for i in iA if kA[i] not in pos]
    out = dict(righe_a=len(iA), righe_b=len(iB), chiavi_mancanti=len(manca),
               chiavi_in_piu=len(set(kB[i] for i in iB) - set(kA[i] for i in iA)))
    if manca:
        out["ok_al_bit"] = False
        return out
    ia = np.array(iA, int)
    ib = np.array([pos[kA[i]] for i in iA], int)
    a, b = A["punteggio"][ia].astype(np.float64), Bf["punteggio"][ib].astype(np.float64)
    u = C._uguali(a, b)
    fin = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a - b)[fin]
    out.update(punteggi_diversi=int((~u).sum()), scarto_assoluto_massimo=float(d.max()) if d.size else 0.0,
               scarto_relativo_massimo=float((d / np.maximum(np.abs(a[fin]), 1e-300)).max()) if d.size else 0.0)
    nA, nB = [str(x) for x in A["nodi"]], [str(x) for x in Bf["nodi"]]
    cB = {n: j for j, n in enumerate(nB)}
    usati_a = np.isfinite(A["punteggio_nodi"][ia]).any(axis=0)
    mancano_nodi = [n for j, n in enumerate(nA) if usati_a[j] and n not in cB]
    out["nodi_mancanti"] = len(mancano_nodi)
    celle = 0
    sc = 0.0
    if not mancano_nodi:
        ja = [j for j, n in enumerate(nA) if n in cB]
        PA = A["punteggio_nodi"][ia][:, ja]
        PB_ = Bf["punteggio_nodi"][ib][:, [cB[nA[j]] for j in ja]]
        uu = C._uguali(PA, PB_)
        celle = int((~uu).sum())
        f2 = np.isfinite(PA) & np.isfinite(PB_)
        sc = float(np.abs(PA[f2].astype(np.float64) - PB_[f2].astype(np.float64)).max()) if f2.any() else 0.0
        resto_b = [j for n, j in cB.items() if n not in set(nA)]
        out["celle_di_nodi_solo_in_b_finite"] = int(np.isfinite(Bf["punteggio_nodi"][ib][:, resto_b]).sum()) \
            if resto_b else 0
    out.update(celle_di_nodo_diverse=celle, scarto_nodo_assoluto_massimo=sc)
    out["ok_al_bit"] = bool(out["chiavi_mancanti"] == 0 and out["chiavi_in_piu"] == 0 and out["punteggi_diversi"] == 0
                            and out["nodi_mancanti"] == 0 and celle == 0
                            and out.get("celle_di_nodi_solo_in_b_finite", 0) == 0)
    return out


# ---------------------------------------------------------------- la corsia
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--voce", type=int, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ripetizione", type=int, required=True, choices=(0, 1, 2, 3))
    ap.add_argument("--run-elenco", required=True)
    ap.add_argument("--modo", required=True, choices=("prova", "sigillo"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--esito", required=True)
    ap.add_argument("--gruppo-prova", default="S", choices=("S", "D"), help="solo in prova")
    ap.add_argument("--rete", default="tutto", choices=("tutto", "piega"), help="piega: solo in prova (T1)")
    ap.add_argument("--voci", default=str(VOCI_ESTESE), help="solo in prova: un'altra tabella delle voci")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.modo == "sigillo" and a.rete != "tutto":
        raise SystemExit("--rete piega vale solo in prova")
    if a.modo == "sigillo" and Path(a.voci).resolve() != VOCI_ESTESE.resolve():
        raise SystemExit("--voci vale solo in prova: col sigillo la tabella e' AE/voci_estese.json")
    a.voce_lista, a.sha_voci = voce_della_lista(a.voce, a.voci, a.dataset)
    a.conf = a.voce_lista["configurazione"]
    out, esito_f = Path(a.out).resolve(), Path(a.esito).resolve()
    lavoro = out.parent / f"{out.stem}__lavoro"
    for p in (out, esito_f, lavoro):          # rilievo 5: prima di toccare qualunque cosa
        if p.exists():
            raise SystemExit(f"{p} esiste gia': non si riscrive")
    run_rich = leggi_elenco(a.run_elenco)
    import hashlib as _h  # noqa: PLC0415
    tmp = QUI / "tmp_rb" / f"{_h.sha256(str(out).encode()).hexdigest()[:12]}_{os.getpid()}"
    prepara_ambiente(a.dataset, a.ripetizione, a.modo, tmp, lavoro / "npz")
    gpu = controlla_gpu()
    out.parent.mkdir(parents=True, exist_ok=True)
    lavoro.mkdir(parents=False)
    tmp.mkdir(parents=True)
    try:
        return _corsia(a, out, esito_f, lavoro, run_rich, gpu, t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)       # la cache privata (anche dati delle run richieste) non resta


def _corsia(a, out, esito_f, lavoro, run_rich, gpu, t0):
    sys.path.insert(0, str(QUI))
    import comune_esteso as C  # noqa: PLC0415
    controlli = {}
    # 1. sigillo e apertura estesa in corso (solo col sigillo; NON ESEGUITO in questa fase)
    info_sig = None
    if a.modo == "sigillo":
        f_sig = os.environ.get("SIGILLO_LANCIO")
        if not f_sig:
            raise SystemExit("col sigillo SIGILLO_LANCIO (il sigillo esteso, messo dal driver) e' obbligatoria")
        info_sig = C.verifica_sigillo_esteso(f_sig, controlla_file=False)
        C.richiedi_estesa_in_corso(info_sig)
        controlli["sigillo_esteso"] = info_sig["sha256_sigillo"]
    # 2. modelli: voce di modelli_rb.json, pesi e file di sviluppo con gli sha256, carta d'identita' (rilievi 4 e 5)
    voce, sha_modelli = voce_modelli(a.conf, a.dataset, a.ripetizione)
    carta = carta_rb()
    f_svil = Path(voce["file_sviluppo"]["percorso"])
    if f_svil.resolve() != file_sviluppo(a.dataset, a.ripetizione).resolve() or sha256(f_svil) != \
            voce["file_sviluppo"]["sha256"]:
        raise SystemExit(f"file di sviluppo {f_svil}: percorso o sha256 diversi da modelli_rb.json")
    run_add, acc_add = run_d_addestramento(a.dataset)
    controlli.update(voce_della_lista=a.voce_lista, voci_estese_sha256=a.sha_voci, modelli_rb_sha256=sha_modelli, file_sviluppo_sha256=voce["file_sviluppo"]["sha256"],
                     run_d_addestramento=len(run_add), accensioni_d_addestramento=len(acc_add))
    # 3. il banco (import dopo l'ambiente)
    B, PB, I, S = importa_banco(con_gpu=True)
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    ds = a.dataset
    # 4. le run richieste: chi sono e da quale strada entrano
    if a.modo == "sigillo":
        tenute_test, _fuori = C.run_del_test(C.cartella_dataset(ds), "P0")
        estranee = sorted(set(run_rich) - set(tenute_test))
        if estranee:
            raise SystemExit(f"{len(estranee)} run dell'elenco non sono run S o D di {ds}")
        extra = {r: tenute_test[r] for r in run_rich}
        dentro = sorted(set(run_rich) & set(run_add))
        acc_dentro = sorted({v[0] for v in extra.values()} & acc_add)
        if dentro or acc_dentro:                            # rilievo 3
            raise SystemExit(f"{len(dentro)} run e {len(acc_dentro)} accensioni dell'elenco stanno nell'addestramento")
    else:
        tenute_dev, _ = B.run_del_lancio(ds)
        estranee = sorted(set(run_rich) - set(tenute_dev))
        if estranee:
            raise SystemExit(f"in prova si punteggiano solo run di sviluppo di {ds}: {estranee[:3]}")
        extra = {r: (tenute_dev[r][0], tenute_dev[r][1], a.gruppo_prova) for r in run_rich}
        fold_di = {r: tenute_dev[r][2] for r in run_rich}
        controlli["prova_run_in_addestramento_di_rete_tutto"] = len(set(run_rich) & set(run_add))
    tutte_extra = dict(extra)
    forz = C.fallimenti_forzati(a.conf, "P0", ds) if a.modo == "prova" else {}

    def run_del_lancio_rb(d):
        if d != ds:
            raise SystemExit(f"run_del_lancio chiesta per {d}, la corsia e' su {ds}")
        return dict(sorted(extra.items())), {}

    B.run_del_lancio = run_del_lancio_rb
    vera_matrici = I.matrici
    stato = {"run": None}

    def matrici_seguite(d, run, allow):
        stato["run"] = run
        if run in forz:
            C.solleva_forzato(forz[run])
        return vera_matrici(d, run, allow)

    I.matrici = matrici_seguite
    for _t in range(len(extra) + 1):                   # lettura: una run richiesta che fallisce per dato esce
        try:
            dati = B.carica(ds)
            break
        except Exception as e:                          # noqa: BLE001
            r = stato["run"]
            if r not in extra or not C.e_errore_di_dato(e):
                raise
            NON_PUNTEGGIATE[r] = f"lettura: {type(e).__name__}: {e}"[:300]
            extra.pop(r)
            B._IN_MEMORIA.clear()
    else:
        raise SystemExit("troppe run richieste non lette")
    if set(dati) != set(extra) or any(d.ruolo != "giudicata" for d in dati.values()):
        raise SystemExit("le run caricate non sono esattamente quelle richieste, tutte giudicate")
    # 5. le reti: rete_tutto.pt dei due semi (o, in prova con --rete piega, la rete di piega del fold della run)
    semi = semi_di(a.ripetizione)
    pesi = {}
    for seme in semi:
        for nome in (["tutto"] if a.rete == "tutto" else [str(f) for f in sorted(set(fold_di.values()))]):
            f = cartella_seme(ds, seme) / f"rete_{nome}.pt"
            if str(f) != voce["pesi"][str(seme)][f"rete_{nome}"]["percorso"]:
                raise SystemExit(f"{f}: percorso diverso da modelli_rb.json")
            b, s = leggi_pesi(f, voce["pesi"][str(seme)][f"rete_{nome}"]["sha256"], carta)
            m = S.Rete().to(S.DEV)
            m.load_state_dict(torch.load(io.BytesIO(b), map_location=S.DEV, weights_only=True))
            m.eval()
            pesi[(seme, nome)] = (m, str(f), s)
    # 6. il punteggio, come fase_scrivi (s_RB_rete_b.py:1015-1062) per il gruppo «ins» dei due semi
    P, N, per_seme = {}, {}, {}
    for n in sorted(dati):
        r = dati[n]
        try:
            nome = "tutto" if a.rete == "tutto" else str(fold_di[n])
            X = []
            for seme in semi:
                Sm, Sio, nodi = S.nodi_s(pesi[(seme, nome)][0], r)
                X.append({"S": Sm, "Sio": Sio, "nodi": np.array(nodi)})
            if any(list(x["nodi"]) != list(X[0]["nodi"]) for x in X):
                raise ValueError(f"{n}: nodi diversi fra i semi")
            Sm = np.mean([x["S"] for x in X], axis=0)
            fw = S.finestra(Sm, r.idx)
            P[n] = S.odds(fw["max"])
            N[n] = B.nodi_rete(Sm, r.idx, X[0]["nodi"])
            per_seme[n] = X
        except Exception as e:                          # noqa: BLE001
            if n not in extra or not C.e_errore_di_dato(e):
                raise
            NON_PUNTEGGIATE[n] = f"modello: {type(e).__name__}: {e}"[:300]
            extra.pop(n)
            del dati[n]
    if not P:
        raise SystemExit("nessuna run richiesta punteggiata")
    mn = f"{S.NOME}_max_ins"
    f_corsia = B.scrivi(mn, ds, P, scalare=f"{mn}: Rete B, misure_20261024/RB.md", pozzo_in_campione=False,
                        semi_rete=str(list(semi)), seme="ins:" + ",".join(map(str, semi)),
                        pozzo_fuori_campione=("5 pieghe per accensione (reti di piega su quattro fold); giudicate "
                                              "dalla rete su tutto il pozzo (rete_tutto.pt)"),
                        **S.info_senza_nodo(ds, dati), **B.attr_rete(N, "max", S.COME_NODO))
    f_corsia = Path(f_corsia)
    # 7. in prova con --rete piega: le matrici per seme contro i file s__ dell'addestramento (T1)
    t1 = None
    if a.rete == "piega":
        t1 = {}
        for n, X in per_seme.items():
            for seme, x in zip(semi, X):
                z = np.load(cartella_seme(ds, seme) / f"s__{ds}__{n}.npz")
                stesse = {k: x[k].shape == z[k].shape and x[k].dtype == z[k].dtype for k in ("S", "Sio")}
                t1[f"{n}|seme{seme}"] = dict(
                    forma=list(x["S"].shape), dtype=str(x["S"].dtype),
                    S_al_bit=bool(stesse["S"] and C._uguali(x["S"], z["S"]).all()),
                    Sio_al_bit=bool(stesse["Sio"] and C._uguali(x["Sio"], z["Sio"]).all()),
                    nodi_uguali=[str(v) for v in x["nodi"]] == [str(v) for v in z["nodi"]],
                    scarto_S_massimo=float(np.nanmax(np.abs(x["S"].astype(np.float64) - z["S"].astype(np.float64))))
                    if stesse["S"] else None)
    # 8. il file finale: righe di sviluppo al bit piu' le run richieste
    pesi_info = {str(seme): {f"rete_{nome}": dict(percorso=p, sha256=s) for (se, nome), (_m, p, s) in pesi.items()
                             if se == seme} for seme in semi}
    sha_tutto = {str(seme): voce["pesi"][str(seme)]["rete_tutto"]["sha256"] for seme in semi}
    in_piu = dict(modello_sha256=hashlib.sha256(json.dumps(sha_tutto, sort_keys=True).encode()).hexdigest(),
                  modello_sha256_come="sha256 del JSON ordinato {seme: sha256 di rete_tutto.pt} dei due semi",
                  modelli_rete_tutto=sha_tutto, reti_usate_per_le_run_richieste=pesi_info,
                  file_sviluppo_sha256=voce["file_sviluppo"]["sha256"], file_sviluppo=str(f_svil),
                  d3_escluse=[], modelli_rb_json_sha256=sha_modelli, voce_della_lista=a.voce_lista,
                  voci_estese_sha256=a.sha_voci, lista_sha256=SHA_LISTA_V3, modo=a.modo,
                  gruppo_prova=a.gruppo_prova if a.modo == "prova" else None, rete=a.rete,
                  run_richieste_non_punteggiate=dict(sorted(NON_PUNTEGGIATE.items())),
                  codice_punteggio={"punteggia_rb.py": sha256(__file__), "comune_esteso.py": sha256(C.__file__),
                                    "banco_misure.py": sha256(B.__file__), "s_RB_rete_b.py": sha256(S.__file__)},
                  p0_meta_md5_come=("md5 del vuoto: punteggia_rb non elenca P0/ (percorsi_banco._impronta sostituita), "
                                    "come la guardia dell'addestramento"),
                  regola_punteggio=REGOLA)
    togli = sorted(tutte_extra) if a.modo == "prova" else []
    unisci_con_sviluppo(f_svil, f_corsia, sorted(extra), out, in_piu, togli_dal_sviluppo=togli)
    # 9. controlli sul file finale
    altre = None
    D = C.carica_npz(out)
    sv = C.carica_npz(f_svil)
    run_svil = set(sv["run"].astype(str))
    altre = confronta_righe(f_svil, out, run=sorted(run_svil - set(togli)))
    controlli["righe_di_sviluppo_al_bit_col_file_di_sviluppo"] = altre
    if a.rete == "piega":
        controlli["t1_file_finale_contro_sviluppo_run_richieste"] = confronta_righe(f_svil, out, run=sorted(extra),
                                                                                     ignora_ruolo=True)
    import metro_lancio as ML  # noqa: PLC0415
    controlli["identita_modello"] = ML.identita_modello(D["info"])
    controlli["identita_uguale_al_file_di_sviluppo"] = ML.identita_modello(D["info"]) == ML.identita_modello(sv["info"])
    mancano = [k for k in ("dataset", "fold_addestramento", "sha256_assegnazione", "supervisionato",
                           "adattato_sulla_run", "d3_escluse", "modello_sha256", "file_sviluppo_sha256")
               if k not in D["info"]]
    controlli["chiavi_info_mancanti"] = mancano
    ruoli = dict(zip(*np.unique(D["ruolo"].astype(str), return_counts=True)))
    controlli["righe_per_ruolo"] = {k: int(v) for k, v in ruoli.items()}
    ok = (altre["ok_al_bit"] and not mancano and controlli["identita_uguale_al_file_di_sviluppo"]
          and set(D["run"][D["ruolo"].astype(str) == "giudicata"].astype(str)) == set(extra))
    if t1 is not None:
        ok = ok and all(v["S_al_bit"] and v["Sio_al_bit"] and v["nodi_uguali"] for v in t1.values()) and \
            controlli["t1_file_finale_contro_sviluppo_run_richieste"]["ok_al_bit"]
    esito = dict(regola=REGOLA, voce=a.voce, configurazione=a.conf, voce_della_lista=a.voce_lista,
                 voci_estese=str(Path(a.voci).resolve()), voci_estese_sha256=a.sha_voci, dataset=ds,
                 ripetizione=a.ripetizione, semi=list(semi), modo=a.modo, rete=a.rete,
                 gruppo_prova=a.gruppo_prova if a.modo == "prova" else None, sigillo=info_sig and {
                     k: info_sig.get(k) for k in ("sha256_sigillo", "sha256_lista", "sha256_selezione_fissata")},
                 run_elenco=str(Path(a.run_elenco).resolve()), sha256_run_elenco=sha256(a.run_elenco),
                 run_richieste=len(run_rich), run_punteggiate=sorted(extra),
                 run_non_punteggiate=dict(sorted(NON_PUNTEGGIATE.items())),
                 fallimenti_forzati_in_prova=forz, file_finale=str(out), sha256_file_finale=sha256(out),
                 file_corsia=str(f_corsia), sha256_file_corsia=sha256(f_corsia), file_sviluppo=str(f_svil),
                 sha256_file_sviluppo=sha256(f_svil), pesi=pesi_info, controlli=controlli, t1_s_per_seme=t1,
                 gpu=gpu, codice=in_piu["codice_punteggio"], moduli_caricati=moduli_caricati(),
                 torch=dict(versione=torch.__version__, cuda=torch.version.cuda,
                            scheda=torch.cuda.get_device_name(0)), ok=bool(ok),
                 durata_s=round(time.time() - t0, 1), scritto=ora())
    with open(esito_f, "x") as h:
        json.dump(esito, h, indent=1, default=str, ensure_ascii=False)
    print(f"punteggia_rb voce {a.voce} {ds} r{a.ripetizione} {a.modo} rete {a.rete}: "
          f"{'OK' if ok else 'DIVERSO'}; run punteggiate {len(extra)} su {len(run_rich)}, non punteggiate "
          f"{len(NON_PUNTEGGIATE)}; righe di sviluppo al bit {altre['ok_al_bit']}, {esito['durata_s']} s", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
