#!/usr/bin/env python3
"""Lo smistamento dei modelli addestrati dell'apertura estesa (pacchetto 9, 25/11/2026): quali processi lanciare, con
quale riga di comando e quale ambiente, e come leggerne gli esiti. Lo importa il driver (apri_esteso.py); non lancia
niente da solo. File nuovo.

Specifica: piano del test esteso, sezioni 2.5 (passo 2), 3.3 e 4.3; terzo emendamento, E10, E11, E13; le righe di
comando, i codici d'uscita e gli ambienti sono quelli di AE/INTERFACCIA_ADDESTRATI.md (versione 3). Un processo per
configurazione, dataset e ripetizione (una configurazione che serve piu' voci si lancia una volta sola, con --voce
uguale alla prima voce della tabella che la usa); i processi su scheda grafica (C5, M14, Rete B) uno per volta, lo
decide il driver. Nessun numero di voce e' scritto qui: si leggono da AE/voci_estese.json (comune_esteso).

Col sigillo (apertura vera): punteggia_bt e punteggia_sn con --modo sigillo --sigillo SIGILLO_ESTESO.json,
punteggia_rb con --modo sigillo e SIGILLO_LANCIO nell'ambiente; le run richieste sono le run chiuse tenute del dataset
(comune_esteso.run_del_test, P0); interprete del lancio per tutti. In prova (--prova-fold K del driver): le run del
fold K del dataset; ogni modulo nel suo ambiente di prova, come le prove dei pacchetti 5, 6 e 7 e del riallineamento
(punteggia_bt con PERIMETRO_PROVA=1 e il registro finto; punteggia_sn nell'ambiente di senza_nomi_tutto,
strumenti/ambiente_sn.sh, con l'interprete che ha la guardia; punteggia_rb senza variabili di prova). Quali processi
della prova entrano nel giudizio (uso «giudicato») e quali girano soltanto (uso «solo_eseguito») lo dice
lavori_in_prova: entra nel giudizio solo un file il cui modello non ha visto il fold di prova e la cui taratura si
puo' prendere dai file del lancio (T4 del piano 5.5).

Correzioni dopo la revisione indipendente (25/11/2026; copia di prima in
apertura_estesa/prima_delle_correzioni_revisione/punteggia_addestrati.py, sha256 e347abb2..., diff in
apertura_estesa/diff/correzioni_revisione__punteggia_addestrati.py.diff):
 P1 (revisione B 2.2): punteggia_sn col sigillo riceve dell'ambiente di strumenti/ambiente_sn.sh (quello di tutte le
    sue prove) tutto cio' che non e' vietato col sigillo: i fili (OMP, OPENBLAS, MKL, NUMEXPR a 4; per M14 OMP 2 come
    prova_sn_v3.sh), BANCO_INSIEME, BANCO_DATASETS, BANCO_ASSEGNAZIONE (il registro dei fold vero, uguale al byte alla
    copia che ambiente_sn.sh nomina), MLFLOW_LANCIO=0, MLFLOW_TRACKING_URI, PYTHONUNBUFFERED, PYTHONFAULTHANDLER,
    PYTHONDONTWRITEBYTECODE (AMBIENTE_SN_COL_SIGILLO). Restano diversi, e si elencano in DIFFERENZE_SN: l'interprete (con
    la guardia in prova, quello del lancio col sigillo), PROVA_CODICE e PROVA_GPU_FRAZIONE (letti solo dalla guardia di
    senza_nomi_tutto), PERIMETRO_PROVA, REGISTRO_LANCIO, PERIMETRO_ACCENSIONI e APERTURE_TEST_FINALE (vietate col sigillo);
 P2 (revisione A, «da controllare»): ai figli su scheda grafica CUDA_DEVICE_ORDER=PCI_BUS_ID, cosi' l'indice di
    CUDA_VISIBLE_DEVICES e' quello di nvidia-smi che il driver controlla;
 P3 (revisione B 3.6): l'ambiente base arriva dal driver gia' ripulito dei prefissi che cambiano il comportamento
    (apri_esteso.ambiente_dei_figli); qui si aggiunge solo quello che ogni modulo vuole.
"""
import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

QUI = Path(__file__).resolve().parent
if str(QUI) not in sys.path:
    sys.path.insert(0, str(QUI))
import comune_esteso as C  # noqa: E402

TE = C.TE
AMBIENTE_SN = TE / "senza_nomi_tutto" / "strumenti" / "ambiente_sn.sh"
MODULI = {"bt": QUI / "punteggia_bt.py", "sn": QUI / "punteggia_sn.py", "rb": QUI / "punteggia_rb.py"}
# configurazione -> modulo, se su scheda grafica, se supervisionata (INTERFACCIA_ADDESTRATI.md, «Che cosa lanciare»)
CONFIGURAZIONI = {
    "C5_tcn_max_ins@L_tre": dict(modulo="bt", gpu=True, supervisionato=False),
    "B1_lgbm@L_tre": dict(modulo="bt", gpu=False, supervisionato=True),
    "agn_M12_hard_negative#6e25ce2bbc@L_tre": dict(modulo="sn", gpu=False, supervisionato=True),
    "agn_M14_rete_condivisa#842644c458": dict(modulo="sn", gpu=True, supervisionato=False),
    "RB_max_ins": dict(modulo="rb", gpu=True, supervisionato=False),
}
# la scheda di ogni modulo su GPU: M14 solo sulla 0 (la sola provata dal pacchetto 6), la Rete B sulla 1 (provata dal
# pacchetto 7; la 0 vorrebbe GPU_0_CONCESSA), C5 su una delle due (provata su tutte e due: si usa la 1)
SCHEDA = {"C5_tcn_max_ins@L_tre": 1, "agn_M14_rete_condivisa#842644c458": 0, "RB_max_ins": 1}
VARIABILI_DI_PROVA = ("PERIMETRO_PROVA", "APERTURE_TEST_FINALE", "REGISTRO_LANCIO", "PERIMETRO_ACCENSIONI")
# P1: le variabili di ambiente_sn.sh che si possono dare anche col sigillo (stessi valori; BANCO_ASSEGNAZIONE e' il
# registro dei fold vero, che ambiente_sn.sh prende da una copia uguale al byte)
AMBIENTE_SN_COL_SIGILLO = dict(
    BANCO_INSIEME="v1_lancio", BANCO_DATASETS=str(C.RADICE), BANCO_ASSEGNAZIONE=str(C.ASS), MLFLOW_LANCIO="0",
    MLFLOW_TRACKING_URI=f"file://{TE / 'senza_nomi_tutto' / 'uscite' / 'mlruns_vuoto'}",
    OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
    PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1", PYTHONDONTWRITEBYTECODE="1")
DIFFERENZE_SN = {
    "PY (interprete)": "in prova quello di senza_nomi_tutto con la guardia, col sigillo quello del lancio (senza guardia)",
    "PROVA_CODICE": "solo in prova: la legge solo la guardia di senza_nomi_tutto (guardia_senza_nomi.py)",
    "PROVA_GPU_FRAZIONE": "solo in prova (M14): la legge solo la guardia di senza_nomi_tutto",
    "PERIMETRO_PROVA, REGISTRO_LANCIO, PERIMETRO_ACCENSIONI": "solo in prova (registri copiati): vietate col sigillo",
    "APERTURE_TEST_FINALE": "solo in prova (registro finto delle aperture): vietata col sigillo",
    "BANCO_ASSEGNAZIONE": "stesso contenuto (sha256 c70d2ee6...), percorso diverso: in prova la copia dei registri di "
                          "PROVA_COLONNE_20261110, col sigillo il registro dei fold vero dell'orchestratore",
}


def voci_addestrate(tab, fuori=()):
    """{configurazione: dict(voci, dataset, ripetizioni, supervisionato)} per le voci addestrate della tabella che non
    sono fuori (D4). Una configurazione fuori per una sua voce e dentro per un'altra si ferma: i suoi file servono
    tutte le sue voci."""
    out = {}
    for v in tab["voci"]:
        if v.get("adattato_sulla_run"):
            continue
        c = v["configurazione"]
        if c not in CONFIGURAZIONI:
            raise SystemExit(f"voce {v['voce_n']}: configurazione addestrata {c} senza modulo che la punteggia")
        e = out.setdefault(c, dict(voci=[], fuori=[], dataset=list(v["dataset"]), ripetizioni=int(v["ripetizioni"]),
                                   supervisionato=bool(v["supervisionato"])))
        (e["fuori"] if int(v["voce_n"]) in fuori else e["voci"]).append(int(v["voce_n"]))
    for c, e in list(out.items()):
        if e["fuori"] and e["voci"]:
            raise SystemExit(f"{c}: voci {e['fuori']} fuori e {e['voci']} dentro; i file sono gli stessi, si decide "
                             "per la configurazione")
        if not e["voci"]:
            del out[c]
    return out


def ambiente_sn_di_prova(base):
    """L'ambiente di senza_nomi_tutto (strumenti/ambiente_sn.sh) applicato all'ambiente base, come le prove del pacchetto
    6 e del riallineamento: si esegue lo script con bash e si legge l'ambiente che ne esce (nessuna copia a mano)."""
    r = subprocess.run(["bash", "-c", 'source "$1" >/dev/null && env -0', "bash", str(AMBIENTE_SN)], env=dict(base),
                       capture_output=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"ambiente_sn.sh: rc {r.returncode}: {r.stderr.decode()[-300:]}")
    env = {}
    for x in r.stdout.split(b"\0"):
        if b"=" in x:
            k, v = x.split(b"=", 1)
            env[k.decode()] = v.decode()
    if env.get("PERIMETRO_PROVA") != "1" or not env.get("PY"):
        raise SystemExit("ambiente_sn.sh: niente PERIMETRO_PROVA=1 o niente PY")
    return env


def _senza(env, nomi):
    return {k: v for k, v in env.items() if k not in nomi}


def lavoro(conf, voce, ds, rip, cartella, elenco_run, modo, base, sigillo=None, gruppo_prova="S", uso="giudicato",
           prova_k=None):
    """Un processo: dict(nome, conf, voce, dataset, ripetizione, modulo, gpu, scheda, cmd, env, cwd, out, esito, log,
    uso, lavoro_tmp). `base`: l'ambiente del driver (col sigillo pulito; in prova con PERIMETRO_PROVA=1 e il registro
    finto)."""
    spec = CONFIGURAZIONI[conf]
    m = spec["modulo"]
    nome = f"{conf.split('#')[0].split('@')[0]}_{ds}_r{rip}" + ("" if uso == "giudicato" else "_solo_eseguito")
    d = Path(cartella) / nome
    out, esito, log = d / "punteggi.npz", d / "esito.json", d / "processo.log"
    cmd_coda = ["--voce", str(voce), "--dataset", ds, "--ripetizione", str(rip), "--run-elenco", str(elenco_run),
                "--modo", modo, "--out", str(out), "--esito", str(esito)]
    env = dict(base)
    env.pop("SIGILLO_LANCIO", None)
    env["MLFLOW_LANCIO"] = "0"
    scheda = SCHEDA.get(conf) if spec["gpu"] else None
    cwd = "/tmp"
    if m == "bt":
        # INTERFACCIA_ADDESTRATI: senza OMP_NUM_THREADS nell'ambiente (li fissa il modulo), come nelle prove al bit
        env = _senza(env, ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"))
        py = str(C.PY)
        cmd = [py, "-I", "-B", str(MODULI[m])] + cmd_coda
        if modo == "sigillo":
            cmd += ["--sigillo", str(sigillo)]
        elif uso == "giudicato":
            cmd += ["--prova-senza-d3"]           # T4: il modello di prova senza D3, come il lancio (pacchetto 5)
        if spec["gpu"]:
            cmd += ["--scheda", str(scheda)]
        lavoro_tmp = [out.with_name(out.name + ".lavoro")]
    elif m == "sn":
        if modo == "sigillo":
            py = str(C.PY)
            env = _senza(env, VARIABILI_DI_PROVA)
            env.update(AMBIENTE_SN_COL_SIGILLO)                     # P1
        else:
            env = ambiente_sn_di_prova(env)
            py = env["PY"]
        cmd = [py, "-I", "-B", str(MODULI[m])] + cmd_coda
        if modo == "sigillo":
            cmd += ["--sigillo", str(sigillo)]
        elif conf.startswith("agn_M12") and uso == "giudicato":
            ins = "fa" + "-".join(str(x) for x in range(5) if x != prova_k)
            cmd += ["--insieme", ins, "--senza-d3-in-prova"]
        if spec["gpu"]:
            env.update(CUDA_VISIBLE_DEVICES=str(scheda), OMP_NUM_THREADS="2")
            if modo == "prova":
                env["PROVA_GPU_FRAZIONE"] = "0.2"          # come prova_sn_v3.sh
        else:
            env["OMP_NUM_THREADS"] = "4"                   # M12, come ambiente_sn.sh
        cwd = str(QUI)
        lavoro_tmp = []                                     # punteggia_sn: niente si cancella (cartella accanto a --out)
    else:
        py = str(C.PY)
        env = _senza(env, VARIABILI_DI_PROVA + ("PROVA_CODICE", "PROVA_GPU_FRAZIONE", "LANCIO_RIGENERA"))
        cmd = [py, "-I", "-B", str(MODULI[m])] + cmd_coda
        if modo == "sigillo":
            env["SIGILLO_LANCIO"] = str(sigillo)
        else:
            cmd += ["--gruppo-prova", gruppo_prova]
        env["CUDA_VISIBLE_DEVICES"] = str(scheda)
        if scheda == 0:
            env["GPU_0_CONCESSA"] = "1"
        import hashlib  # noqa: PLC0415
        # punteggia_rb: la cache privata in AE/tmp_rb/<sha256(out)[:12]>_<pid> (punteggia_rb.py:478)
        lavoro_tmp = [QUI / "tmp_rb" / f"{hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:12]}_*"]
    for k in ("BANCO_TUTTI_I_FOLD", "RB_PASSI", "BANCO_FOLD"):
        env.pop(k, None)                       # obbligo 5: mai ai figli (le mettono i moduli)
    if spec["gpu"]:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"                  # P2
    return dict(nome=nome, conf=conf, voce=voce, dataset=ds, ripetizione=rip, modulo=m, gpu=spec["gpu"],
                scheda=scheda, supervisionato=spec["supervisionato"], cmd=cmd, env=env, cwd=cwd, cartella=str(d),
                out=str(out), esito=str(esito), log=str(log), uso=uso, lavoro_tmp=[str(x) for x in lavoro_tmp],
                elenco_run=str(elenco_run))


def lavori(tab, cartella, elenchi_run, modo, base, sigillo=None, prova_k=None, gruppo_prova="S", fuori=()):
    """Tutti i processi degli addestrati. elenchi_run: {dataset: file con le run da punteggiare}. Col sigillo: ogni
    configurazione, dataset e ripetizione della tabella. In prova: lavori_in_prova."""
    if modo == "prova":
        return lavori_in_prova(tab, cartella, elenchi_run, base, prova_k, gruppo_prova, fuori)
    out = []
    for conf, e in sorted(voci_addestrate(tab, fuori).items()):
        for ds in e["dataset"]:
            for r in range(e["ripetizioni"]):
                out.append(lavoro(conf, min(e["voci"]), ds, r, cartella, elenchi_run[ds], "sigillo", base, sigillo))
    return out


def lavori_in_prova(tab, cartella, elenchi_run, base, k, gruppo_prova, fuori=()):
    """In prova sul fold k. Entrano nel giudizio (uso «giudicato») i file dei modelli di prova che non hanno visto il
    fold k e la cui taratura si puo' prendere dai file del lancio, cioe' la T4 del piano 5.5 sulla ripetizione 0 (gli
    unici modelli di prova su quattro fold senza D3, uguali o vicini al lancio): con k = 0, C5 r0 e B1 r0 senza D3
    (punteggia_bt --prova-senza-d3), M12 r0 senza D3 (--senza-d3-in-prova, insieme fa1-2-3-4), M14 r0 sui tre dataset
    (gruppo «prova»). Girano soltanto (uso «solo_eseguito»: la strada del modulo e il driver si provano, il giudizio
    usa i file del lancio): B1 r1-r3 col modello con D3 su tutti meno k (i «tutti meno t» del pacchetto 5, che esistono
    per ogni fold ma senza i file a tre fold per la taratura) e la Rete B su tutte le ripetizioni (il suo file porta
    fold_addestramento [0..4] e il giudizio in prova lo scarta per costruzione). Con k diverso da 0 i modelli senza D3
    su quattro fold non ci sono: girano soltanto B1 (D3) e la Rete B, e il giudizio usa i file del lancio."""
    av = voci_addestrate(tab, fuori)
    out = []
    for conf, e in sorted(av.items()):
        voce = min(e["voci"])
        for ds in e["dataset"]:
            for r in range(e["ripetizioni"]):
                uso = None
                if k == 0 and r == 0 and conf in ("C5_tcn_max_ins@L_tre", "B1_lgbm@L_tre",
                                                  "agn_M12_hard_negative#6e25ce2bbc@L_tre",
                                                  "agn_M14_rete_condivisa#842644c458"):
                    uso = "giudicato"
                elif conf == "B1_lgbm@L_tre" or conf == "RB_max_ins":
                    uso = "solo_eseguito"
                if uso:
                    out.append(lavoro(conf, voce, ds, r, cartella, elenchi_run[ds], "prova", base,
                                      gruppo_prova=gruppo_prova, uso=uso, prova_k=k))
    return out


def leggi_esito(j):
    """Il riassunto di un processo finito: file d'uscita e sha256, run non punteggiate {run: motivo}, run tenute senza
    punteggio (M14, E7), confronto delle righe di sviluppo (bit, tolleranza), e il valore per la riga corsie_estese."""
    e = json.loads(Path(j["esito"]).read_text())
    if j["modulo"] == "bt":
        out, sha = e.get("out"), e.get("sha256_out")
        cs = e.get("confronto_sviluppo") or {}
        sviluppo = None if not cs else ("bit" if cs.get("uguale_al_bit") else
                                        ("tolleranza_gpu" if cs.get("nella_tolleranza_gpu") else "tolleranza"))
        non_punt, nan = dict(e.get("run_non_punteggiate") or {}), {}
    elif j["modulo"] == "sn":
        if e.get("esito") != "fatto":
            raise RuntimeError(f"{j['nome']}: esito {e.get('esito')} ({e.get('motivo')})")
        out, sha = e.get("out"), e.get("out_sha256")
        cf = e.get("sviluppo_rifatto_contro_file_di_sviluppo")
        sviluppo = None if cf is None else ("bit" if cf.get("uguale_al_bit") else "diverso")
        non_punt = dict(e.get("run_non_punteggiate") or {})
        nan = e.get("run_tenute_senza_punteggio") or {}
    else:
        if not e.get("ok"):
            raise RuntimeError(f"{j['nome']}: ok falso nell'esito della Rete B")
        out, sha = e.get("file_finale"), e.get("sha256_file_finale")
        sviluppo = "bit" if ((e.get("controlli") or {}).get("righe_di_sviluppo_al_bit_col_file_di_sviluppo") or {}).get(
            "ok_al_bit") else "diverso"
        non_punt, nan = dict(e.get("run_non_punteggiate") or {}), {}
    if not out or not Path(out).is_file() or C.sha256(out) != sha:
        raise RuntimeError(f"{j['nome']}: file d'uscita assente o con sha256 diverso dall'esito")
    if Path(out).resolve() != Path(j["out"]).resolve():
        raise RuntimeError(f"{j['nome']}: il modulo ha scritto {out}, atteso {j['out']}")
    if isinstance(nan, (list, tuple)):
        nan = {r: "" for r in nan}
    return dict(out=str(Path(out).resolve()), sha256=sha, sviluppo=sviluppo, non_punteggiate=non_punt,
                tenute_senza_punteggio=dict(nan), registro="nuovo" if sviluppo in (None, "bit") else f"nuovo_{sviluppo}",
                esito=str(j["esito"]), sha256_esito=C.sha256(j["esito"]))


def file_di_taratura(conf, ds, rip):
    """Per i supervisionati col sigillo: i cinque file «tutti meno t» (taratura incrociata, piano 3.3), con percorso e
    sha256 dagli elenchi sigillati (modelli_bt.json, modelli_sn.json). [(t, file, sha256)]"""
    if conf == "B1_lgbm@L_tre":
        d = json.loads((QUI / "modelli" / "modelli_bt.json").read_text())
        e = [x for x in d["voci"] if x["configurazione"] == conf and x["dataset"] == ds and int(x["ripetizione"]) == rip
             and x.get("nella_lista_v3")]
        if len(e) != 1:
            raise SystemExit(f"modelli_bt.json: {len(e)} voci per {conf} {ds} r{rip}")
        tmt = [(int(x["t"]), x["file"], x["sha256"]) for x in e[0]["tutti_meno_t"]]
    elif conf == "agn_M12_hard_negative#6e25ce2bbc@L_tre":
        d = json.loads((QUI / "modelli" / "modelli_sn.json").read_text())
        voce = [n for n, v in d["voci"].items() if v["configurazione"] == conf]
        rr = d["voci"][voce[0]]["dataset"][ds]["ripetizioni"][str(rip)]["tutti_meno_t"]
        tmt = [(int(t), x["file"]["file"], x["file"]["sha256"]) for t, x in rr.items()]
    else:
        return []
    tmt = sorted(tmt)
    if [t for t, _f, _s in tmt] != [0, 1, 2, 3, 4]:
        raise SystemExit(f"{conf} {ds} r{rip}: file «tutti meno t» per t = {[t for t, _f, _s in tmt]}")
    for t, f, s in tmt:
        if not Path(f).is_file() or C.sha256(f) != s:
            raise SystemExit(f"{conf} {ds} r{rip}: {f} assente o con sha256 diverso dall'elenco")
    return tmt
