#!/usr/bin/env python3
"""Pacchetto 6 dell'apertura estesa (25/11/2026): il punteggio dai modelli salvati della corsia senza nomi, voce 12
(agn_M12_hard_negative#6e25ce2bbc@L_tre, supervisionato, CPU) e voce 18 (agn_M14_rete_condivisa#842644c458 per
macchina, GPU). Specifica: test_esteso/PIANO_TEST_ESTESO_20261124.md, sezioni 3.3, 4.3, 5.5 e pacchetto 6, con
l'emendamento del 25/11 (E4: rilievi 2, 3, 5, 6, 9 della revisione indipendente).

File nuovo. Usa SENZA MODIFICARLI i file di senza_nomi_tutto (SN) con cui i modelli sono stati addestrati: la copia
del codice SN/ambiente/codice_senza_nomi_tutto (esegui_meccanismi, salvato_senza_nomi, lavoratore, nucleo, M7, M12,
M14), le cui impronte stanno in SN/SHA256SUMS.txt. Da SN/modifica/punteggia_salvato.py riprende, riscritte qui, la
costruzione del contesto (_contesto, con le sigillate come parametro) e la catena del punteggio di un seme.

Riga di comando (uguale per tutti i modelli addestrati, piano pacchetto 5):
  punteggia_sn.py --voce N --dataset <ds> --ripetizione <r> --run-elenco <file> --modo prova|sigillo
                  --out <npz> --esito <json> [--sigillo <SIGILLO_ESTESO.json>] [--insieme <tag>]
                  [--senza-d3-in-prova] [--voci <tabella, solo prova>]
  (N: la voce della tabella AE/voci_estese.json con configurazione agn_M12_hard_negative#6e25ce2bbc@L_tre o
   agn_M14_rete_condivisa#842644c458)
Il file --run-elenco ha una run per riga (righe vuote e righe con # ignorate) oppure una lista JSON.

Che cosa scrive.
  --out: un npz nel formato del lancio (chiavi run, ruolo, window_id, punteggio, info, nodi, punteggio_nodi).
    M14 (non supervisionato): le righe di sviluppo dal file di sviluppo, al bit, piu' le righe («giudicata» e
    «giudicata_base») delle run richieste. M12 (supervisionato): solo le righe delle run richieste. L'info porta le
    chiavi che metro_lancio.fonte_da_dati pretende (dataset, fold_addestramento, sha256_assegnazione,
    supervisionato, adattato_sulla_run falso), i campi d'identita' del file del lancio della stessa configurazione
    (metro_lancio.identita_modello), e in piu' d3_escluse, modello_sha256, file_sviluppo_sha256.
  --esito: JSON con le run punteggiate, le run non punteggiate col motivo, il controllo delle righe di sviluppo
    rifatte contro il file di sviluppo, le impronte di salvati, codice e registro.
  Codici d'uscita: 0 fatto; 2 controllo fallito prima di leggere i dati; 3 righe di sviluppo rifatte diverse dal
  file di sviluppo; 4 una run richiesta non punteggiata per un motivo che non e' un errore di dato o di modello
  (guardia, I/O, memoria): in quel caso il file --out non si scrive; 5 errore non previsto (esito «errore»).

Modi.
  prova: SIGILLO_LANCIO non deve esserci; le run richieste devono essere run di sviluppo dell'assegnazione; il
    salvato e' quello del registro (AE/modelli/modelli_sn.json) che NON ha visto le accensioni delle run richieste
    (un salvato su quattro fold, «tutti meno t» o di prova); TEST_ESTESO_FORZA_FALLIMENTO ammessa.
  sigillo: si chiama solo dentro l'apertura estesa, con --sigillo SIGILLO_ESTESO.json (come punteggia_bt.py del
    pacchetto 5; SIGILLO_LANCIO, se il driver la mette, deve essere lo stesso file, se no la mette questo modulo dopo
    le verifiche). Prima di leggere qualunque cosa: niente variabili di prova; comune_esteso.verifica_sigillo_esteso,
    comune_esteso.richiedi_estesa_in_corso, lo sha256 di modelli_sn.json fra i «modelli» del sigillo esteso,
    perimetro.verifica_sigillo(SIGILLO_LANCIO); le run richieste devono essere run S o D del dataset
    (comune_esteso.run_del_test); il salvato e' quello su tutti i fold. IN QUESTO PACCHETTO QUESTO RAMO NON SI ESEGUE.

Controlli (rilievi della revisione indipendente, emendamento E4).
  2: M12 su L_tre vuole un salvato con D3 (regola 9c8bb72e..., quattro run tolte da quelle d'addestramento); un
     salvato di L_tre senza D3 si rifiuta (in prova solo con --senza-d3-in-prova, per il confronto col lancio).
  3: ci si ferma se una run richiesta sta fra le run d'addestramento del salvato o se la sua accensione sta fra le
     accensioni d'addestramento (in ogni modo; in prova si sceglie un salvato che non ha visto quel fold).
  5: i salvati di una voce devono essere della stessa cella (stesse run, accensioni, D3, iperparametri), coi semi
     {2r, 2r+1} della ripetizione per M14 e il seme unico per M12; in sigillo devono essere «tutti i fold» e
     l'addestramento deve coprire tutte le accensioni di sviluppo; --out, --esito e la cartella di lavoro non devono
     esistere, e niente si cancella.
  6 e 9: al caricamento si confrontano TUTTE le impronte del codice scritte nel salvato (modulo, M7, M12 per M14,
     esegui_meccanismi, salvato_senza_nomi) con i file importati davvero, e le impronte dei moduli caricati da
     orchestratore e agnostico_N con quelle di SN/SHA256SUMS.txt dove ci sono.
  Impronte dei salvati e del file di sviluppo: sha256 contro il registro (che le ha ricontrollate contro le carte
  d'identita' della notte) e contro il .sha256 accanto.

La guardia dei moduli (piano 4.3). M14_rete_condivisa.apri_run rifiuta ogni sessione di un blocco sigillato (vietato,
M14_rete_condivisa.py:223-230 e 859-863). Qui la guardia per l'apertura e' un involucro di apri_run (installa_guardia
_m14): durante la sola chiamata M14.vietato diventa vietato_copia, che lascia leggere una sessione di un blocco
sigillato o del test della divisione SOLO in modo sigillo, solo per le run richieste che comune_esteso.run_del_test da'
come S o D, e solo se SIGILLO_LANCIO passa perimetro.verifica_sigillo e richiedi_estesa_in_corso passa (ricontrollati a
ogni lettura); la navigazione resta vietata sempre; senza sigillo una sessione del test della divisione si rifiuta
(l'originale la lasciava passare). controlla_run, prepara_cella e apri_sessione restano con la guardia originale: la
lista bianca dell'addestramento non cambia. Il file di M14 resta al byte, cosi' lo sha256 del modulo e' quello che il
salvato ha scritto. M12_few_shot non ha una guardia sua (punteggia_run non guarda ne' blocchi ne' run
d'addestramento): per M12 valgono il controllo delle run richieste (controlla_richieste) e il banco del contesto,
«fuori» in prova e «solo_test» col sigillo.

Riallineamento alla lista v3 (25/11/2026, 13:35; terzo emendamento, E12; copia di prima in
apertura_estesa/prima_del_riallineamento_v3/punteggia_sn.py, sha256 117f4e1b..., diff in
apertura_estesa/diff/riallineamento_v3__punteggia_sn.py.diff). I numeri di voce non sono piu' scritti qui: (1) il
dizionario VOCI (12 e 18) e' sostituito da CONFIGURAZIONI, per configurazione; il numero, la configurazione e la regola
della voce --voce N si leggono da AE/voci_estese.json con comune_esteso.voce_estesa (sha256 della tabella e della LISTA
v3 controllati: spec_della_voce), e il modulo si ferma (2) se la configurazione non e' sua o se tabella e modulo non
concordano su dataset, ripetizioni e supervisionato; (2) il registro modelli_sn.json deve essere scritto sulla v3 e
sulla stessa tabella, e la sua voce N deve avere la configurazione e la regola della tabella (controlla_registro_v3);
(3) --voci FILE solo in prova (sha256 fissato comunque); (4) un SystemExit con un messaggio (per esempio dalle verifiche
di comune_esteso) esce con 2 e l'esito scritto, come un Fermo; (5) l'esito e l'info portano la voce letta e lo sha256
della tabella. La guardia di M14, la catena del punteggio e le regole delle run non punteggiate non cambiano.
Con la v3 le voci di questo modulo sono la 12 (M12@L_tre, K36) e la 18 (M14 per macchina, K23): stessi numeri della v2.

Correzioni dopo la revisione indipendente (25/11/2026, 16:25; copia di prima in
apertura_estesa/prima_delle_correzioni_revisione/punteggia_sn.py, sha256 99bfe553..., diff in
apertura_estesa/diff/correzioni_revisione__punteggia_sn.py.diff):
(R1, revisione A difetto 1) importa_codice importa perimetro e perimetro_nomi dall'orchestratore vivo PRIMA di mettere la
copia di SN in testa a sys.path, dopo aver controllato che il file della copia e il file importato abbiano lo sha256
scritto qui (SHA_PERIMETRO, SHA_PERIMETRO_NOMI): uguali al byte, se no FERMO. Senza questo, con l'interprete del lancio e
senza le variabili di ambiente_sn.sh (cioe' col sigillo), il nucleo della copia chiamava il perimetro della copia, che
cerca perimetro_accensioni.json nella copia, dove non c'e', e il processo si fermava all'import. Nell'ambiente di prova
di SN la guardia rimappa gli import da <CAMPAIGN_STORAGE> sulla copia (stessi byte), e il controllo vale lo stesso.
(R2, revisione A difetto 4) col sigillo lo sha256 di modelli_sn.json si confronta con la voce del sigillo sotto il suo
nome (test_esteso.modelli["modelli_sn.json"]), non con tutti i valori.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

VERSIONE = "punteggia_sn 1 2026-11-25"
QUI = Path(__file__).resolve().parent
TE = QUI.parent
SN = TE / "senza_nomi_tutto"
CM = SN / "ambiente" / "codice_senza_nomi_tutto" / "mnt" / "dati" / "campagna_20261017"
CM_ORC = CM / "orchestratore"
CM_AGN = CM / "agnostico_N"
REGISTRO_MODELLI = QUI / "modelli" / "modelli_sn.json"
SHA256SUMS_SN = SN / "SHA256SUMS.txt"
REGOLA_D3 = SN / "regole" / "d3_gemelli_fra_macchine.json"
D3_SHA256 = "9c8bb72e6f829f9272e31af07ca27b6ac866b9ebc7f9d4b33fe72b09710a1d47"
SHA_ASSEGNAZIONE = "2998776e9a6294810120d54967fdfbf6cf7187706390e7c2009b399e844863b3"
ENV_CHIUSI_DI_PROVA = "AE_P6_BLOCCHI_CHIUSI_DI_PROVA"
# R1: perimetro e perimetro_nomi si importano dall'orchestratore vivo; questi sono gli sha256 del vivo e della copia di SN,
# uguali al byte (controllati il 25/11 alle 16:20)
SHA_PERIMETRO = "f402712abc0e7f71826f82c4f808820dc7a3d69405b4294114068b9ab798e1f3"
SHA_PERIMETRO_NOMI = "5c7dcbb78a133bb20a30e9af83b05c885e1b7dbec9bb4a854fcf2e9379df4f04"   # solo prova negativa della guardia: blocchi di sviluppo trattati da chiusi

# le configurazioni di cui questo modulo ha i salvati (riallineamento v3, punto 1): il numero della voce che le usa lo
# dice AE/voci_estese.json (spec_della_voce), mai un numero scritto qui
CONFIGURAZIONI = {
    "agn_M12_hard_negative#6e25ce2bbc@L_tre": dict(
        modello="agn_M12_hard_negative", meccanismo="M12", supervisionato=True, dataset=("L_tre",), ripetizioni=(0,),
        iper={"alfa": 0.2, "approccio": "hard_negative", "quota_dura": 0.3, "soglia": 3.0}),
    "agn_M14_rete_condivisa#842644c458": dict(
        modello="agn_M14_rete_condivisa", meccanismo="M14", supervisionato=False, dataset=("L_238", "L_pro", "L_sim"),
        ripetizioni=(0, 1, 2, 3),
        iper={"L": 5, "architettura": "mlp", "dropout_colonne": 0.0, "latente": 16, "lr": 0.001, "nascoste": 64}),
}
# esiti di una run giudicata che non sono un errore di dato o di modello: fermano (regola 7.12 dell'apertura ufficiale)
ESITI_CHE_FERMANO = ("sessione_sigillata", "sessione_navigazione", "sessione_test_divisione", "sessione_di_adattamento",
                     "run_di_addestramento", "cella_diversa")
TIPI_CHE_FERMANO = ("PermissionError", "GuardiaViolata", "OSError", "MemoryError", "TimeoutError", "ConnectionError",
                    "BlockingIOError", "InterruptedError", "SystemExit", "KeyboardInterrupt", "RuntimeError")


class Fermo(SystemExit):
    """Un controllo non passato: esce con un codice e il motivo."""

    def __init__(self, codice, motivo):
        super().__init__(codice)
        self.codice = codice
        self.motivo = motivo


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def blocco(nome: str):
    m = re.search(r"blocco(\d+)", str(nome))
    return int(m.group(1)) if m else None


def leggi_elenco(f) -> list:
    testo = Path(f).read_text(encoding="utf-8")
    if testo.lstrip().startswith("["):
        run = [str(x) for x in json.loads(testo)]
    else:
        run = [x.strip() for x in testo.splitlines() if x.strip() and not x.strip().startswith("#")]
    if not run:
        raise Fermo(2, f"{f}: nessuna run")
    if len(set(run)) != len(run):
        raise Fermo(2, f"{f}: run ripetute")
    return run


def tag_fold(fold) -> str:
    return "fa" + "-".join(str(int(x)) for x in sorted(fold))


# ---------------------------------------------------------------- import del codice di SN
def importa_codice():
    """comune_esteso (AE) e i moduli della copia di SN, con la copia di SN in testa a sys.path."""
    if str(QUI) not in sys.path:
        sys.path.insert(0, str(QUI))
    import comune_esteso as C                                  # noqa: PLC0415  (mette ORC vivo in sys.path)
    importa_perimetro_vivo(C)                                  # R1: prima che la copia vada in testa a sys.path
    for p in (CM_AGN, CM_ORC):
        while str(p) in sys.path:
            sys.path.remove(str(p))
        sys.path.insert(0, str(p))
    import esegui_meccanismi as EM                             # noqa: PLC0415
    import lavoratore as LV                                    # noqa: PLC0415
    import nucleo                                              # noqa: PLC0415
    import salvato_senza_nomi as SNS                           # noqa: PLC0415
    import M7_quantili_per_entita as M7                        # noqa: PLC0415
    return C, EM, LV, nucleo, SNS, M7


def importa_perimetro_vivo(C) -> dict:
    """R1 (revisione A, difetto 1): perimetro e perimetro_nomi dall'orchestratore vivo (C.ORC), dove stanno
    perimetro_accensioni.json e registro_lancio.json. Prima il file della copia di SN deve avere lo sha256 scritto qui,
    poi il modulo importato: cosi' vivo e copia sono uguali al byte, e controlla_moduli_caricati li accetta. Torna
    {modulo: file importato}."""
    import importlib                                           # noqa: PLC0415
    vivo = str(Path(C.ORC))
    out = {}
    for nome, atteso in (("perimetro", SHA_PERIMETRO), ("perimetro_nomi", SHA_PERIMETRO_NOMI)):
        copia = CM_ORC / f"{nome}.py"
        if sha256(copia) != atteso:
            raise Fermo(2, f"{copia}: sha256 {sha256(copia)[:12]} diverso da quello atteso {atteso[:12]} (R1)")
        if nome not in sys.modules:
            prima = list(sys.path)
            sys.path.insert(0, vivo)
            try:
                importlib.import_module(nome)
            finally:
                sys.path[:] = prima
        f = Path(sys.modules[nome].__file__).resolve()
        if sha256(f) != atteso:
            raise Fermo(2, f"{nome} importato da {f}: sha256 {sha256(f)[:12]} diverso da quello atteso {atteso[:12]} "
                           "(il file vivo e la copia di SN devono essere uguali al byte, R1)")
        out[nome] = str(f)
    return out


def impronte_sn() -> dict:
    """{percorso assoluto: sha256} da SN/SHA256SUMS.txt."""
    out = {}
    for riga in SHA256SUMS_SN.read_text().splitlines():
        if riga.strip():
            s, p = riga.split(None, 1)
            out[str((SN / p.strip()).resolve())] = s
    return out


def controlla_moduli_caricati() -> dict:
    """Rilievi 6 e 9: ogni modulo caricato da orchestratore o agnostico_N deve avere lo sha256 del file omonimo della
    copia di SN (che, per i file elencati in SN/SHA256SUMS.txt, e' quello scritto li'). Torna {modulo: sha256}."""
    imp = impronte_sn()
    out = {}
    for nome, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        f = Path(f).resolve()
        for radice in ("orchestratore", "agnostico_N"):
            segno = f"/campagna_20261017/{radice}/"
            if segno in str(f):
                copia = (CM / radice / str(f).split(segno, 1)[1]).resolve()
                if not copia.is_file():
                    raise Fermo(2, f"modulo {nome} da {f}: nessun file omonimo nella copia di SN")
                s, sc = sha256(f), sha256(copia)
                if s != sc:
                    raise Fermo(2, f"modulo {nome} da {f}: sha256 {s[:12]} diverso dalla copia di SN {sc[:12]}")
                if str(copia) in imp and imp[str(copia)] != s:
                    raise Fermo(2, f"modulo {nome}: sha256 {s[:12]} diverso da SN/SHA256SUMS.txt")
                out[nome] = s
    return out


def controlla_codice_del_salvato(info: dict, M) -> dict:
    """Rilievo 6: tutte le impronte del codice scritte nel salvato contro i file importati."""
    cod = info["codice"]
    attesi = {"modulo": (M.__file__, cod["modulo"]["sha256"]),
              "M7_quantili_per_entita": (sys.modules["M7_quantili_per_entita"].__file__, cod["M7_quantili_per_entita"]),
              "esegui_meccanismi": (sys.modules["esegui_meccanismi"].__file__, cod["esegui_meccanismi"]),
              "salvato_senza_nomi": (sys.modules["salvato_senza_nomi"].__file__, cod["salvato_senza_nomi"])}
    if "M12_few_shot" in cod:
        import M12_few_shot                                    # noqa: PLC0415
        attesi["M12_few_shot"] = (M12_few_shot.__file__, cod["M12_few_shot"])
    out = {}
    for k, (f, s) in attesi.items():
        if sha256(f) != s:
            raise Fermo(2, f"salvato: impronta del codice {k} diversa ({sha256(f)[:12]} contro {s[:12]})")
        out[k] = s
    return out


# ---------------------------------------------------------------- registro dei salvati
def importa_comune():
    """comune_esteso di AE (lista v3, tabella delle voci, sigillo esteso)."""
    if str(QUI) not in sys.path:
        sys.path.insert(0, str(QUI))
    import comune_esteso as C                                  # noqa: PLC0415
    return C


def spec_della_voce(n, f_voci=None) -> tuple:
    """Riallineamento v3, punto 1: (spec, sha256 della tabella) della voce n di AE/voci_estese.json (o di f_voci, solo in
    prova), letta con comune_esteso.voce_estesa (sha256 della tabella e della LISTA v3 controllati). Fermo(2) se la
    configurazione non e' di questo modulo o se tabella e modulo non concordano."""
    C = importa_comune()
    try:
        v, sha = C.voce_estesa(n, f_voci)
    except Fermo:
        raise
    except SystemExit as x:
        raise Fermo(2, str(x)) from None
    conf = v.get("configurazione")
    if conf not in CONFIGURAZIONI:
        raise Fermo(2, f"voce {n}: {conf} non e' una configurazione di questo modulo ({sorted(CONFIGURAZIONI)})")
    spec = dict(CONFIGURAZIONI[conf], configurazione=conf, voce=int(v["voce_n"]), regola=v.get("regola"),
                classe=v.get("classe"), voci_estese_sha256=sha)
    if sorted(v.get("dataset") or []) != sorted(spec["dataset"]) or \
            int(v.get("ripetizioni", -1)) != len(spec["ripetizioni"]) or \
            bool(v.get("supervisionato")) != spec["supervisionato"]:
        raise Fermo(2, f"voce {n} ({conf}): la tabella dice dataset {v.get('dataset')}, ripetizioni "
                       f"{v.get('ripetizioni')}, supervisionato {v.get('supervisionato')}; il modulo ha "
                       f"{list(spec['dataset'])}, {len(spec['ripetizioni'])}, {spec['supervisionato']}: non concordano")
    return spec, sha


def spec_della_configurazione(conf, f_voci=None) -> tuple:
    """La voce della tabella che usa la configurazione conf (una sola), con spec_della_voce."""
    C = importa_comune()
    try:
        doc, _s = C.leggi_voci_estese(f_voci)
    except SystemExit as x:
        raise Fermo(2, str(x)) from None
    nn = [int(v["voce_n"]) for v in doc["voci"] if v.get("configurazione") == conf]
    if len(nn) != 1:
        raise Fermo(2, f"{conf}: {len(nn)} voci nella tabella, attesa una")
    return spec_della_voce(nn[0], f_voci)


def controlla_registro_v3(reg: dict, spec: dict, sha_voci: str) -> None:
    """Riallineamento v3, punto 2: il registro dei salvati e' scritto sulla lista v3 e sulla stessa tabella delle voci,
    e la sua voce ha la configurazione e la regola della tabella."""
    C = importa_comune()
    if (reg.get("lista") or {}).get("sha256") != C.SHA_LISTA:
        raise Fermo(2, f"{REGISTRO_MODELLI}: registro non scritto sulla lista v3")
    if (reg.get("voci_estese") or {}).get("sha256") != sha_voci:
        raise Fermo(2, f"{REGISTRO_MODELLI}: registro scritto da un'altra tabella delle voci")
    rv = (reg.get("voci") or {}).get(str(spec["voce"]))
    if rv is None or rv.get("configurazione") != spec["configurazione"] or rv.get("regola") != spec["regola"]:
        raise Fermo(2, f"{REGISTRO_MODELLI}: la voce {spec['voce']} del registro non e' {spec['configurazione']} "
                       f"con la regola {spec['regola']} (la tabella delle voci e il registro non concordano)")


def carica_registro() -> dict:
    if not REGISTRO_MODELLI.is_file():
        raise Fermo(2, f"registro dei salvati assente: {REGISTRO_MODELLI}")
    return json.loads(REGISTRO_MODELLI.read_text())


def controlla_file_registrato(voce_file: dict, etichetta: str) -> Path:
    f = Path(voce_file["file"])
    if not f.is_file():
        raise Fermo(2, f"{etichetta}: {f} assente")
    s = sha256(f)
    if s != voce_file["sha256"]:
        raise Fermo(2, f"{etichetta}: sha256 {s[:12]} diverso dal registro {voce_file['sha256'][:12]}")
    accanto = f.with_suffix(".sha256")
    if accanto.is_file() and accanto.read_text().split()[0] != s:
        raise Fermo(2, f"{etichetta}: sha256 diverso da quello scritto accanto ({accanto.name})")
    return f


def scegli_insieme(reg: dict, spec: dict, ds: str, rip: int, modo: str, acc_richieste: set, insieme: str | None,
                   senza_d3: bool) -> dict:
    """La voce del registro (salvati, file di sviluppo) da usare. In sigillo: «tutti». In prova: un insieme su
    quattro fold («tutti_meno_t» o «prova») che non ha visto le accensioni richieste; con --insieme, quello."""
    voce = reg["voci"][str(spec["voce"])]
    try:
        r = voce["dataset"][ds]["ripetizioni"][str(rip)]
    except KeyError:
        raise Fermo(2, f"voce {spec['voce']}: {ds} r{rip} non e' nel registro") from None
    if modo == "sigillo":
        if insieme not in (None, "fa0-1-2-3-4"):
            raise Fermo(2, "in sigillo l'insieme e' solo quello su tutti i fold")
        return dict(r["tutti"], gruppo="tutti")
    cand = [dict(v, gruppo="tutti_meno_t") for _, v in sorted((r.get("tutti_meno_t") or {}).items())]
    cand += [dict(v, gruppo="prova") for v in (r.get("prova") or [])]
    if insieme:
        cand = [c for c in cand if c["insieme"] == insieme]
    if not senza_d3:
        cand = [c for c in cand if c.get("d3") or spec["meccanismo"] != "M12" or ds != "L_tre"]
    else:
        cand = [c for c in cand if not c.get("d3")]
    buoni = [c for c in cand if not (set(c["accensioni_addestramento"]) & acc_richieste)]
    if not buoni:
        raise Fermo(2, f"prova, rilievo 3: nessun salvato nel registro per {ds} r{rip} che non abbia visto le accensioni "
                       f"richieste (insieme {insieme or 'qualunque'}, senza D3 {senza_d3})")
    return buoni[0]


# ---------------------------------------------------------------- controlli sui salvati
def regola_d3() -> dict:
    if sha256(REGOLA_D3) != D3_SHA256:
        raise Fermo(2, f"regola D3 {REGOLA_D3}: sha256 diverso da {D3_SHA256[:12]}")
    return json.loads(REGOLA_D3.read_text())


def controlla_salvati(infos: list, spec: dict, ds: str, rip: int, modo: str, sv: dict, senza_d3: bool) -> dict:
    """Rilievi 2 e 5. Torna un riassunto (semi, run usate, accensioni, D3)."""
    i0 = infos[0]
    for x in infos[1:]:
        for k in ("meccanismo", "modello", "dataset", "protocollo", "iper_passati", "run_usate",
                  "accensioni_addestramento", "accensioni_pozzo", "tutti_i_fold", "d3", "manifest_sha256",
                  "folds_sha256"):
            if x.get(k) != i0.get(k):
                raise Fermo(2, f"salvati spaiati: {k} diverso fra i semi")
    semi = sorted(int(x["seme"]) for x in infos)
    if spec["meccanismo"] == "M14":
        if semi != [2 * rip, 2 * rip + 1]:
            raise Fermo(2, f"M14 r{rip}: semi {semi}, attesi {[2 * rip, 2 * rip + 1]}")
    elif semi != [0] or rip != 0:
        raise Fermo(2, f"M12: semi {semi} e ripetizione {rip}, attesi [0] e 0")
    if i0["meccanismo"] != spec["meccanismo"] or "agn_" + i0["modello"] != spec["modello"]:
        raise Fermo(2, f"salvato di {i0['modello']}, la voce e' di {spec['modello']}")
    if i0["iper_passati"] != spec["iper"]:
        raise Fermo(2, f"salvato con iperparametri {i0['iper_passati']}, la configurazione ha {spec['iper']}")
    if i0["dataset_nome"] != ds or i0["protocollo"] != "P0":
        raise Fermo(2, f"salvato di {i0['dataset_nome']} {i0['protocollo']}, chiesto {ds} P0")
    acc_add = set(i0["accensioni_addestramento"])
    run_add = set(i0["run_usate"])
    if not acc_add or not run_add:
        raise Fermo(2, "salvato senza accensioni o run d'addestramento")
    estranee = sorted(r for r in run_add if r not in sv["run"])
    if estranee:
        raise Fermo(2, f"salvato: {len(estranee)} run d'addestramento non di sviluppo")
    acc_svil = set(sv["accensioni"])
    if not acc_add <= acc_svil:
        raise Fermo(2, "salvato: accensioni d'addestramento fuori dall'assegnazione")
    # run attese: tutte le run di sviluppo delle accensioni d'addestramento, meno D3 per M12 su L_tre
    attese = {r for r, (a, _m, _f) in sv["run"].items() if a in acc_add}
    d3 = i0.get("d3")
    d3_tolte = []
    if spec["meccanismo"] == "M12" and ds == "L_tre":
        regola = regola_d3()
        togliere = set(regola["run_da_togliere"])
        if not d3:
            if not (modo == "prova" and senza_d3):
                raise Fermo(2, "rilievo 2: salvato di M12 su L_tre senza la regola D3")
        else:
            if d3.get("regola_sha256") != D3_SHA256 or set(d3.get("run_della_regola") or []) != togliere:
                raise Fermo(2, "salvato: la regola D3 scritta non e' quella del 9/11")
            if set(d3.get("tolte_dal_pozzo") or []) != (togliere & attese):
                raise Fermo(2, "salvato: D3 non ha tolto esattamente le run della regola che stanno nell'addestramento")
            if run_add & togliere:
                raise Fermo(2, "salvato: una run della regola D3 e' fra le run d'addestramento")
            d3_tolte = sorted(togliere & attese)
            attese -= togliere
    elif d3:
        raise Fermo(2, f"salvato di {spec['meccanismo']} su {ds} con D3: non si applica")
    if run_add != attese:
        raise Fermo(2, f"salvato: run d'addestramento {len(run_add)}, attese {len(attese)} dalle accensioni")
    if modo == "sigillo":
        if not i0.get("tutti_i_fold"):
            raise Fermo(2, "sigillo: il salvato non e' su tutti i fold")
        if acc_add != acc_svil:
            raise Fermo(2, "sigillo: il salvato non ha imparato da tutte le accensioni di sviluppo")
    fold = sorted({sv["accensioni"][a][1] for a in acc_add})
    return dict(semi=semi, run_usate=sorted(run_add), accensioni_addestramento=sorted(acc_add), fold=fold,
                d3_escluse=d3_tolte, tutti_i_fold=bool(i0.get("tutti_i_fold")))


# ---------------------------------------------------------------- run richieste e guardie
def controlla_richieste(run: list, modo: str, sv: dict, rias: dict, fold_di: dict, ds_path: Path, tenute_test: dict,
                        PN) -> None:
    """Prima di leggere qualunque cosa delle run richieste: in prova solo run di sviluppo che non stanno in un blocco
    chiuso (ne' in un blocco «chiuso di prova»); in sigillo solo run S o D del dataset. In ogni modo (rilievo 3):
    nessuna run d'addestramento del salvato, nessuna run di un'accensione d'addestramento."""
    chiusi_prova = blocchi_chiusi_di_prova(modo)
    for r in run:
        if r not in fold_di:
            raise Fermo(2, f"una run richiesta non sta in folds.json ({len(run)} richieste)")
        b = blocco(r)
        if modo == "prova":
            if b in chiusi_prova:
                raise Fermo(2, f"prova: la run {r} sta in un blocco chiuso (elenco di prova) e non c'e' sigillo")
            if r not in sv["run"] or PN.vietato(r, PN.VIETATI, ds_path):
                raise Fermo(2, "prova: una run richiesta non e' di sviluppo (chiusa, di navigazione o fuori "
                               "dall'assegnazione): senza sigillo non si legge")
        else:
            if r not in tenute_test:
                raise Fermo(2, "sigillo: una run richiesta non e' fra le run S o D del dataset")
            if PN.di_navigazione(r, ds_path):
                raise Fermo(2, "sigillo: una run richiesta e' di navigazione")
        if r in set(rias["run_usate"]):
            raise Fermo(2, f"rilievo 3: la run {r} e' fra le run d'addestramento del salvato")
        if fold_di[r] in set(rias["accensioni_addestramento"]):
            raise Fermo(2, f"rilievo 3: l'accensione della run {r} e' fra quelle d'addestramento del salvato")


def blocchi_chiusi_di_prova(modo: str) -> set:
    v = os.environ.get(ENV_CHIUSI_DI_PROVA, "")
    if not v:
        return set()
    if modo != "prova" or os.environ.get("SIGILLO_LANCIO"):
        raise Fermo(2, f"{ENV_CHIUSI_DI_PROVA} vale solo in prova, senza SIGILLO_LANCIO")
    return {int(x) for x in v.split(",") if x.strip()}


def installa_guardia_m14(M14, M7, PN, modo: str, run_chiuse: set, info_esteso: dict | None, C) -> dict:
    """La guardia di M14 per l'apertura estesa (piano 4.3), come involucro di apri_run (vedi la testata).
    Torna lo stato dell'involucro (per le prove)."""
    originale_vietato = M14.vietato
    originale_apri_run = M14.apri_run
    test_div = {str(x) for x in PN.numeri(PN.TEST)}
    chiusi_prova = {str(x) for x in blocchi_chiusi_di_prova(modo)}
    stato = {"concessioni": 0, "rifiuti": 0, "modo": modo}
    corrente = {"dataset": None}

    def run_di(nome: str) -> str:
        for suff in ("__pre", "__test"):
            if nome.endswith(suff):
                return nome[: -len(suff)]
        return nome

    def del_test_divisione(nome: str) -> bool:
        """Il numero fra quelli del test della divisione (unione sulle macchine) e, con la macchina del manifest
        del dataset, il ruolo test_divisione (perimetro_nomi.vietato col gruppo TEST): un blocco di sviluppo di
        un'altra macchina con lo stesso numero non si rifiuta, come nell'originale."""
        if M7.blocco_di(nome) not in test_div:
            return False
        if corrente["dataset"] is None:                         # fuori da apri_run (solo le prove): il numero basta,
            return True                                         # senza cercare il nome nei manifest di altri dataset
        return PN.vietato(run_di(nome), PN.TEST, corrente["dataset"])

    def concessa(nome: str) -> bool:
        if modo != "sigillo":
            return False
        run = run_di(nome)
        if run not in run_chiuse:
            return False
        import perimetro as PER                                # noqa: PLC0415
        s = os.environ.get("SIGILLO_LANCIO", "")
        if not s:
            raise SystemExit("guardia di M14: SIGILLO_LANCIO non impostata")
        PER.verifica_sigillo(s)
        C.richiedi_estesa_in_corso(info_esteso)
        return True

    def vietato_copia(nome: str) -> str:
        motivo = originale_vietato(nome)
        b = M7.blocco_di(nome)
        if b in chiusi_prova and motivo != "navigazione":
            motivo = "sigillata"
        if motivo == "navigazione":
            return motivo
        if motivo == "sigillata" or del_test_divisione(nome):
            if concessa(nome):
                stato["concessioni"] += 1
                return ""
            stato["rifiuti"] += 1
            return motivo or "test_divisione"
        return motivo

    def apri_run_copia(stato_m, dataset, protocollo, run):
        prima = M14.vietato
        corrente["dataset"] = dataset
        M14.vietato = vietato_copia
        try:
            return originale_apri_run(stato_m, dataset, protocollo, run)
        finally:
            M14.vietato = prima

    M14.apri_run = apri_run_copia
    stato.update(vietato_copia=vietato_copia, originale_vietato=originale_vietato,
                 originale_apri_run=originale_apri_run, corrente=corrente)
    return stato


# ---------------------------------------------------------------- contesto e punteggio di un seme
def contesto(EM, nucleo, mec, dataset: Path, giudicate: list, pozzo: list, out: Path, nome_modello: str, seme,
             fold_di: dict, sigillate: str):
    """Il Ctx che _metro_pozzo_e_file vuole, come esegui_meccanismi.prepara (copia di _contesto di
    SN/modifica/punteggia_salvato.py:46-86 con le sigillate come parametro: «fuori» in prova, «solo_test» col
    sigillo, che nucleo.carica_accensioni concede solo con SIGILLO_LANCIO verificato, nucleo.py:515-516)."""
    add = sorted({fold_di[r] for r in pozzo})
    giu = sorted({fold_di[r] for r in giudicate})
    if set(add) & set(giu):
        raise Fermo(2, "accensioni sia del pozzo sia giudicate")
    banco = nucleo.carica_accensioni(dataset, sigillate=sigillate)
    acc_di_sessione, sess_acc, run_acc = {}, {}, {}
    for a in banco.accensioni:
        sess_acc[a.nome] = set(a.sessioni())
        run_acc[a.nome] = set(a.run)
        for s in a.sessioni():
            acc_di_sessione[s] = a.nome
    nel_banco = set().union(*run_acc.values()) if run_acc else set()
    if any(r not in nel_banco for r in list(giudicate) + list(pozzo)):
        raise Fermo(2, f"run non nel banco delle accensioni (sigillate {sigillate!r})")

    def _sessioni(accs):
        return set().union(*(sess_acc.get(x, set()) for x in accs)) if accs else set()

    def _run(accs):
        return set().union(*(run_acc.get(x, set()) for x in accs)) if accs else set()

    ctx = EM.Ctx(mec=mec, dataset=dataset, protocollo="P0", protocolli_chiesti=["P0"], out=out,
                 semi=[seme], run=sorted(giudicate), fold_di=fold_di, bersaglio_di={}, fold_addestramento=add,
                 fold_taratura=[], fold_giudicati=giu, fold_sigillati=[], conta={}, iper={}, fold_pozzo=add,
                 fold_tarate=add, run_pozzo=sorted(pozzo), run_taratura=sorted(pozzo),
                 acc_di_sessione=acc_di_sessione,
                 baseline_di_acc={a.nome: tuple(a.baseline) for a in banco.accensioni},
                 macchina_di_acc={a.nome: a.macchina for a in banco.accensioni})
    ctx.ammesse = {"adattamento": (_sessioni(add), _run(add)), "taratura": (_sessioni(add), _run(add)),
                   "giudizio": (_sessioni(giu), _run(giu))}
    ctx.metro = "v2"
    ctx.nome_modello = nome_modello
    return ctx


def punteggia_semi(K, salvati: list, giudicate: list, pozzo: list, dataset: Path, fold_di: dict, lavoro: Path,
                   nome_modello: str, sigillate: str, giudicate_in_campione: bool = False, forzati: dict | None = None,
                   dispositivo: str = "auto"):
    """Per ogni seme: carica, punteggia le giudicate (sotto la sorveglianza «giudizio», come _esegui_adattatore),
    poi esegui_meccanismi._metro_pozzo_e_file (pozzo e baseline) e lavoratore._lancio_insieme sui semi.
    giudicate_in_campione: solo per il file di sviluppo (sviluppo_sn.py), le giudicate sono run d'addestramento e si
    punteggiano col gancio POZZO_METRO acceso; le loro righe si buttano."""
    EM, LV, SNS, M7 = K["EM"], K["LV"], K["SNS"], K["M7"]
    C = K["C"]
    forzati = forzati or {}
    infos = [SNS.leggi(f)[1] for f in salvati]
    mec = EM.REGISTRO[infos[0]["meccanismo"]]
    M = importlib.import_module(mec.modulo)
    M7.BORDI = True                                            # esegui_meccanismi.main col metro (righe 3393-3396)
    parti, dettagli = [], {}
    M14 = sys.modules.get("M14_rete_condivisa")
    for f, info in zip(salvati, infos):
        seme = int(info["seme"])
        out = lavoro / f"s{seme}"
        if out.exists():
            raise Fermo(2, f"{out} esiste gia': i file di lavoro non si cancellano e non si riscrivono")
        out.mkdir(parents=True)
        M7.FINESTRE_LETTE.clear()                              # un seme come un processo del lancio
        stato, _ = SNS.carica(f, M, dispositivo)
        ctx = contesto(EM, K["nucleo"], mec, dataset, giudicate, pozzo, out, info["modello"], seme, fold_di, sigillate)
        risultati = {}
        t0 = time.time()
        if giudicate_in_campione and M14 is not None:
            M14.POZZO_METRO = True
        try:
            with EM._Sorveglianza(ctx, "giudizio"):
                for r in ctx.run:
                    try:
                        if r in forzati:
                            C.solleva_forzato(forzati[r])
                        risultati[r] = M.punteggia_run(stato, dataset, "P0", r)
                    except Exception as e:                     # noqa: BLE001  (come _esegui_adattatore)
                        risultati[r] = {"run": r, "esito": f"{type(e).__name__}: {e}", "tabella": None,
                                        "contatori": {}, "sessioni_lette": []}
        finally:
            if M14 is not None:
                M14.POZZO_METRO = False
        m = EM._metro_pozzo_e_file(ctx, seme, M, stato, risultati)
        parti.append(LV._lancio_leggi(Path(m["file"])))
        disp = stato.get("dispositivo")
        dettagli[str(seme)] = {"salvato": str(f), "salvato_sha256": sha256(f), "file_grezzo": m["file"],
                               "file_grezzo_sha256": sha256(m["file"]), "secondi": round(time.time() - t0, 2),
                               "dispositivo": str(disp), "scheda": scheda(disp),
                               "esiti_giudicate": {r: str(risultati[r].get("esito"))[:300] for r in ctx.run},
                               "run_senza_punteggio": m["run_senza_punteggio"],
                               "run_senza_finestre": m["run_senza_finestre"], "base_mancanti": m["base_mancanti"]}
    d = LV._lancio_insieme(parti)
    return d, dettagli, infos, M


def scheda(dispositivo) -> str:
    if str(dispositivo).startswith("cuda"):
        import torch                                           # noqa: PLC0415
        return f"{torch.cuda.get_device_name(0)} torch {torch.__version__}"
    return "cpu"


# ---------------------------------------------------------------- righe e unione
def chiavi(d) -> list:
    return list(zip(np.asarray(d["run"]).astype(str), np.asarray(d["ruolo"]).astype(str),
                    np.asarray(d["window_id"]).astype(np.int64).tolist()))


def bit_uguali(a, b) -> np.ndarray:
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return np.zeros(a.shape[0] if a.ndim else 1, bool)
    v = {np.dtype("float64"): np.int64, np.dtype("float32"): np.int32}[a.dtype]
    return (a.view(v) == b.view(v)) | (np.isnan(a) & np.isnan(b))


def componi(pezzi: list, ordina: bool) -> dict:
    """Le righe scelte di piu' file (pezzi = [(d, maschera)]) in un file solo: nodi = unione ordinata (un pezzo
    solo: i suoi nodi, nel suo ordine), punteggio_nodi NaN dove il nodo non c'e', stesso dtype dei pezzi; con
    ordina le righe in ordine di (run, ruolo, window_id) come lavoratore._lancio_insieme, senza ordina nell'ordine
    dei pezzi. Una chiave ripetuta ferma."""
    con_nodi = [("nodi" in d and "punteggio_nodi" in d) for d, _ in pezzi]
    if any(con_nodi) and not all(con_nodi):
        raise Fermo(2, "unione: un pezzo ha i punteggi per nodo e un altro no")
    if len(pezzi) == 1:
        nodi = [str(x) for x in pezzi[0][0].get("nodi", [])]
    else:
        nodi = sorted({str(x) for d, _ in pezzi for x in d.get("nodi", [])})
    col = {n: j for j, n in enumerate(nodi)}
    tipi = {np.asarray(d["punteggio_nodi"]).dtype for d, _ in pezzi} if all(con_nodi) else set()
    if len(tipi) > 1:
        raise Fermo(2, f"unione: punteggi per nodo con tipi diversi {tipi}")
    run, ruolo, wid, pt, pn = [], [], [], [], []
    for d, m in pezzi:
        m = np.asarray(m, bool)
        run.append(np.asarray(d["run"]).astype(str)[m])
        ruolo.append(np.asarray(d["ruolo"]).astype(str)[m])
        wid.append(np.asarray(d["window_id"]).astype(np.int64)[m])
        pt.append(np.asarray(d["punteggio"]).astype(np.float64)[m])
        if tipi:
            dt = next(iter(tipi))
            P = np.full((int(m.sum()), len(nodi)), np.nan, dtype=dt)
            nd = [str(x) for x in d["nodi"]]
            if nd:
                P[:, [col[n] for n in nd]] = np.asarray(d["punteggio_nodi"])[m]
            pn.append(P)
    out = dict(run=np.concatenate(run), ruolo=np.concatenate(ruolo), window_id=np.concatenate(wid),
               punteggio=np.concatenate(pt))
    if tipi:
        out["nodi"] = np.asarray(nodi, dtype=str) if nodi else np.array([], dtype="<U1")
        out["punteggio_nodi"] = np.concatenate(pn)
    k = chiavi(out)
    if len(set(k)) != len(k):
        raise Fermo(2, "unione: chiavi (run, ruolo, window_id) ripetute")
    if ordina:
        o = np.lexsort((out["window_id"], out["ruolo"], out["run"]))
        for x in ("run", "ruolo", "window_id", "punteggio", "punteggio_nodi"):
            if x in out:
                out[x] = out[x][o]
    return out


def confronta_righe(A: dict, mA, B: dict, mB) -> dict:
    """Le righe mA di A contro le righe mB di B, allineate sulla chiave: stesse chiavi, punteggio al bit, punteggi
    per nodo al bit per nome (un nodo presente da una parte sola deve essere tutto NaN sulle righe confrontate)."""
    kA = [k for k, x in zip(chiavi(A), mA) if x]
    kB = [k for k, x in zip(chiavi(B), mB) if x]
    out = dict(righe_a=len(kA), righe_b=len(kB), stesse_chiavi=set(kA) == set(kB))
    if not out["stesse_chiavi"]:
        out.update(solo_a=len(set(kA) - set(kB)), solo_b=len(set(kB) - set(kA)), uguale_al_bit=False)
        return out
    iA = np.nonzero(mA)[0]
    posB = {k: i for k, i in zip(kB, np.nonzero(mB)[0])}
    iB = np.array([posB[k] for k in kA], dtype=int)
    u = bit_uguali(np.asarray(A["punteggio"], np.float64)[iA], np.asarray(B["punteggio"], np.float64)[iB])
    out["punteggi_diversi"] = int((~u).sum())
    nA = [str(x) for x in A.get("nodi", [])]
    nB = [str(x) for x in B.get("nodi", [])]
    PA = np.asarray(A["punteggio_nodi"])[iA] if nA else None
    PB = np.asarray(B["punteggio_nodi"])[iB] if nB else None
    comuni = sorted(set(nA) & set(nB))
    cA, cB = {n: j for j, n in enumerate(nA)}, {n: j for j, n in enumerate(nB)}
    celle = 0
    if comuni:
        a = PA[:, [cA[n] for n in comuni]]
        b = PB[:, [cB[n] for n in comuni]]
        if a.dtype != b.dtype:
            out["tipi_nodi"] = [str(a.dtype), str(b.dtype)]
            celle = int(a.size)
        else:
            celle = int((~bit_uguali(a.reshape(-1), b.reshape(-1))).sum())
    out["celle_di_nodo_diverse"] = celle
    out["nodi_solo_a_non_nan"] = int(np.isfinite(PA[:, [cA[n] for n in sorted(set(nA) - set(nB))]]).sum()) \
        if PA is not None and set(nA) - set(nB) else 0
    out["nodi_solo_b_non_nan"] = int(np.isfinite(PB[:, [cB[n] for n in sorted(set(nB) - set(nA))]]).sum()) \
        if PB is not None and set(nB) - set(nA) else 0
    out["nodi_a"], out["nodi_b"], out["nodi_comuni"] = len(nA), len(nB), len(comuni)
    out["uguale_al_bit"] = (out["punteggi_diversi"] == 0 and celle == 0 and out["nodi_solo_a_non_nan"] == 0
                            and out["nodi_solo_b_non_nan"] == 0)
    return out


def ruoli(d, quali) -> np.ndarray:
    return np.isin(np.asarray(d["ruolo"]).astype(str), list(quali))


# ---------------------------------------------------------------- classificazione delle run non punteggiate
def classifica_esito(testo: str, C) -> str:
    """«dato» (errore di dato: la run esce), «modello» (il meccanismo non punteggia: la run esce), «ferma»."""
    t = str(testo)
    if " non letta coi bordi: " in t:
        t = t.split(" non letta coi bordi: ", 1)[1]
    tipo = t.split(":", 1)[0].strip()
    if C.e_errore_di_dato_dal_testo(t):
        return "dato"
    if any(t.startswith(g) for g in ESITI_CHE_FERMANO) or tipo in TIPI_CHE_FERMANO:
        return "ferma"
    if tipo.endswith("Error") or tipo.endswith("Exception") or tipo.endswith("Violata"):
        return "ferma"
    return "modello"


def run_non_punteggiate(dettagli: dict, richieste: list, C) -> tuple[dict, dict, dict]:
    """Le run richieste che un seme non ha punteggiato, unite sui semi: (escono, fermano, tenute_senza_punteggio).
    Escono (regola 7.12): un errore di dato, o una run senza nessuna riga. Fermano: guardia, I/O, memoria, errore non
    riconosciuto. Tenute senza punteggio: il meccanismo si astiene con un esito suo (per esempio M14
    «riferimento_corto»), la run ha le sue righe con punteggio NaN, come nel file del lancio."""
    escono, fermano, tenute = {}, {}, {}
    rich = set(richieste)
    for seme, det in sorted(dettagli.items()):
        for fonte in ("run_senza_finestre", "run_senza_punteggio"):
            for chiave, motivo in det[fonte].items():
                r, ruolo = chiave.rsplit("/", 1)
                if ruolo != "giudicata" or r not in rich:
                    continue
                c = classifica_esito(motivo, C)
                testo = f"seme {seme}: [{c}] {str(motivo)[:280]}"
                if c == "ferma":
                    fermano.setdefault(r, testo)
                elif c == "dato" or fonte == "run_senza_finestre":
                    escono.setdefault(r, testo)
                else:
                    tenute.setdefault(r, testo)
    for r in list(tenute):
        if r in escono or r in fermano:
            del tenute[r]
    return escono, fermano, tenute


# ---------------------------------------------------------------- info del file
def info_del_file(spec: dict, ds: str, rip: int, modo: str, d: dict, rias: dict, sv: dict, gruppo: dict,
                  dettagli: dict, richieste: list, escono: dict, ref: dict, dev_sha: str | None, assegnazione: str,
                  imp_codice: dict, moduli: dict, dataset: Path, tenute_nan: dict | None = None) -> dict:
    info_br = dict(d["info"])
    info = {k: info_br.get(k) for k in ("braccio", "modello_harness", "scalare", "scalare_base", "attribuzione",
                                        "punteggio_nodo", "punteggio_nodo_esatto", "attribuzione_versione",
                                        "rappresentazione", "bordi", "insieme_semi", "passo") if k in info_br}
    # i campi d'identita' del file del lancio della stessa configurazione (metro_lancio.CHIAVI_IDENTITA)
    for k, v in ref["campi_identita"].items():
        info[k] = v
    semi = rias["semi"] if spec["meccanismo"] == "M14" else [None]
    punteggiate = sorted(set(richieste) - set(escono))
    sha_salvati = {str(s): det["salvato_sha256"] for s, det in sorted(dettagli.items())}
    info.update(
        firma=f"{VERSIONE}|{spec['configurazione']}|{ds}|r{rip}|{gruppo['insieme']}|{modo}",
        protocollo="P0", tenuta=True, giudizio=None, dataset=str(dataset),
        seme=(semi[0] if len(semi) == 1 else "ins:" + ",".join(str(s) for s in semi)), semi=semi, ripetizione=rip,
        supervisionato=spec["supervisionato"], adattato_sulla_run=False, modo_lancio=("supervisionato" if
                                                                                      spec["supervisionato"] else
                                                                                      "addestrato"),
        stadio=("punteggio dal salvato, apertura estesa" if modo == "sigillo" else "punteggio dal salvato, prova"),
        sha256_assegnazione=sv["sha256_assegnazione"], assegnazione_file=assegnazione,
        assegnazione_sha256_file=sv["assegnazione_sha256_file"], k_fold=sv["k"],
        fold_addestramento=list(rias["fold"]), fold_giudicati=sorted(set(range(sv["k"])) - set(rias["fold"])),
        run_giudicate=punteggiate, run_pozzo=([] if spec["supervisionato"] else list(rias["run_usate"])),
        fold_accensioni={a: f"{m}:{f}" for a, (m, f) in sv["accensioni"].items()},
        d3_escluse=list(rias["d3_escluse"]),
        modello_sha256=hashlib.sha256("|".join(f"{s}:{h}" for s, h in sha_salvati.items()).encode()).hexdigest(),
        modelli_sha256=sha_salvati, file_sviluppo_sha256=dev_sha,
        punteggio_dal_salvato=dict(versione=VERSIONE, modulo=str(Path(__file__).resolve()),
                                   sha256_modulo=sha256(__file__), modo=modo, voce=spec["voce"],
                                   configurazione=spec["configurazione"], regola_della_voce=spec.get("regola"),
                                   voci_estese_sha256=spec.get("voci_estese_sha256"), insieme=gruppo["insieme"],
                                   gruppo_del_registro=gruppo["gruppo"], registro=str(REGISTRO_MODELLI),
                                   sha256_registro=sha256(REGISTRO_MODELLI), tutti_i_fold=rias["tutti_i_fold"],
                                   run_usate_per_imparare=len(rias["run_usate"]),
                                   accensioni_addestramento=len(rias["accensioni_addestramento"]),
                                   impronte_codice_del_salvato=imp_codice, moduli_caricati=moduli,
                                   identita_del_lancio=ref["identita"], file_del_lancio_di_riferimento=ref["file"],
                                   semi=dettagli, run_non_punteggiate=escono,
                                   run_tenute_senza_punteggio=tenute_nan or {}),
        info_braccio=info_br)
    return info


# ---------------------------------------------------------------- la funzione principale
def esegui(a) -> int:
    t0 = time.time()
    out, f_esito = Path(a.out).resolve(), Path(a.esito).resolve()
    lavoro = out.with_name(out.stem + "__lavoro")
    for p in (out, f_esito, lavoro):
        if p.exists():
            raise Fermo(2, f"{p} esiste gia': non si riscrive e non si cancella")
    if a.modo == "sigillo" and a.voci and Path(a.voci).resolve() != importa_comune().VOCI_ESTESE.resolve():
        raise Fermo(2, "--voci vale solo in prova: col sigillo la tabella e' AE/voci_estese.json")
    spec, sha_voci = spec_della_voce(a.voce, a.voci)
    if a.dataset not in spec["dataset"] or a.ripetizione not in spec["ripetizioni"]:
        raise Fermo(2, f"voce {a.voce} ({spec['configurazione']}): {a.dataset} r{a.ripetizione} non previsti")
    modo = a.modo
    info_esteso = None
    if modo == "prova":
        if os.environ.get("SIGILLO_LANCIO"):
            raise Fermo(2, "in prova SIGILLO_LANCIO non deve essere impostata: nessuna sigillata si apre in prova")
        if a.sigillo_esteso:
            raise Fermo(2, "--sigillo vale solo in sigillo")
    else:
        # RAMO DELL'APERTURA ESTESA: scritto e riletto nel pacchetto 6, mai eseguito nelle prove
        if a.senza_d3_in_prova or a.insieme not in (None, "fa0-1-2-3-4"):
            raise Fermo(2, "--senza-d3-in-prova e --insieme valgono solo in prova")
        if os.environ.get("TEST_ESTESO_FORZA_FALLIMENTO") or os.environ.get("TEST_FINALE_FORZA_FALLIMENTO"):
            raise Fermo(2, "i fallimenti forzati valgono solo in prova")
        if os.environ.get(ENV_CHIUSI_DI_PROVA):
            raise Fermo(2, f"{ENV_CHIUSI_DI_PROVA} vale solo in prova")
        for k in ("PERIMETRO_PROVA", "APERTURE_TEST_FINALE", "REGISTRO_LANCIO", "PERIMETRO_ACCENSIONI"):
            if os.environ.get(k):
                raise Fermo(2, f"{k} impostata: col sigillo si lavora nell'ambiente dell'apertura")
        if not a.sigillo_esteso:
            raise Fermo(2, "in sigillo serve --sigillo (SIGILLO_ESTESO.json)")
        s_l = os.environ.get("SIGILLO_LANCIO")
        if s_l and Path(s_l).resolve() != Path(a.sigillo_esteso).resolve():
            raise Fermo(2, "SIGILLO_LANCIO diverso da --sigillo")
    richieste = leggi_elenco(a.run_elenco)

    C, EM, LV, nucleo, SNS, M7 = importa_codice()
    K = dict(C=C, EM=EM, LV=LV, nucleo=nucleo, SNS=SNS, M7=M7)
    import perimetro as PER                                    # noqa: PLC0415
    import perimetro_nomi as PN                                # noqa: PLC0415
    import train_all                                           # noqa: PLC0415
    if modo == "sigillo":
        # il sigillo esteso porta le due chiavi di perimetro.verifica_sigillo (piano 2.4): e' anche SIGILLO_LANCIO,
        # che il driver mette ai figli o che si mette qui, dopo le verifiche (come punteggia_bt.py del pacchetto 5)
        info_esteso = C.verifica_sigillo_esteso(a.sigillo_esteso)
        C.richiedi_estesa_in_corso(info_esteso)
        sha_reg = sha256(REGISTRO_MODELLI)
        if sha_reg != ((info_esteso.get("test_esteso") or {}).get("modelli") or {}).get(REGISTRO_MODELLI.name):   # R2
            raise Fermo(2, f"{REGISTRO_MODELLI} (sha256 {sha_reg[:12]}) non e' la voce {REGISTRO_MODELLI.name} dei "
                           "modelli del sigillo esteso")
        os.environ["SIGILLO_LANCIO"] = str(Path(a.sigillo_esteso).resolve())
        info_sig = PER.verifica_sigillo(os.environ["SIGILLO_LANCIO"])
        if info_sig["sha256_selezione_fissata"] != info_esteso["sha256_selezione_fissata"]:
            raise Fermo(2, "SIGILLO_LANCIO e sigillo esteso con selezioni diverse")
        assegnazione = str(C.ASS)
    else:
        assegnazione = os.environ.get("BANCO_ASSEGNAZIONE") or str(C.ASS)
    dataset = C.cartella_dataset(a.dataset)
    sv = nucleo.sviluppo_lancio(dataset, assegnazione)
    if sv["sha256_assegnazione"] != SHA_ASSEGNAZIONE:
        raise Fermo(2, f"assegnazione {sv['sha256_assegnazione'][:12]} diversa da quella del lancio")
    fold_di = train_all.carica_fold(dataset)
    acc_richieste = set()
    for r in richieste:
        if r not in fold_di:
            raise Fermo(2, "una run richiesta non sta in folds.json")
        acc_richieste.add(fold_di[r])

    reg = carica_registro()
    controlla_registro_v3(reg, spec, sha_voci)
    gruppo = scegli_insieme(reg, spec, a.dataset, a.ripetizione, modo, acc_richieste, a.insieme, a.senza_d3_in_prova)
    salvati = [controlla_file_registrato(s, f"salvato seme {s['seme']}") for s in gruppo["salvati"]]
    infos = [SNS.leggi(f)[1] for f in salvati]
    rias = controlla_salvati(infos, spec, a.dataset, a.ripetizione, modo, sv, a.senza_d3_in_prova)
    if set(gruppo["accensioni_addestramento"]) != set(rias["accensioni_addestramento"]):
        raise Fermo(2, "registro e salvato non concordano sulle accensioni d'addestramento")
    tenute_test = {}
    if modo == "sigillo":
        tenute_test, _fuori = C.run_del_test(dataset, "P0")
    controlla_richieste(richieste, modo, sv, rias, fold_di, dataset, tenute_test, PN)

    dev = None
    dev_sha = None
    if not spec["supervisionato"]:
        if not gruppo.get("file_sviluppo"):
            raise Fermo(2, "manca il file di sviluppo di questo salvato nel registro")
        f_dev = controlla_file_registrato(gruppo["file_sviluppo"], "file di sviluppo")
        dev_sha = sha256(f_dev)
        dev = C.carica_npz(f_dev)
        if dev["info"].get("modelli_sha256") != {str(s["seme"]): s["sha256"] for s in gruppo["salvati"]}:
            raise Fermo(2, "il file di sviluppo non e' dei salvati scelti")
    forzati = C.fallimenti_forzati(spec["configurazione"], "P0", a.dataset) if modo == "prova" else {}

    mec = EM.REGISTRO[spec["meccanismo"]]
    M = importlib.import_module(mec.modulo)
    imp_codice = {}
    for i in infos:
        imp_codice = controlla_codice_del_salvato(i, M)
    stato_guardia = None
    if spec["meccanismo"] == "M14":
        stato_guardia = installa_guardia_m14(M, M7, PN, modo, set(richieste), info_esteso, C)
        if modo == "sigillo":
            import torch                                       # noqa: PLC0415
            if not torch.cuda.is_available():
                raise Fermo(2, "M14 in sigillo: il file di sviluppo e' su GPU, serve la GPU")
    # pozzo: M14 tutte le run d'addestramento (righe rifatte e confrontate col file di sviluppo); M12 una run sola,
    # che _metro_pozzo_e_file vuole e le cui righe un supervisionato butta (lavoratore.py:3030-3031)
    pozzo = list(rias["run_usate"]) if not spec["supervisionato"] else [rias["run_usate"][0]]
    sigillate = "solo_test" if modo == "sigillo" else "fuori"
    d, dettagli, _infos, _M = punteggia_semi(K, salvati, richieste, pozzo, dataset, fold_di, lavoro, spec["modello"],
                                              sigillate, forzati=forzati)
    moduli = controlla_moduli_caricati()
    escono, fermano, tenute_nan = run_non_punteggiate(dettagli, richieste, C)
    esito = dict(scritto=VERSIONE, voce=spec["voce"], configurazione=spec["configurazione"], regola=spec["regola"],
                 classe=spec["classe"], voci_estese=str(Path(a.voci or importa_comune().VOCI_ESTESE).resolve()),
                 voci_estese_sha256=sha_voci, lista_sha256=importa_comune().SHA_LISTA, dataset=a.dataset,
                 ripetizione=a.ripetizione, modo=modo, insieme=gruppo["insieme"], gruppo=gruppo["gruppo"],
                 run_richieste=len(richieste), run_non_punteggiate=escono, run_che_fermano=fermano,
                 run_tenute_senza_punteggio=tenute_nan,
                 salvati={str(i["seme"]): sha256(f) for i, f in zip(infos, salvati)},
                 file_sviluppo_sha256=dev_sha, registro_sha256=sha256(REGISTRO_MODELLI),
                 impronte_codice_del_salvato=imp_codice, moduli_caricati=moduli,
                 guardia_m14=({k: v for k, v in stato_guardia.items() if not callable(v)} if stato_guardia else None),
                 dispositivo={s: det["scheda"] for s, det in dettagli.items()}, lavoro=str(lavoro))
    if fermano:
        esito.update(esito="fermo", codice=4, motivo="run richieste non punteggiate per un motivo che ferma",
                     secondi=round(time.time() - t0, 1))
        f_esito.write_text(json.dumps(esito, indent=1, ensure_ascii=False, default=str) + "\n")
        return 4
    tieni_rich = ruoli(d, ("giudicata", "giudicata_base")) & np.isin(np.asarray(d["run"]).astype(str),
                                                                     sorted(set(richieste) - set(escono)))
    if dev is not None:
        # le righe di sviluppo rifatte contro il file di sviluppo, al bit
        cf = confronta_righe(d, ruoli(d, ("pozzo", "pozzo_base")), dev, np.ones(len(dev["run"]), bool))
        esito["sviluppo_rifatto_contro_file_di_sviluppo"] = cf
        if dev["info"].get("scheda") and any(det["scheda"] != dev["info"]["scheda"] for det in dettagli.values()):
            cf["scheda_diversa"] = [dev["info"]["scheda"], [det["scheda"] for det in dettagli.values()]]
            cf["uguale_al_bit"] = False
        if not cf["uguale_al_bit"]:
            esito.update(esito="fermo", codice=3, motivo="righe di sviluppo rifatte diverse dal file di sviluppo",
                         secondi=round(time.time() - t0, 1))
            f_esito.write_text(json.dumps(esito, indent=1, ensure_ascii=False, default=str) + "\n")
            return 3
        fin = componi([(dev, np.ones(len(dev["run"]), bool)), (d, tieni_rich)], ordina=True)
    else:
        fin = componi([(d, tieni_rich)], ordina=False)      # come ada_lancio: i nodi del file intero, righe tenute
    ref = reg["riferimenti_lancio"][f"{spec['voce']}|{a.dataset}|r{a.ripetizione}"]
    info = info_del_file(spec, a.dataset, a.ripetizione, modo, d, rias, sv, gruppo, dettagli, richieste, escono, ref,
                         dev_sha, assegnazione, imp_codice, moduli, dataset, tenute_nan)
    estranee = sorted(set(fin["run"].astype(str)) - set(sv["run"]) - set(richieste))
    if estranee:
        raise Fermo(2, f"{len(estranee)} run nel file che non sono ne' di sviluppo ne' richieste")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as h:                                 # mai sopra un file che c'e' gia'
        np.savez_compressed(h, run=fin["run"].astype(str), ruolo=fin["ruolo"].astype(str),
                            window_id=fin["window_id"].astype(np.int64), punteggio=fin["punteggio"].astype(np.float64),
                            info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)),
                            **({"nodi": fin["nodi"], "punteggio_nodi": fin["punteggio_nodi"]} if "nodi" in fin else {}))
    esito.update(esito="fatto", codice=0, out=str(out), out_sha256=sha256(out), righe=int(len(fin["run"])),
                 righe_delle_richieste=int(tieni_rich.sum()), run_punteggiate=len(set(richieste) - set(escono)),
                 secondi=round(time.time() - t0, 1))
    f_esito.write_text(json.dumps(esito, indent=1, ensure_ascii=False, default=str) + "\n")
    print(f"punteggia_sn: voce {spec['voce']} {a.dataset} r{a.ripetizione} {modo}: {out.name}, {esito['righe']} righe, "
          f"{esito['run_punteggiate']} run punteggiate su {len(richieste)}, {len(escono)} fuori", flush=True)
    return 0


def argomenti(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--voce", type=int, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ripetizione", type=int, required=True)
    ap.add_argument("--run-elenco", required=True, type=Path)
    ap.add_argument("--modo", choices=("prova", "sigillo"), required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--esito", required=True, type=Path)
    ap.add_argument("--sigillo", "--sigillo-esteso", dest="sigillo_esteso", default=None,
                    help="solo sigillo: SIGILLO_ESTESO.json (verificato, e messo in SIGILLO_LANCIO se manca)")
    ap.add_argument("--insieme", default=None, help="solo prova: l'insieme di fold del salvato (per esempio fa1-2-3-4)")
    ap.add_argument("--senza-d3-in-prova", action="store_true",
                    help="solo prova: il salvato di M12 su L_tre senza D3 (confronto col file del lancio)")
    ap.add_argument("--voci", default=None, help="solo prova: un'altra tabella delle voci (sha256 fissato comunque)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    """Codici: 0 fatto; 2 controllo; 3 righe di sviluppo diverse; 4 run che fermano; 5 errore non previsto."""
    a = argomenti(argv)
    try:
        return esegui(a)
    except Fermo as e:
        print(f"punteggia_sn: FERMO ({e.codice}): {e.motivo}", file=sys.stderr, flush=True)
        scrivi_esito_fermo(a, dict(esito="fermo", codice=e.codice, motivo=e.motivo))
        return e.codice
    except SystemExit as e:                    # riallineamento v3, punto 4: un controllo di comune_esteso
        if not isinstance(e.code, str):
            raise
        print(f"punteggia_sn: FERMO (2): {e.code}", file=sys.stderr, flush=True)
        scrivi_esito_fermo(a, dict(esito="fermo", codice=2, motivo=e.code))
        return 2
    except Exception as e:                                     # noqa: BLE001
        import traceback                                       # noqa: PLC0415
        traceback.print_exc()
        scrivi_esito_fermo(a, dict(esito="errore", codice=5, tipo=type(e).__name__, motivo=str(e)[:500]))
        return 5


def scrivi_esito_fermo(a, d: dict) -> None:
    f = Path(a.esito)
    if f.exists():
        return
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(scritto=VERSIONE, voce=a.voce, dataset=a.dataset, ripetizione=a.ripetizione,
                                     modo=a.modo, **d), indent=1, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(main())
