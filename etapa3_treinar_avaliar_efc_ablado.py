# -*- coding: utf-8 -*-
"""
=========================================================================================
ETAPA 3 (ESTUDO DE ABLAÇÃO) — TREINAMENTO E AVALIAÇÃO DO EFC COM 5 ATRIBUTOS
(SEM `src_subnet24_enc`, `dst_subnet24_enc` E `svc_port_bucket_enc`)
ARQUITETURA 100% OUT-OF-CORE EM CHUNKS (BAIXO CONSUMO DE MEMÓRIA RAM PARA WSL 8–12 GB)
=========================================================================================
Ambiente Miniconda esperado: `conda activate EFC_Datasense` (ou `conda activate EFC`)
Pacote oficial instalado: `https://github.com/EnergyBasedFlowClassifier/EFC-package`
  (`import efc` / `from efc import EnergyBasedFlowClassifier`)

O QUE ESTE ARQUIVO FAZ (ETAPA 3 — CENÁRIO ABLADO):
  1. Reutiliza diretamente os blocos pré-processados pela Etapa 1
     (`etapa1_preprocessar_dataset_yaf.py`) em `<output_dir>/_tmp_chunks/`, sem alterar
     nenhum artefato da Etapa 1 ou da Etapa 2;
  2. Organiza cronologicamente os fluxos benignos em `T1` (50%), `T2` (25%) e `T3` (25%)
     e divide cada cenário de ataque em `T2` (primeiros 50%) e `T3` (segundos 50%);
  3. Ajusta sobre `T1` (100% benigno) a winsorização superior de 1% ($P_{99}$) em `duration`
     e a discretização híbrida (`n_bins = 30`: `bin = 0` isolado + até `29` quantis positivos,
     `0..29`), salvando os cortes em `<output_dir>/discretization_ablado.json` e removendo os
     3 atributos de contexto de porta e sub-rede (`svc_port_bucket_enc`, `src_subnet24_enc`,
     `dst_subnet24_enc`), mantendo **5 atributos finais**:
     `bytes_bin` (até 30), `packets_bin` (até 30), `duration_bin` (até 30), `proto_enc` (3) e
     `direction_enc` (9);
  4. Treina o classificador oficial `EnergyBasedFlowClassifier(n_bins=30, cutoff_quantile=0.95,
     pseudocounts=0.5)` exclusivamente sobre os 5 atributos ablados de `T1` (`base_class=0`,
     `categorical_columns=[0, 1, 2, 3, 4]`), preservando intactas as cardinalidades reais
     (`max_bin_ = np.max(X) + 1`, esperado `30`);
  5. Calcula as energias em chunks (`batch_size`) via caminho rápido Cython (`_compute_energy`,
     com fallback automático para `clf.predict`), calibra o limiar operacional $\tau_{\text{cal}}$
     em `T2` ($q \in [0,900; 0,999]$, passo $0,001$) e avalia prospectivamente em `T3`;
  6. Exporta todos os artefatos da Etapa 3 nos diretórios/arquivos com sufixo `_ablado`:
     - `<output_dir>/discretization_ablado.json`
     - `<output_dir>/T1_ablado.csv` (e opcionalmente `T2_ablado.csv`, `T3_ablado.csv`,
       `meta_ablado/labels/labels.csv`, `results_ablado/predictions_T2.csv`,
       `results_ablado/predictions_T3.csv`)
     - `<output_dir>/results_ablado/calibration_curve_T2.csv` (Tabela 4.5)
     - `<output_dir>/results_ablado/detection_by_attack.csv` (Tabela 4.8 consolidada)
     - `<output_dir>/results_ablado/energy_stats_by_class.csv` (Tabela 4.9)
     - `<output_dir>/results_ablado/energy_histograms_T2_T3.csv` + figuras PNG em
       `<output_dir>/results_ablado/figures/`
     - `<output_dir>/results_ablado/drift_benign_report.csv` (Tabela 4.10 — 5 features)
     - `<output_dir>/results_ablado/metrics_summary.json`
=========================================================================================
"""

import argparse
import gc
import inspect
import json
import math
import re
import shutil
import warnings
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Importação direta do pacote oficial EFC instalado no ambiente Conda
import efc
from efc import EnergyBasedFlowClassifier

warnings.filterwarnings("ignore")


# =========================================================================================
# 1. CONSTANTES GLOBAIS DO ESTUDO DE ABLAÇÃO (DINÂMICO VIA `ABLATED_REMOVED_FEATURES`)
# =========================================================================================

# Os 8 atributos candidatos completos da Tabela 4.4 (Oliveira, 2026)
ALL_8_EFC_FEATURES: List[str] = [
    "bytes_bin",
    "packets_bin",
    "duration_bin",
    "proto_enc",
    "svc_port_bucket_enc",
    "direction_enc",
    "src_subnet24_enc",
    "dst_subnet24_enc",
]

# Mapeamento das 3 features numéricas discretizadas para o respectivo campo em COMPACT_FLOW_DTYPE
NUMERICAL_BIN_TO_RAW_COL: Dict[str, str] = {
    "bytes_bin": "bytes",
    "packets_bin": "packets",
    "duration_bin": "duration",
}

# Atributos removidos neste estudo de ablação (basta alterar APENAS esta lista!)
ABLATED_REMOVED_FEATURES: List[str] = [
    "svc_port_bucket_enc",
    "src_subnet24_enc",
    "dst_subnet24_enc",
]


def get_active_efc_features(removed_features: Optional[List[str]] = None) -> List[str]:
    """
    Retorna dinamicamente a lista ordenada de atributos mantidos a partir de
    `ABLATED_REMOVED_FEATURES` (ou de `removed_features` informado por parâmetro).
    """
    rem_set = set(ABLATED_REMOVED_FEATURES if removed_features is None else removed_features)
    unknown = rem_set - set(ALL_8_EFC_FEATURES)
    if unknown:
        raise ValueError(
            f"Atributos desconhecidos em ABLATED_REMOVED_FEATURES: {sorted(unknown)}. "
            f"Valores válidos: {ALL_8_EFC_FEATURES}"
        )
    kept = [f for f in ALL_8_EFC_FEATURES if f not in rem_set]
    if not kept:
        raise ValueError("ABLATED_REMOVED_FEATURES não pode remover todos os 8 atributos!")
    return kept


# Lista de atributos finais mantidos (calculada automaticamente a partir de ABLATED_REMOVED_FEATURES)
FINAL_EFC_FEATURES: List[str] = get_active_efc_features()

GROUND_TRUTH_COLUMNS: List[str] = [
    "label",            # Nível 1: Rótulo binário (0 = benigno, 1 = malicioso)
    "attack_type",      # Nível 2: Tipo específico do ataque (ou "benign")
    "attack_category",  # Nível 2 (Macro): DDoS, DoS, Recon, Web, Bruteforce, MITM, Malware ou Benign
    "campaign",         # Nível 3: Janela/campanha de origem (benign_capture, concurrent_benign, attack_capture)
    "evidence",         # Nível 3: Evidência de correlação de IP que determinou o rótulo
    "source_file",      # Arquivo .txt de origem
]

COMPACT_FLOW_DTYPE = np.dtype([
    ("ts_ns", "<i8"),               # 8 bytes: timestamp em nanosegundos
    ("bytes", "<i8"),               # 8 bytes: oct + roct
    ("packets", "<i8"),             # 8 bytes: pkt + rpkt
    ("duration", "<f4"),            # 4 bytes: duration
    ("proto_enc", "i1"),            # 1 byte : 0..2
    ("svc_port_bucket_enc", "i1"),  # 1 byte : 0..50 (ignorado na Etapa 3 ablada)
    ("direction_enc", "i1"),        # 1 byte : 0..8
    ("src_subnet24_enc", "i1"),     # 1 byte : 0..6  (ignorado na Etapa 3 ablada)
    ("dst_subnet24_enc", "i1"),     # 1 byte : 0..6  (ignorado na Etapa 3 ablada)
    ("label", "i1"),                # 1 byte : 0 ou 1
    ("file_id", "<i2"),             # 2 bytes: índice do arquivo .txt de origem
    ("pad", "<i4"),                 # 4 bytes: alinhamento
])

DEFAULT_N_BINS: int = 30
DEFAULT_WINSOR_QUANTILE: float = 0.99
DEFAULT_PSEUDOCOUNT_ALPHA: float = 0.5
DEFAULT_CUTOFF_QUANTILE: float = 0.95
CALIBRATION_QUANTILE_MIN: float = 0.900
CALIBRATION_QUANTILE_MAX: float = 0.999
CALIBRATION_QUANTILE_STEP: float = 0.001

DEFAULT_CHUNK_SIZE: int = 25_000
DEFAULT_OUTPUT_DATASET_DIR: str = "dataset_efc_oliveira2026"


def get_current_rss_mb() -> float:
    """
    Retorna o uso atual de memória RAM física (RSS) do processo Python em MB no Linux/WSL.
    """
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


# =========================================================================================
# 2. CARREGAMENTO DO MANIFESTO DA ETAPA 1 E DISCRETIZAÇÃO HÍBRIDA (5 ATRIBUTOS ABLADOS)
# =========================================================================================

def repair_arp_ping_spoofing_in_tmp_chunks(tmp_dir: Path) -> bool:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Caso `_tmp_chunks/` já tenha sido gerado antes da correção do `arp-ping` (quando arquivos
    contendo 'recon' ou 'arp-ping' foram marcados com `has_ip_spoofing = True`), reverte e
    corrige a rotulação DIRETAMENTE sobre os binários temporários `file_XXXX_attack.bin`
    (usando `src_subnet24_enc == 5` / `dst_subnet24_enc == 5`), sem precisar reler nenhum
    arquivo `.txt` nem rodar a Etapa 1 novamente!
    """
    # Guarda de segurança: se o diretório de chunks da Etapa 1 não existir, nada há a reparar
    if not tmp_dir.exists():
        return False

    repaired_any = False
    # Laço sobre todos os arquivos de checkpoint `file_XXXX_done.json` produzidos pela Etapa 1
    for ckpt_path in sorted(tmp_dir.glob("file_*_done.json")):
        # Extrai o índice numérico do arquivo (file_id) usando expressão regular
        m_id = re.search(r"file_(\d+)_done\.json", ckpt_path.name)
        if not m_id:
            continue
        file_id = int(m_id.group(1))
        try:
            with open(ckpt_path, "r", encoding="utf-8") as jf:
                ckpt = json.load(jf)
        except Exception:
            # Pula checkpoints ilegíveis sem interromper o reparo dos demais arquivos
            continue

        rep = ckpt.get("report", {})
        src_lower = str(rep.get("source_file", "")).lower()
        # Condicional de detecção do bug antigo: se o arquivo for de reconhecimento / arp-ping
        # E estiver marcado erroneamente com `has_ip_spoofing == True`, executa o reparo in-place
        if ("recon" in src_lower or "arp-ping" in src_lower or "arp_ping" in src_lower) and rep.get("has_ip_spoofing") is True:
            a_bin = tmp_dir / f"file_{file_id:04d}_attack.bin"
            b_bin = tmp_dir / f"file_{file_id:04d}_benign.bin"
            if a_bin.exists():
                # Lê o arquivo binário de ataques e separa por máscara booleana:
                # Grupo 5 = Attackers (Extranet: 192.168.1.100 a 192.168.1.105)
                arr = np.fromfile(a_bin, dtype=COMPACT_FLOW_DTYPE)
                involved_extranet = (arr["src_subnet24_enc"] == 5) | (arr["dst_subnet24_enc"] == 5)
                arr_atk = arr[involved_extranet].copy()
                arr_ben = arr[~involved_extranet].copy()
                del arr

                # Se houver fluxos benignos concorrentes, marca label=0 e anexa em file_XXXX_benign.bin
                if len(arr_ben) > 0:
                    arr_ben["label"] = np.int8(0)
                    if b_bin.exists():
                        prev_b = np.fromfile(b_bin, dtype=COMPACT_FLOW_DTYPE)
                        arr_ben = np.concatenate([prev_b, arr_ben])
                    arr_ben.tofile(b_bin)
                n_b_new = int(b_bin.stat().st_size // COMPACT_FLOW_DTYPE.itemsize) if b_bin.exists() else 0

                # Se restarem fluxos de ataque reais, regrava file_XXXX_attack.bin; senão remove o arquivo
                if len(arr_atk) > 0:
                    arr_atk["label"] = np.int8(1)
                    arr_atk.tofile(a_bin)
                    n_a_new = len(arr_atk)
                else:
                    a_bin.unlink(missing_ok=True)
                    n_a_new = 0
            else:
                n_b_new = int(ckpt.get("benign_flows_assigned", 0))
                n_a_new = int(ckpt.get("attack_flows_assigned", 0))

            rep["has_ip_spoofing"] = False
            rep["benign_detection_criterion"] = True
            rep["benign_flows_assigned"] = n_b_new
            rep["attack_flows_assigned"] = n_a_new
            ckpt["benign_flows_assigned"] = n_b_new
            ckpt["attack_flows_assigned"] = n_a_new
            ckpt["report"] = rep

            with open(ckpt_path, "w", encoding="utf-8") as jf:
                json.dump(ckpt, jf, indent=2)

            print(
                f"  [AUTO-REPAIR _tmp_chunks] {rep.get('source_file')}: rotulação corrigida direto no .bin "
                f"(Benignos extraídos={n_b_new:,} | Ataques={n_a_new:,})",
                flush=True,
            )
            repaired_any = True

    # Se algum binário foi reparado, remove o manifesto antigo para forçar reconstrução atualizada
    manifest_path = tmp_dir / "preprocessed_manifest.json"
    if repaired_any and manifest_path.exists():
        manifest_path.unlink(missing_ok=True)

    return repaired_any


def load_or_reconstruct_stage1_manifest(output_dir: Union[str, Path]) -> Dict:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Carrega o manifesto `<output_dir>/_tmp_chunks/preprocessed_manifest.json` gerado pelo
    script `etapa1_preprocessar_dataset_yaf.py` (aplicando antes `repair_arp_ping_spoofing_in_tmp_chunks`
    para corrigir instantaneamente qualquer arquivo `arp-ping` diretamente nos binários `.bin`
    sem precisar rodar a Etapa 1 nos `.txt`). Caso `preprocessed_manifest.json` não exista,
    reconstrói-o e salva-o automaticamente a partir dos checkpoints `file_XXXX_done.json`.
    """
    out_root = Path(output_dir)
    tmp_dir = out_root / "_tmp_chunks"
    repair_arp_ping_spoofing_in_tmp_chunks(tmp_dir)
    manifest_path = tmp_dir / "preprocessed_manifest.json"
    done_files = sorted(tmp_dir.glob("file_*_done.json")) if tmp_dir.exists() else []

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)
        # Se houver mais checkpoints concluídos em _tmp_chunks/ do que no manifesto, reconstrói de todos os checkpoints
        if len(done_files) <= len(manifest_data.get("file_meta_by_id", {})):
            return manifest_data
    if not done_files:
        raise FileNotFoundError(
            f"Nenhum manifesto ou bloco pré-processado foi encontrado em '{tmp_dir}'.\n"
            "Execute primeiro a Etapa 1:\n"
            f"  python etapa1_preprocessar_dataset_yaf.py --input-dir ./setup --output-dir {out_root}"
        )

    file_meta_by_id: Dict[str, Dict] = {}
    benign_bin_entries: List[Dict] = []
    attack_bin_entries: List[Dict] = []
    ip_correlation_report: List[Dict] = []
    separated_csv_paths: Dict[str, str] = {
        "benign_flows": str(out_root / "separated_csv" / "benign_flows.csv"),
        "attack_flows_all": str(out_root / "separated_csv" / "attack_flows_all.csv"),
    }

    for ckpt_path in done_files:
        m_id = re.search(r"file_(\d+)_done\.json", ckpt_path.name)
        if not m_id:
            continue
        file_id = int(m_id.group(1))
        with open(ckpt_path, "r", encoding="utf-8") as jf:
            ckpt = json.load(jf)
        rep = ckpt["report"]
        src_name = str(rep["source_file"])
        stem_clean = re.sub(r"[^a-zA-Z0-9_\-]+", "_", Path(src_name).stem).strip("_").lower()

        full_lower = src_name.lower()
        if rep["is_benign_capture"]:
            cat = "Benign"
            atk_type = "benign"
        else:
            atk_type = stem_clean
            if "ddos" in full_lower:
                cat = "DDoS"
            elif "dos" in full_lower:
                cat = "DoS"
            elif (
                "recon" in full_lower
                or "scan" in full_lower
                or "arp-ping" in full_lower
                or "arp_ping" in full_lower
                or "host-discovery" in full_lower
                or "host_discovery" in full_lower
            ):
                cat = "Recon"
            elif "web" in full_lower or "sql" in full_lower or "xss" in full_lower or "cmd" in full_lower:
                cat = "Web"
            elif "brute" in full_lower or "dictionary" in full_lower:
                cat = "Bruteforce"
            elif "mitm" in full_lower or "spoof" in full_lower or "arp" in full_lower or "impersonat" in full_lower:
                cat = "MITM"
            elif "malware" in full_lower or "mirai" in full_lower:
                cat = "Malware"
            else:
                cat = "Attack"

        file_meta_by_id[str(file_id)] = {
            "is_benign_capture": bool(rep["is_benign_capture"]),
            "attack_type": atk_type,
            "attack_category": cat,
            "has_ip_spoofing": bool(rep["has_ip_spoofing"]),
            "source_file": src_name,
        }

        b_bin = tmp_dir / f"file_{file_id:04d}_benign.bin"
        a_bin = tmp_dir / f"file_{file_id:04d}_attack.bin"
        n_b = int(ckpt["benign_flows_assigned"])
        n_a = int(ckpt["attack_flows_assigned"])
        if n_b > 0 and b_bin.exists():
            benign_bin_entries.append({"file_id": file_id, "bin_path": str(b_bin), "count": n_b})
        if n_a > 0 and a_bin.exists():
            attack_bin_entries.append({"file_id": file_id, "bin_path": str(a_bin), "count": n_a})
            separated_csv_paths[f"attack_{atk_type}"] = str(
                out_root / "separated_csv" / "attacks" / f"{atk_type}.csv"
            )
        ip_correlation_report.append(rep)

    reconstructed_manifest = {
        "output_dir": str(out_root),
        "file_meta_by_id": file_meta_by_id,
        "benign_bin_entries": benign_bin_entries,
        "attack_bin_entries": attack_bin_entries,
        "separated_csv_files": separated_csv_paths,
        "ip_correlation_summary": ip_correlation_report,
    }
    try:
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(reconstructed_manifest, mf, indent=2, ensure_ascii=False)
    except Exception:
        pass
    return reconstructed_manifest


def _int_ts_to_iso(ts_val: int) -> str:
    """Converte timestamp inteiro (ns/us/ms/s autodetectado) para string ISO legível."""
    abs_v = abs(ts_val)
    if abs_v >= 10**17:
        unit = "ns"
    elif abs_v >= 10**14:
        unit = "us"
    elif abs_v >= 10**11:
        unit = "ms"
    else:
        unit = "s"
    return pd.Timestamp(ts_val, unit=unit).isoformat(sep=" ")


def _extract_capture_taxonomy(source_file: str, is_benign_capture: bool) -> str:
    """Extrai o prefixo taxonômico no início do nome do arquivo (ex.: benign, attack_ddos, attack_recon)."""
    stem = Path(source_file).stem.lower()
    if is_benign_capture or stem.startswith("benign"):
        return "benign"
    parts = [p for p in stem.split("_") if p]
    if len(parts) >= 2 and parts[0] == "attack":
        return f"{parts[0]}_{parts[1]}"
    return parts[0] if parts else stem


def summarize_benign_temporal_windows(
    t1_rec: np.ndarray,
    t2_benign_rec: np.ndarray,
    t3_benign_rec: np.ndarray,
    file_meta_by_id: Dict[int, Dict],
    print_report: bool = True,
) -> Dict[str, Dict]:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Inspeciona as janelas cronológicas benignas (`T1`, `T2`, `T3`) e gera um resumo compacto:
      - Data/hora de início e fim de cada janela (com autodetecção da unidade de `ts_ns`);
      - Agrupamento por taxonomia no início do nome do arquivo (`benign`, `attack_ddos`,
        `attack_dos`, `attack_recon`, etc.), informando o início e o fim de cada taxonomia
        dentro da respectiva janela (sem listar fluxos ou arquivos individuais no JSON).
    """
    nat_sentinel = np.iinfo(np.int64).min
    windows_summary: Dict[str, Dict] = {}

    for win_name, rec in (("T1", t1_rec), ("T2", t2_benign_rec), ("T3", t3_benign_rec)):
        n_flows = int(len(rec))
        if n_flows == 0:
            windows_summary[win_name] = {
                "start_time": None,
                "end_time": None,
                "source_files": [],
            }
            continue

        ts_vals = rec["ts_ns"]
        valid_mask = ts_vals != nat_sentinel
        if np.any(valid_mask):
            w_start = _int_ts_to_iso(int(ts_vals[valid_mask].min()))
            w_end = _int_ts_to_iso(int(ts_vals[valid_mask].max()))
        else:
            w_start = None
            w_end = None

        # Agrupa os intervalos temporais [min_ts, max_ts] por taxonomia do início do arquivo
        tax_bounds: Dict[str, List[int]] = {}
        for fid_raw in np.unique(rec["file_id"]):
            fid = int(fid_raw)
            meta = file_meta_by_id.get(fid, {})
            src_file = str(meta.get("source_file", f"file_id={fid}"))
            is_benign_cap = bool(meta.get("is_benign_capture", False))
            tax = _extract_capture_taxonomy(src_file, is_benign_cap)

            fid_ts = ts_vals[rec["file_id"] == fid_raw]
            fid_valid = fid_ts[fid_ts != nat_sentinel]
            if len(fid_valid) == 0:
                tax_bounds.setdefault(tax, [])
                continue

            f_min = int(fid_valid.min())
            f_max = int(fid_valid.max())
            if tax not in tax_bounds or not tax_bounds[tax]:
                tax_bounds[tax] = [f_min, f_max]
            else:
                tax_bounds[tax][0] = min(tax_bounds[tax][0], f_min)
                tax_bounds[tax][1] = max(tax_bounds[tax][1], f_max)

        sources_list: List[Dict] = []
        for tax, bounds in tax_bounds.items():
            if bounds:
                t_min, t_max = bounds
                sources_list.append(
                    {
                        "taxonomy": tax,
                        "start_time": _int_ts_to_iso(t_min),
                        "end_time": _int_ts_to_iso(t_max),
                        "_sort_ts": t_min,
                    }
                )
            else:
                sources_list.append(
                    {
                        "taxonomy": tax,
                        "start_time": None,
                        "end_time": None,
                        "_sort_ts": nat_sentinel,
                    }
                )

        sources_list.sort(key=lambda item: (item["_sort_ts"], item["taxonomy"]))
        for item in sources_list:
            item.pop("_sort_ts", None)

        windows_summary[win_name] = {
            "start_time": w_start,
            "end_time": w_end,
            "source_files": sources_list,
        }

    if print_report:
        print("\n=== RESUMO CRONOLÓGICO POR TAXONOMIA DE CAPTURA (T1, T2, T3) ===", flush=True)
        for win_name in ("T1", "T2", "T3"):
            info = windows_summary[win_name]
            print(
                f"  [{win_name}] Início={info['start_time']} | Fim={info['end_time']} "
                f"| Taxonomias={len(info['source_files'])}",
                flush=True,
            )
            for src in info["source_files"]:
                print(
                    f"      - {src['taxonomy']:<20} | {src['start_time']} -> {src['end_time']}",
                    flush=True,
                )

    return windows_summary


class StreamingTemporalWindowTracker:
    """
    O QUE ESTA CLASSE FAZ:
    Acumula em streaming (O(1) em RAM, sem leituras extras de disco) os instantes mínimo e
    máximo (`ts_ns`) dos fluxos de ataque em `T2` e `T3`, tanto no total da janela quanto
    agrupados pela taxonomia no início do nome do arquivo (`attack_ddos`, `attack_dos`, etc.).
    """

    def __init__(self, windows: Tuple[str, ...] = ("T2", "T3")) -> None:
        self._nat = np.iinfo(np.int64).min
        self._win_bounds: Dict[str, Optional[List[int]]] = {w: None for w in windows}
        self._tax_bounds: Dict[str, Dict[str, List[int]]] = {w: {} for w in windows}

    def update(
        self,
        window: str,
        ts_ns_chunk: np.ndarray,
        source_file: str,
        is_benign_capture: bool = False,
    ) -> None:
        if len(ts_ns_chunk) == 0:
            return
        valid = ts_ns_chunk[ts_ns_chunk != self._nat]
        if len(valid) == 0:
            return
        c_min = int(valid.min())
        c_max = int(valid.max())
        wb = self._win_bounds[window]
        if wb is None:
            self._win_bounds[window] = [c_min, c_max]
        else:
            if c_min < wb[0]:
                wb[0] = c_min
            if c_max > wb[1]:
                wb[1] = c_max

        tax = _extract_capture_taxonomy(source_file, is_benign_capture)
        tb = self._tax_bounds[window].get(tax)
        if tb is None:
            self._tax_bounds[window][tax] = [c_min, c_max]
        else:
            if c_min < tb[0]:
                tb[0] = c_min
            if c_max > tb[1]:
                tb[1] = c_max

    def finalize(self, print_report: bool = True) -> Dict[str, Dict]:
        summary: Dict[str, Dict] = {}
        for win_name, wb in self._win_bounds.items():
            sources_list: List[Dict] = []
            for tax, (t_min, t_max) in self._tax_bounds[win_name].items():
                sources_list.append(
                    {
                        "taxonomy": tax,
                        "start_time": _int_ts_to_iso(t_min),
                        "end_time": _int_ts_to_iso(t_max),
                        "_sort_ts": t_min,
                    }
                )
            sources_list.sort(key=lambda item: (item["_sort_ts"], item["taxonomy"]))
            for item in sources_list:
                item.pop("_sort_ts", None)
            summary[win_name] = {
                "start_time": _int_ts_to_iso(wb[0]) if wb is not None else None,
                "end_time": _int_ts_to_iso(wb[1]) if wb is not None else None,
                "source_files": sources_list,
            }

        if print_report:
            print("\n=== RESUMO CRONOLÓGICO DOS FLUXOS DE ATAQUE POR TAXONOMIA (T2, T3) ===", flush=True)
            for win_name, info in summary.items():
                print(
                    f"  [{win_name} - Ataque] Início={info['start_time']} | Fim={info['end_time']} "
                    f"| Taxonomias={len(info['source_files'])}",
                    flush=True,
                )
                for src in info["source_files"]:
                    print(
                        f"      - {src['taxonomy']:<20} | {src['start_time']} -> {src['end_time']}",
                        flush=True,
                    )
        return summary


def fit_numerical_discretizer_from_compact_array(
    t1_records: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
    winsor_quantile: float = DEFAULT_WINSOR_QUANTILE,
    json_path: Optional[Union[str, Path]] = None,
) -> Dict:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Ajusta `discretization_ablado.json` exclusivamente sobre os registros compactos de `T1`:
      1. Winsorização superior de 1% ($P_{99}$) no atributo `duration`;
      2. Discretização híbrida com até `n_bins` estados totais (`0..n_bins-1`):
         valor zero isolado em `bin = 0` e até `n_bins - 1` (29) quantis positivos (`1..29`)
         para `bytes`, `packets` e `duration`.
    """
    # Calcula o percentil superior P99 da duração em T1 para aplicar winsorização de 1%
    duration_t1 = t1_records["duration"].astype(np.float64)
    duration_p99 = float(np.quantile(duration_t1, winsor_quantile)) if len(duration_t1) > 0 else 0.0
    # Como `bin = 0` é reservado para o valor zero isolado, restam `n_bins - 1` (29) bins positivos
    n_positive_target = max(1, int(n_bins) - 1)

    discretizer_spec: Dict = {
        "n_bins": int(n_bins),
        "n_positive_bins_target": int(n_positive_target),
        "winsor_quantile": float(winsor_quantile),
        "duration_p99": duration_p99,
        "features": {},
    }

    # Laço sobre os 3 atributos numéricos (`bytes`, `packets`, `duration`)
    for col in ("bytes", "packets", "duration"):
        vals = t1_records[col].astype(np.float64)
        # Apenas em `duration`, limita outliers extremos superiores ao percentil P99 de T1
        if col == "duration":
            vals = np.minimum(vals, duration_p99)

        # Separa somente valores estritamente positivos (> 0) para ajustar os quantis
        pos_vals = vals[vals > 0]
        if len(pos_vals) == 0:
            # Caso degenerado: todos os valores em T1 são zero -> não há fronteiras positivas
            edges: List[float] = []
        else:
            # Gera 28 pontos internos igualmente espaçados em (0, 1) -> divide positivos em até 29 bins (1..29).
            # `np.unique` remove fronteiras repetidas caso existam muitos valores empilhados (empates).
            probs = np.linspace(0.0, 1.0, n_positive_target + 1)[1:-1]
            raw_edges = np.quantile(pos_vals, probs) if len(probs) > 0 else np.array([], dtype=np.float64)
            edges = [float(x) for x in np.unique(raw_edges)]

        num_pos_bins = len(edges) + 1 if len(pos_vals) > 0 else 0
        discretizer_spec["features"][col] = {
            "zero_bin": 0,
            "positive_quantile_edges": edges,
            "num_positive_bins": int(num_pos_bins),
            "total_states": int(num_pos_bins + 1),
        }

    # Se um caminho foi fornecido, persiste `discretization_ablado.json` para reprodutibilidade
    if json_path is not None:
        path_obj = Path(json_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(path_obj, "w", encoding="utf-8") as f:
            json.dump(discretizer_spec, f, indent=2, ensure_ascii=False)

    return discretizer_spec


def discretize_compact_records_to_5_features(
    records: np.ndarray,
    discretizer_spec: Dict,
    feature_names: Optional[List[str]] = None,
) -> np.ndarray:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Converte um bloco de `COMPACT_FLOW_DTYPE` diretamente na matriz NumPy `(N, K)` (`int8`)
    dos `K` atributos finais ativos do estudo de ablação (`feature_names` ou `FINAL_EFC_FEATURES`,
    derivados automaticamente de `ABLATED_REMOVED_FEATURES`).
    """
    global FINAL_EFC_FEATURES
    FINAL_EFC_FEATURES = get_active_efc_features()
    active_features = FINAL_EFC_FEATURES if feature_names is None else list(feature_names)
    n = len(records)
    n_feats = len(active_features)
    X_out = np.empty((n, n_feats), dtype=np.int8)
    duration_p99 = float(discretizer_spec["duration_p99"])

    for idx, feat_name in enumerate(active_features):
        if feat_name in NUMERICAL_BIN_TO_RAW_COL:
            raw_col = NUMERICAL_BIN_TO_RAW_COL[feat_name]
            vals = records[raw_col].astype(np.float64)
            # Aplica o mesmo corte P99 ajustado em T1 (sem vazamento de T2/T3)
            if raw_col == "duration":
                vals = np.minimum(vals, duration_p99)
            edges = np.array(
                discretizer_spec["features"][raw_col]["positive_quantile_edges"], dtype=np.float64
            )
            # Inicializa todos os fluxos em `bin = 0` (isolamento do valor zero)
            bins = np.zeros(n, dtype=np.int8)
            pos_mask = vals > 0
            if np.any(pos_mask):
                bins[pos_mask] = (
                    np.searchsorted(edges, vals[pos_mask], side="right") + 1
                ).astype(np.int8)
            X_out[:, idx] = bins
        else:
            # Atributo categórico já codificado em COMPACT_FLOW_DTYPE (proto_enc, svc_port_bucket_enc,
            # direction_enc, src_subnet24_enc ou dst_subnet24_enc)
            X_out[:, idx] = records[feat_name]

    return X_out


# Aliases de compatibilidade com chamadas genéricas ou de 4, 5 ou 8 features
discretize_compact_records_to_ablated_features = discretize_compact_records_to_5_features
discretize_compact_records_to_4_features = discretize_compact_records_to_5_features
discretize_compact_records_to_8_features = discretize_compact_records_to_5_features


# =========================================================================================
# 3. WRAPPER DO PACOTE OFICIAL `efc` (`EnergyBasedFlowClassifier`) E MÉTRICAS EM CHUNKS
# =========================================================================================

class InstalledEFCModelWrapper:
    """
    O QUE ESTA CLASSE FAZ:
    Encapsula o classificador oficial `EnergyBasedFlowClassifier` do pacote `efc` instalado
    no ambiente Conda para o cenário ablado (5 atributos):
      1. Passa `categorical_columns=[0, 1, 2, 3, 4]` no `.fit()` (mantendo `n_bins=30`),
         evitando dupla discretização das 3 features numéricas (`0..29`) e preservando intactas
         as cardinalidades reais de `proto_enc` (`0..2`) e `direction_enc` (`0..8`), o que leva
         o `BaseEFC` a definir automaticamente `max_bin_ = np.max(X) + 1` (esperado = `30`);
      2. Calcula energias em lotes (`batch_size`) via caminho rápido Cython
         (`estimators_[0]._compute_energy` após `preprocessor_.transform`), matematicamente
         idêntico a `clf.predict(..., return_energies=True)`, sem o laço Python linha-a-linha,
         e com fallback automático para `clf.predict`.
    """

    def __init__(
        self,
        n_bins: int = DEFAULT_N_BINS,
        cutoff_quantile: float = DEFAULT_CUTOFF_QUANTILE,
        pseudocounts: float = DEFAULT_PSEUDOCOUNT_ALPHA,
        batch_size: int = DEFAULT_CHUNK_SIZE,
        categorical_columns: Optional[List[int]] = None,
        use_fast_cython_energy: bool = True,
    ) -> None:
        self.n_bins = int(n_bins)
        self.cutoff_quantile = float(cutoff_quantile)
        self.pseudocounts = float(pseudocounts)
        self.batch_size = int(batch_size)
        global FINAL_EFC_FEATURES
        FINAL_EFC_FEATURES = get_active_efc_features()
        self.feature_names: List[str] = list(FINAL_EFC_FEATURES)
        self.categorical_columns: List[int] = (
            list(range(len(FINAL_EFC_FEATURES)))
            if categorical_columns is None
            else [int(c) for c in categorical_columns]
        )
        self.use_fast_cython_energy: bool = bool(use_fast_cython_energy)
        self.tau_95: float = 0.0
        self.max_bin_: int = 0

        # Inspeciona a assinatura do construtor do `EnergyBasedFlowClassifier` instalado
        # para passar apenas os parâmetros suportados pela versão compilada no ambiente Conda
        init_sig = inspect.signature(EnergyBasedFlowClassifier.__init__)
        init_kwargs = {}
        if "n_bins" in init_sig.parameters:
            init_kwargs["n_bins"] = self.n_bins
        if "cutoff_quantile" in init_sig.parameters:
            init_kwargs["cutoff_quantile"] = self.cutoff_quantile
        if "pseudocounts" in init_sig.parameters:
            init_kwargs["pseudocounts"] = self.pseudocounts

        self.clf = EnergyBasedFlowClassifier(**init_kwargs)

    def fit_array(self, X_5: np.ndarray) -> "InstalledEFCModelWrapper":
        # Converte para int64 (tipo exigido internamente pelo Cython do EFC) e cria vetor y = 0 (One-Class)
        X_arr = np.asarray(X_5, dtype=np.int64)
        y_train = np.zeros(len(X_arr), dtype=np.int64)

        # Passa `base_class=0` (classe benigna base) e `categorical_columns=[0..4]` para que
        # o ColumnTransformer interno faça "passthrough" em todas as 5 features já discretizadas/codificadas
        fit_sig = inspect.signature(self.clf.fit)
        fit_kwargs = {}
        if "base_class" in fit_sig.parameters:
            fit_kwargs["base_class"] = 0
        if "categorical_columns" in fit_sig.parameters:
            fit_kwargs["categorical_columns"] = self.categorical_columns

        self.clf.fit(X_arr, y_train, **fit_kwargs)
        del y_train
        gc.collect()

        # Captura `max_bin_` inferido automaticamente pelo EFC (`np.max(X) + 1`, esperado = 30 devido a duration_bin 0..29)
        self.max_bin_ = int(
            getattr(self.clf, "max_bin_", int(np.max(X_arr)) + 1 if len(X_arr) > 0 else 0)
        )
        # Alerta preventivo caso `max_bin_` seja inferior a 9 (necessário para comportar `direction_enc` 0..8 em T2/T3)
        if self.max_bin_ < 9:
            print(
                f"  [AVISO EFC ABLADO] clf.max_bin_ = {self.max_bin_} (< 9). "
                "Valores >= max_bin_ em T2/T3 serão limitados com segurança em max_bin_ - 1.",
                flush=True,
            )

        # Extrai o limiar inicial tau_0.95 diretamente do sub-estimador BaseEFC ajustado em T1;
        # se não existir o atributo `cutoff_`, calcula manualmente o quantil 0.95 das energias de T1
        if (
            hasattr(self.clf, "estimators_")
            and len(self.clf.estimators_) > 0
            and hasattr(self.clf.estimators_[0], "cutoff_")
        ):
            self.tau_95 = float(self.clf.estimators_[0].cutoff_)
        else:
            energies_t1 = self.compute_energies_array(X_5)
            self.tau_95 = float(np.quantile(energies_t1, self.cutoff_quantile))

        return self

    def compute_energies_array(self, X_5: np.ndarray) -> np.ndarray:
        n_samples = len(X_5)
        if n_samples == 0:
            return np.array([], dtype=np.float64)

        # Verifica se podemos usar o caminho rápido em Cython (`estimators_[0]._compute_energy`),
        # que evita o laço Python `for row in range(...)` presente em `clf.predict()`
        can_use_fast = (
            self.use_fast_cython_energy
            and hasattr(self.clf, "preprocessor_")
            and hasattr(self.clf, "estimators_")
            and len(self.clf.estimators_) == 1
            and hasattr(self.clf.estimators_[0], "_compute_energy")
        )
        # Limite superior seguro de índice aceito pela matriz de acoplamentos do BaseEFC
        max_allowed = self.max_bin_ - 1 if self.max_bin_ > 0 else None

        energies_out = np.empty(n_samples, dtype=np.float64)
        # Laço em lotes (`batch_size`) para manter o consumo de RAM baixo durante a inferência
        for start_idx in range(0, n_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, n_samples)
            X_batch = np.asarray(X_5[start_idx:end_idx], dtype=np.int64)
            # Proteção contra índice fora do limite em Cython caso algum valor exceda `max_bin_ - 1`
            if max_allowed is not None and X_batch.size > 0 and int(np.max(X_batch)) > max_allowed:
                X_batch = np.clip(X_batch, 0, max_allowed)

            if can_use_fast:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=UserWarning)
                        X_t = self.clf.preprocessor_.transform(X_batch).astype(np.int64)
                    batch_energies = self.clf.estimators_[0]._compute_energy(X_t)
                    energies_out[start_idx:end_idx] = np.asarray(
                        batch_energies, dtype=np.float64
                    ).ravel()
                    continue
                except Exception:
                    # Se o caminho rápido falhar por alguma diferença de versão, desativa-o e cai no fallback
                    can_use_fast = False

            # Fallback padrão via API oficial `clf.predict(..., return_energies=True)`
            _, batch_energies = self.clf.predict(X_batch, return_energies=True)
            energies_out[start_idx:end_idx] = np.asarray(batch_energies, dtype=np.float64).ravel()

        return energies_out


class StreamingEnergyStats:
    """
    O QUE ESTA CLASSE FAZ:
    Acumula em streaming (memória RAM constante, < 64 KB) as estatísticas da Tabela 4.9
    (média, desvio-padrão via fusão paralela de Welford, mínimo, máximo e quantis
    P05/P25/P50/P75/IQR/P95/P99 via histograma fino de 2.000 bins) e permite exportar
    histogramas de densidade para CSV e figuras PNG sem carregar milhões de energias na RAM.
    """

    def __init__(
        self,
        window: str,
        class_name: str,
        hist_min: float = -10.0,
        hist_max: float = 300.0,
        n_fine_bins: int = 2000,
    ) -> None:
        self.window = str(window)
        self.class_name = str(class_name)
        self.hist_min = float(hist_min)
        self.hist_max = float(hist_max) if hist_max > hist_min else float(hist_min + 100.0)
        self.n_fine_bins = int(n_fine_bins)
        self.hist_edges = np.linspace(self.hist_min, self.hist_max, self.n_fine_bins + 1, dtype=np.float64)
        self.hist_counts = np.zeros(self.n_fine_bins, dtype=np.int64)

        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.min_val: float = float("inf")
        self.max_val: float = float("-inf")

    def update(self, energies: np.ndarray) -> None:
        # Achata o vetor e descarta eventuais valores não finitos (NaN / Inf)
        arr = np.asarray(energies, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        n_b = len(arr)
        if n_b == 0:
            return

        # Estatísticas locais do lote atual (média, soma dos desvios quadráticos M2, mínimo e máximo)
        mean_b = float(np.mean(arr))
        m2_b = float(np.sum((arr - mean_b) ** 2))
        min_b = float(np.min(arr))
        max_b = float(np.max(arr))

        # Condicional de fusão paralela de Welford (fórmula de Chan):
        # - Se este for o primeiro lote, inicializa diretamente os acumuladores;
        # - Caso contrário, funde (n_a, mean_a, m2_a) com (n_b, mean_b, m2_b) de forma
        #   numericamente estável sem precisar guardar todos os 351 milhões de valores em RAM.
        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            self.min_val = min_b
            self.max_val = max_b
        else:
            n_a = self.count
            n_tot = n_a + n_b
            delta = mean_b - self.mean
            self.mean = self.mean + delta * (n_b / n_tot)
            self.m2 = self.m2 + m2_b + (delta * delta) * (n_a * n_b / n_tot)
            self.count = n_tot
            if min_b < self.min_val:
                self.min_val = min_b
            if max_b > self.max_val:
                self.max_val = max_b

        # Acumula o histograma fino de 2.000 bins (usado para quantis, gráficos e curva ROC)
        clipped = np.clip(arr, self.hist_min, self.hist_max)
        counts_b, _ = np.histogram(clipped, bins=self.hist_edges)
        self.hist_counts += counts_b.astype(np.int64)

    def quantile_from_hist(self, q: float) -> float:
        if self.count == 0:
            return 0.0
        q_clamped = min(max(float(q), 0.0), 1.0)
        cdf = np.cumsum(self.hist_counts, dtype=np.float64) / float(self.count)
        idx = int(np.searchsorted(cdf, q_clamped, side="left"))
        if idx >= self.n_fine_bins:
            return float(self.max_val)
        prev_cdf = float(cdf[idx - 1]) if idx > 0 else 0.0
        bin_mass = float(cdf[idx]) - prev_cdf
        left = float(self.hist_edges[idx])
        right = float(self.hist_edges[idx + 1])
        if bin_mass <= 0.0:
            val = 0.5 * (left + right)
        else:
            frac = min(max((q_clamped - prev_cdf) / bin_mass, 0.0), 1.0)
            val = left + frac * (right - left)
        return float(min(max(val, self.min_val), self.max_val))

    def to_summary_row(self) -> Dict:
        if self.count == 0:
            return {
                "window": self.window,
                "class_name": self.class_name,
                "count": 0,
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "p05": 0.0,
                "p25": 0.0,
                "median_p50": 0.0,
                "p75": 0.0,
                "iqr": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "max": 0.0,
            }
        std_val = math.sqrt(self.m2 / max(1, self.count - 1)) if self.count > 1 else 0.0
        p05 = self.quantile_from_hist(0.05)
        p25 = self.quantile_from_hist(0.25)
        p50 = self.quantile_from_hist(0.50)
        p75 = self.quantile_from_hist(0.75)
        p95 = self.quantile_from_hist(0.95)
        p99 = self.quantile_from_hist(0.99)
        return {
            "window": self.window,
            "class_name": self.class_name,
            "count": int(self.count),
            "mean": round(self.mean, 4),
            "std": round(std_val, 4),
            "min": round(self.min_val, 4),
            "p05": round(p05, 4),
            "p25": round(p25, 4),
            "median_p50": round(p50, 4),
            "p75": round(p75, 4),
            "iqr": round(p75 - p25, 4),
            "p95": round(p95, 4),
            "p99": round(p99, 4),
            "max": round(self.max_val, 4),
        }

    def rebin_to_display_edges(self, display_edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        fine_centers = 0.5 * (self.hist_edges[:-1] + self.hist_edges[1:])
        counts, _ = np.histogram(fine_centers, bins=display_edges, weights=self.hist_counts)
        counts = counts.astype(np.int64)
        widths = np.diff(display_edges)
        total = float(np.sum(counts))
        density = (counts / (total * widths)) if total > 0 else np.zeros_like(widths, dtype=np.float64)
        return counts, density


def build_energy_histograms_dataframe(
    stats_list: List[StreamingEnergyStats],
    n_display_bins: int = 80,
) -> Tuple[pd.DataFrame, np.ndarray]:
    valid_stats = [s for s in stats_list if s.count > 0]
    if not valid_stats:
        empty_edges = np.linspace(0.0, 1.0, n_display_bins + 1)
        return pd.DataFrame(
            columns=["window", "class_name", "bin_left", "bin_right", "bin_center", "count", "density"]
        ), empty_edges

    e_lo = min(s.min_val for s in valid_stats)
    e_hi = max(s.max_val for s in valid_stats)
    if e_hi <= e_lo:
        e_hi = e_lo + 1.0
    pad = 0.02 * (e_hi - e_lo)
    display_edges = np.linspace(e_lo - pad, e_hi + pad, int(n_display_bins) + 1, dtype=np.float64)

    rows: List[Dict] = []
    for st in stats_list:
        counts, density = st.rebin_to_display_edges(display_edges)
        for i in range(len(counts)):
            left = float(display_edges[i])
            right = float(display_edges[i + 1])
            rows.append({
                "window": st.window,
                "class_name": st.class_name,
                "bin_left": round(left, 6),
                "bin_right": round(right, 6),
                "bin_center": round(0.5 * (left + right), 6),
                "count": int(counts[i]),
                "density": float(density[i]),
            })
    return pd.DataFrame(rows), display_edges


def save_energy_histogram_figures(
    df_hist: pd.DataFrame,
    figures_dir: Path,
    tau_95: float,
    tau_cal: float,
    best_quantile: float,
    df_calibration_curve: Optional[pd.DataFrame] = None,
    df_calibration_curve_t3: Optional[pd.DataFrame] = None,
    stats_t3_b: Optional[StreamingEnergyStats] = None,
    stats_t3_a: Optional[StreamingEnergyStats] = None,
) -> Dict[str, str]:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Gera e salva em PNG (300 DPI) os histogramas de distribuição de energia (Benigno vs. Ataque
    em T2 e T3, painel comparativo T2/T3, drift de energia benigna T1/T2/T3, curva de
    calibração F1/FPR em T2 e curvas combinadas FPR+FNR em T2 e T3) em `<output_dir>/results_ablado/figures/`.
    """
    saved_figs: Dict[str, str] = {}
    if df_hist.empty:
        return saved_figs

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "  [AVISO] matplotlib não está instalado neste ambiente; "
            "os histogramas foram salvos em CSV, mas as imagens PNG não puderam ser geradas.",
            flush=True,
        )
        return saved_figs

    figures_dir.mkdir(parents=True, exist_ok=True)

    def _plot_window_pair(ax, win_name: str, title: str) -> None:
        sub_b = df_hist[(df_hist["window"] == win_name) & (df_hist["class_name"] == "Benigno")]
        sub_a = df_hist[(df_hist["window"] == win_name) & (df_hist["class_name"] == "Ataque")]
        if not sub_b.empty:
            widths = (sub_b["bin_right"] - sub_b["bin_left"]).to_numpy()
            ax.bar(
                sub_b["bin_left"].to_numpy(),
                sub_b["density"].to_numpy(),
                width=widths,
                align="edge",
                alpha=0.55,
                color="#1f77b4",
                edgecolor="#14537f",
                linewidth=0.35,
                label="Benigno (label=0)",
            )
        if not sub_a.empty:
            widths = (sub_a["bin_right"] - sub_a["bin_left"]).to_numpy()
            ax.bar(
                sub_a["bin_left"].to_numpy(),
                sub_a["density"].to_numpy(),
                width=widths,
                align="edge",
                alpha=0.55,
                color="#d62728",
                edgecolor="#8c1919",
                linewidth=0.35,
                label="Ataque (label=1)",
            )
        ax.axvline(
            tau_95,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.8,
            label=f"$\\tau_{{0,95}}$ (T1) = {tau_95:.2f}",
        )
        ax.axvline(
            tau_cal,
            color="#111111",
            linestyle="-.",
            linewidth=1.8,
            label=f"$\\tau_{{\\mathrm{{cal}}}}$ (T2, $q^*={best_quantile:.3f}$) = {tau_cal:.2f}",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Energia $E(x)$", fontsize=10)
        ax.set_ylabel("Densidade de Probabilidade", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(fontsize=8.5, frameon=True)

    # 1. Histograma individual de T2
    n_active_f = len(FINAL_EFC_FEATURES)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    _plot_window_pair(ax, "T2", f"Distribuição de Energia em T2 (Ablado — {n_active_f} Atributos)")
    fig.tight_layout()
    p_t2 = figures_dir / "hist_energia_T2_benigno_vs_ataque.png"
    fig.savefig(p_t2, dpi=300)
    plt.close(fig)
    saved_figs["hist_T2"] = str(p_t2)

    # 2. Histograma individual de T3
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    _plot_window_pair(ax, "T3", f"Distribuição de Energia em T3 (Ablado — {n_active_f} Atributos)")
    fig.tight_layout()
    p_t3 = figures_dir / "hist_energia_T3_benigno_vs_ataque.png"
    fig.savefig(p_t3, dpi=300)
    plt.close(fig)
    saved_figs["hist_T3"] = str(p_t3)

    # 3. Painel comparativo lado a lado T2 vs T3
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), sharey=False)
    _plot_window_pair(axes[0], "T2", "Janela T2 — Calibração (Ablado)")
    _plot_window_pair(axes[1], "T3", "Janela T3 — Avaliação Prospectiva (Ablado)")
    fig.suptitle(
        f"Comparação das Distribuições de Energia do EFC Ablado ({n_active_f} Atributos — Benigno vs. Ataque)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p_comp = figures_dir / "hist_energia_T2_T3_comparativo.png"
    fig.savefig(p_comp, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figs["hist_T2_T3_comparativo"] = str(p_comp)

    # 4. Drift de energia exclusivamente benigna (T1 vs T2 vs T3)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    benign_styles = [
        ("T1", "#1f77b4", "T1 — Benigno (Treino)"),
        ("T2", "#ff7f0e", "T2 — Benigno (Calibração)"),
        ("T3", "#9467bd", "T3 — Benigno (Teste Prospectivo)"),
    ]
    plotted_ben = False
    for win_name, color, lbl in benign_styles:
        sub = df_hist[(df_hist["window"] == win_name) & (df_hist["class_name"] == "Benigno")]
        if not sub.empty and float(sub["count"].sum()) > 0:
            ax.step(
                sub["bin_center"].to_numpy(),
                sub["density"].to_numpy(),
                where="mid",
                linewidth=1.8,
                color=color,
                label=lbl,
            )
            ax.fill_between(
                sub["bin_center"].to_numpy(),
                sub["density"].to_numpy(),
                step="mid",
                alpha=0.18,
                color=color,
            )
            plotted_ben = True
    if plotted_ben:
        ax.axvline(tau_95, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"$\\tau_{{0,95}}$ = {tau_95:.2f}")
        ax.axvline(tau_cal, color="#111111", linestyle="-.", linewidth=1.6, label=f"$\\tau_{{\\mathrm{{cal}}}}$ = {tau_cal:.2f}")
        ax.set_title("Estabilidade Temporal da Energia Benigna — EFC Ablado (T1 vs. T2 vs. T3)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Energia $E(x)$", fontsize=10)
        ax.set_ylabel("Densidade de Probabilidade", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(fontsize=8.5, frameon=True)
        fig.tight_layout()
        p_drift = figures_dir / "hist_energia_drift_benigno_T1_T2_T3.png"
        fig.savefig(p_drift, dpi=300)
        saved_figs["hist_drift_benigno"] = str(p_drift)
    plt.close(fig)

    # 5. Curva de calibração em T2 (F1-score e FPR vs. quantil q)
    if df_calibration_curve is not None and not df_calibration_curve.empty:
        fig, ax1 = plt.subplots(figsize=(8.8, 4.8))
        q_vals = df_calibration_curve["quantile_q"].to_numpy()
        f1_vals = df_calibration_curve["f1"].to_numpy()
        fpr_vals = df_calibration_curve["fpr"].to_numpy()

        l1 = ax1.plot(q_vals, f1_vals, color="#1f77b4", linewidth=2.0, label="F1-score (T2)")
        ax1.axvline(
            best_quantile,
            color="#111111",
            linestyle="-.",
            linewidth=1.5,
            label=f"$q^* = {best_quantile:.3f}$ ($\\tau_{{\\mathrm{{cal}}}} = {tau_cal:.2f}$)",
        )
        ax1.set_xlabel("Quantil de Calibração $q$ em T2", fontsize=10)
        ax1.set_ylabel("F1-score", fontsize=10, color="#1f77b4")
        ax1.tick_params(axis="y", labelcolor="#1f77b4")
        ax1.grid(True, linestyle=":", alpha=0.45)

        ax2 = ax1.twinx()
        l2 = ax2.plot(q_vals, fpr_vals, color="#d62728", linestyle="--", linewidth=1.8, label="FPR (T2)")
        ax2.set_ylabel("Taxa de Falsos Positivos (FPR)", fontsize=10, color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")

        h1, lb1 = ax1.get_legend_handles_labels()
        ax1.legend(h1 + l2, lb1 + [l2[0].get_label()], loc="best", fontsize=8.5, frameon=True)
        ax1.set_title("Curva de Calibração do Limiar em T2 — EFC Ablado (F1-score e FPR vs. Quantil $q$)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        p_cal = figures_dir / "curva_calibracao_T2_f1_fpr.png"
        fig.savefig(p_cal, dpi=300)
        plt.close(fig)
        saved_figs["curva_calibracao_T2"] = str(p_cal)

        # Helper para gerar gráfico combinado de FPR e FNR em função do quantil q (para T2 e T3)
        def _plot_fpr_fnr_vs_quantile(
            q_arr: np.ndarray,
            fpr_arr: np.ndarray,
            fnr_arr: np.ndarray,
            win_code: str,
            win_title: str,
            out_filename: str,
        ) -> str:
            idx_star = int(np.argmin(np.abs(q_arr - best_quantile)))
            fpr_star = float(fpr_arr[idx_star])
            fnr_star = float(fnr_arr[idx_star])

            q_default = float(DEFAULT_CUTOFF_QUANTILE)
            idx_def = int(np.argmin(np.abs(q_arr - q_default)))
            fpr_def = float(fpr_arr[idx_def])
            fnr_def = float(fnr_arr[idx_def])

            fig_c, ax_c = plt.subplots(figsize=(8.8, 5.0))
            ax_c.plot(q_arr, fpr_arr, color="#d62728", linewidth=2.2, label=f"FPR em {win_code} (Taxa de Falsos Positivos)")
            ax_c.plot(q_arr, fnr_arr, color="#1f77b4", linewidth=2.2, linestyle="--", label=f"FNR em {win_code} (Taxa de Falsos Negativos = 1 - Recall)")
            ax_c.axvline(
                q_default,
                color="#2ca02c",
                linestyle="--",
                linewidth=1.5,
                label=(
                    f"$q_{{0,95}} = {q_default:.3f}$ (Padrão sem calibração | "
                    f"FPR={fpr_def:.4f}, FNR={fnr_def:.4f})"
                ),
            )
            ax_c.axvline(
                best_quantile,
                color="#111111",
                linestyle="-.",
                linewidth=1.5,
                label=(
                    f"$q^* = {best_quantile:.3f}$ ($\\tau_{{\\mathrm{{cal}}}} = {tau_cal:.2f}$ | "
                    f"FPR={fpr_star:.4f}, FNR={fnr_star:.4f})"
                ),
            )
            ax_c.set_title(f"FPR e FNR em Função do Quantil de Calibração $q$ — {win_title}", fontsize=11, fontweight="bold")
            ax_c.set_xlabel(f"Quantil de Calibração $q$ ({win_code})", fontsize=10)
            ax_c.set_ylabel("Taxa de Erro (FPR / FNR)", fontsize=10)
            y_max = float(max(np.max(fpr_arr), np.max(fnr_arr)))
            y_top = min(1.02, max(0.05, y_max * 1.15))
            ax_c.set_ylim(-0.02 * y_top, y_top)
            ax_c.grid(True, linestyle=":", alpha=0.45)
            ax_c.legend(loc="best", fontsize=8.5, frameon=True)
            fig_c.tight_layout()
            out_p = figures_dir / out_filename
            fig_c.savefig(out_p, dpi=300)
            plt.close(fig_c)
            return str(out_p)

        # 6. Gráfico combinado de FPR e FNR vs. quantil q em T2
        if "fn" in df_calibration_curve.columns and "tp" in df_calibration_curve.columns:
            fn_arr_t2 = df_calibration_curve["fn"].to_numpy(dtype=np.float64)
            tp_arr_t2 = df_calibration_curve["tp"].to_numpy(dtype=np.float64)
            denom_t2 = fn_arr_t2 + tp_arr_t2
            fnr_vals_t2 = np.divide(fn_arr_t2, denom_t2, out=np.zeros_like(fn_arr_t2), where=denom_t2 > 0)
        else:
            fnr_vals_t2 = 1.0 - df_calibration_curve["recall"].to_numpy(dtype=np.float64)

        saved_figs["curva_fpr_fnr_T2"] = _plot_fpr_fnr_vs_quantile(
            q_vals, fpr_vals, fnr_vals_t2, "T2", "Janela T2 (Calibração — Ablado)", "curva_fpr_fnr_T2.png"
        )

        # 7. Gráfico combinado de FPR e FNR vs. quantil q em T3 (aplicação prospectiva de tau_grid de T2)
        if df_calibration_curve_t3 is not None and not df_calibration_curve_t3.empty:
            q_vals_t3 = df_calibration_curve_t3["quantile_q"].to_numpy(dtype=np.float64)
            fpr_vals_t3 = df_calibration_curve_t3["fpr"].to_numpy(dtype=np.float64)
            if "fn" in df_calibration_curve_t3.columns and "tp" in df_calibration_curve_t3.columns:
                fn_arr_t3 = df_calibration_curve_t3["fn"].to_numpy(dtype=np.float64)
                tp_arr_t3 = df_calibration_curve_t3["tp"].to_numpy(dtype=np.float64)
                denom_t3 = fn_arr_t3 + tp_arr_t3
                fnr_vals_t3 = np.divide(fn_arr_t3, denom_t3, out=np.zeros_like(fn_arr_t3), where=denom_t3 > 0)
            else:
                fnr_vals_t3 = 1.0 - df_calibration_curve_t3["recall"].to_numpy(dtype=np.float64)
            saved_figs["curva_fpr_fnr_T3"] = _plot_fpr_fnr_vs_quantile(
                q_vals_t3, fpr_vals_t3, fnr_vals_t3, "T3", "Janela T3 (Teste Prospectivo — Ablado)", "curva_fpr_fnr_T3.png"
            )
        elif (
            stats_t3_b is not None
            and stats_t3_a is not None
            and stats_t3_b.count > 0
            and stats_t3_a.count > 0
            and "cutoff_tau" in df_calibration_curve.columns
        ):
            # Fallback via histogramas finos de 2.000 bins de T3 (caso chamado sem df_calibration_curve_t3)
            tau_vals = df_calibration_curve["cutoff_tau"].to_numpy(dtype=np.float64)
            edges_t3 = stats_t3_b.hist_edges
            c_b3 = stats_t3_b.hist_counts.astype(np.float64)
            c_a3 = stats_t3_a.hist_counts.astype(np.float64)
            tot_b3 = float(np.sum(c_b3))
            tot_a3 = float(np.sum(c_a3))
            bin_idx = np.clip(np.searchsorted(edges_t3[:-1], tau_vals, side="left"), 0, len(c_b3))
            cum_b3 = np.concatenate(([0.0], np.cumsum(c_b3)))
            cum_a3 = np.concatenate(([0.0], np.cumsum(c_a3)))
            fpr_vals_t3 = (tot_b3 - cum_b3[bin_idx]) / tot_b3
            fnr_vals_t3 = cum_a3[bin_idx] / tot_a3
            saved_figs["curva_fpr_fnr_T3"] = _plot_fpr_fnr_vs_quantile(
                q_vals, fpr_vals_t3, fnr_vals_t3, "T3", "Janela T3 (Teste Prospectivo — Ablado)", "curva_fpr_fnr_T3.png"
            )

    return saved_figs


def compute_roc_from_streaming_stats(
    stats_benign: StreamingEnergyStats,
    stats_attack: StreamingEnergyStats,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Calcula a curva ROC (FPR, TPR) e a área sob a curva (AUC-ROC) via integração
    trapezoidal direta em NumPy puro (compatível com NumPy 1.x e 2.x) a partir dos
    histogramas finos (2.000 bins) acumulados em streaming.
    """
    c_b = np.asarray(stats_benign.hist_counts, dtype=np.float64)
    c_a = np.asarray(stats_attack.hist_counts, dtype=np.float64)
    tot_b = float(np.sum(c_b))
    tot_a = float(np.sum(c_a))
    if tot_b <= 0.0 or tot_a <= 0.0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.0

    # Varre os limiares do maior bin de energia para o menor (energia >= tau -> ataque)
    fpr = np.cumsum(c_b[::-1]) / tot_b
    tpr = np.cumsum(c_a[::-1]) / tot_a

    fpr = np.concatenate(([0.0], fpr, [1.0]))
    tpr = np.concatenate(([0.0], tpr, [1.0]))
    auc_val = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * np.diff(fpr)))
    return fpr, tpr, auc_val


def save_roc_and_confusion_matrix_figures(
    stats_t2_b: StreamingEnergyStats,
    stats_t2_a: StreamingEnergyStats,
    stats_t3_b: StreamingEnergyStats,
    stats_t3_a: StreamingEnergyStats,
    metrics_t2_tau95: Dict[str, float],
    metrics_t2_cal: Dict[str, float],
    metrics_t3_tau95: Dict[str, float],
    metrics_t3_cal: Dict[str, float],
    tau_95: float,
    tau_cal: float,
    best_quantile: float,
    figures_dir: Path,
) -> Dict:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Gera e salva em PNG (300 DPI) as curvas ROC individuais de T2 (`curva_roc_T2.png`) e
    T3 (`curva_roc_T3.png`), a curva ROC combinada (`curva_roc_T2_T3.png`) com AUC-ROC e
    pontos operacionais ($\tau_{0,95}$ e $\tau_{\text{cal}}$), além do painel 2x2 de
    matrizes de confusão (`matriz_confusao_T2_T3.png`) com contagem absoluta e %
    normalizado por classe real (linha).
    """
    fpr_t2, tpr_t2, auc_t2 = compute_roc_from_streaming_stats(stats_t2_b, stats_t2_a)
    fpr_t3, tpr_t3, auc_t3 = compute_roc_from_streaming_stats(stats_t3_b, stats_t3_a)

    result: Dict = {
        "auc_roc_T2": round(auc_t2, 6),
        "auc_roc_T3": round(auc_t3, 6),
        "figures": {},
    }

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "  [AVISO] matplotlib não está instalado neste ambiente; "
            "as imagens PNG da curva ROC e da matriz de confusão não puderam ser geradas.",
            flush=True,
        )
        return result

    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Curvas ROC individuais (T2 e T3 em gráficos separados)
    def _save_single_roc(
        fpr_vals: np.ndarray,
        tpr_vals: np.ndarray,
        auc_val: float,
        m_tau95: Dict[str, float],
        m_cal: Dict[str, float],
        win_label: str,
        line_color: str,
        out_name: str,
    ) -> str:
        fig, ax = plt.subplots(figsize=(7.2, 6.0))
        ax.plot(fpr_vals, tpr_vals, color=line_color, linewidth=2.3, label=f"Curva ROC — {win_label} (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], color="#777777", linestyle=":", linewidth=1.2, label="Classificador Aleatório (AUC = 0.5000)")
        ax.scatter(
            m_tau95["fpr"], m_tau95["recall"],
            color="#2ca02c", marker="o", s=80, edgecolor="black", linewidth=0.6, zorder=5,
            label=f"Ponto operacional $\\tau_{{0,95}}$ = {tau_95:.2f} (FPR={m_tau95['fpr']:.4f}, TPR={m_tau95['recall']:.4f})",
        )
        ax.scatter(
            m_cal["fpr"], m_cal["recall"],
            color="#ff7f0e", marker="*", s=170, edgecolor="black", linewidth=0.7, zorder=6,
            label=f"Ponto operacional $\\tau_{{\\mathrm{{cal}}}}$ = {tau_cal:.2f} (FPR={m_cal['fpr']:.4f}, TPR={m_cal['recall']:.4f})",
        )
        ax.set_title(f"Curva ROC do EFC Ablado ({len(FINAL_EFC_FEATURES)} Atributos) — {win_label}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Taxa de Falsos Positivos (FPR)", fontsize=10.5)
        ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)", fontsize=10.5)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        fig.tight_layout()
        out_path = figures_dir / out_name
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return str(out_path)

    result["figures"]["curva_roc_T2"] = _save_single_roc(
        fpr_t2, tpr_t2, auc_t2, metrics_t2_tau95, metrics_t2_cal,
        "Janela T2 (Calibração)", "#1f77b4", "curva_roc_T2.png",
    )
    result["figures"]["curva_roc_T3"] = _save_single_roc(
        fpr_t3, tpr_t3, auc_t3, metrics_t3_tau95, metrics_t3_cal,
        "Janela T3 (Teste Prospectivo)", "#d62728", "curva_roc_T3.png",
    )

    # 1b. Curva ROC combinada (T2 e T3 no mesmo gráfico)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.plot(fpr_t2, tpr_t2, color="#1f77b4", linestyle="-", linewidth=2.3, label=f"T2 — Calibração (AUC = {auc_t2:.4f})")
    ax.plot(fpr_t3, tpr_t3, color="#d62728", linestyle="--", linewidth=2.3, label=f"T3 — Prospectivo (AUC = {auc_t3:.4f})")
    ax.plot([0, 1], [0, 1], color="#777777", linestyle=":", linewidth=1.2, label="Classificador Aleatório (AUC = 0.5000)")
    ax.scatter(
        metrics_t2_tau95["fpr"], metrics_t2_tau95["recall"],
        color="#1f77b4", marker="o", s=80, zorder=5,
        label=f"T2 @ $\\tau_{{0,95}}$ (FPR={metrics_t2_tau95['fpr']:.4f}, TPR={metrics_t2_tau95['recall']:.4f})",
    )
    ax.scatter(
        metrics_t2_cal["fpr"], metrics_t2_cal["recall"],
        color="#1f77b4", marker="*", s=170, edgecolor="black", linewidth=0.7, zorder=6,
        label=f"T2 @ $\\tau_{{\\mathrm{{cal}}}}$ (FPR={metrics_t2_cal['fpr']:.4f}, TPR={metrics_t2_cal['recall']:.4f})",
    )
    ax.scatter(
        metrics_t3_tau95["fpr"], metrics_t3_tau95["recall"],
        color="#d62728", marker="s", s=75, zorder=5,
        label=f"T3 @ $\\tau_{{0,95}}$ (FPR={metrics_t3_tau95['fpr']:.4f}, TPR={metrics_t3_tau95['recall']:.4f})",
    )
    ax.scatter(
        metrics_t3_cal["fpr"], metrics_t3_cal["recall"],
        color="#d62728", marker="*", s=170, edgecolor="black", linewidth=0.7, zorder=6,
        label=f"T3 @ $\\tau_{{\\mathrm{{cal}}}}$ (FPR={metrics_t3_cal['fpr']:.4f}, TPR={metrics_t3_cal['recall']:.4f})",
    )
    ax.set_title(
        f"Curva ROC do EFC Ablado ({len(FINAL_EFC_FEATURES)} Atributos) — Janelas T2 (Calibração) e T3 (Teste Prospectivo)",
        fontsize=10.8, fontweight="bold",
    )
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)", fontsize=10.5)
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)", fontsize=10.5)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    out_path_combined = figures_dir / "curva_roc_T2_T3.png"
    fig.savefig(out_path_combined, dpi=300)
    plt.close(fig)
    result["figures"]["curva_roc_T2_T3"] = str(out_path_combined)

    # 2. Painel 2x2 de Matrizes de Confusão (T2 e T3, tau_0.95 e tau_cal)
    def _plot_cm(ax_cm, m_dict: Dict[str, float], title_cm: str) -> None:
        cm_counts = np.array(
            [[int(m_dict["tn"]), int(m_dict["fp"])], [int(m_dict["fn"]), int(m_dict["tp"])]],
            dtype=np.int64,
        )
        row_sums = cm_counts.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm_counts, row_sums, out=np.zeros_like(cm_counts, dtype=np.float64), where=row_sums > 0
        )

        im = ax_cm.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        classes = ["Benigno (0)", "Ataque (1)"]
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(classes, fontsize=9.5)
        ax_cm.set_yticklabels(classes, fontsize=9.5)
        ax_cm.set_xlabel("Classe Predita", fontsize=10)
        ax_cm.set_ylabel("Classe Real", fontsize=10)
        ax_cm.set_title(
            f"{title_cm}\nF1={m_dict['f1']:.4f} | Prec={m_dict['precision']:.4f} | "
            f"Rec={m_dict['recall']:.4f} | FPR={m_dict['fpr']:.4f}",
            fontsize=9.5,
            fontweight="bold",
        )
        cell_labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                pct = cm_norm[i, j] * 100.0
                txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax_cm.text(
                    j, i,
                    f"{cell_labels[i][j]}\n{cm_counts[i, j]:,}\n({pct:.2f}%)",
                    ha="center", va="center",
                    color=txt_color, fontsize=9.5, fontweight="bold",
                )
        return im

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6))
    im_cm = _plot_cm(axes[0, 0], metrics_t2_tau95, f"T2 — Limiar Inicial $\\tau_{{0,95}}$ = {tau_95:.2f}")
    _plot_cm(axes[0, 1], metrics_t2_cal, f"T2 — Limiar Calibrado $\\tau_{{\\mathrm{{cal}}}}$ = {tau_cal:.2f} ($q^*={best_quantile:.3f}$)")
    _plot_cm(axes[1, 0], metrics_t3_tau95, f"T3 — Limiar Inicial $\\tau_{{0,95}}$ = {tau_95:.2f}")
    _plot_cm(axes[1, 1], metrics_t3_cal, f"T3 — Limiar Prospectivo $\\tau_{{\\mathrm{{cal}}}}$ = {tau_cal:.2f}")

    fig.suptitle(
        f"Matrizes de Confusão do EFC Ablado ({len(FINAL_EFC_FEATURES)} Atributos — Contagem Absoluta e % por Classe Real)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 0.90, 0.96])
    cbar_ax = fig.add_axes([0.915, 0.11, 0.02, 0.78])
    cbar = fig.colorbar(im_cm, cax=cbar_ax)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.set_ticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    cbar.set_label("Proporção por Classe Real (%)", fontsize=10.5, fontweight="bold", labelpad=8)
    cbar.ax.tick_params(labelsize=9.5)

    cm_path = figures_dir / "matriz_confusao_T2_T3.png"
    fig.savefig(cm_path, dpi=300)
    plt.close(fig)
    result["figures"]["matriz_confusao_T2_T3"] = str(cm_path)

    return result


def consolidate_detection_by_attack(
    detection_rows: List[Dict],
    fp_by_window: Optional[Dict[str, Tuple[int, int]]] = None,
) -> pd.DataFrame:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Consolida múltiplos arquivos `.txt` que pertençam ao mesmo `(window, attack_category, attack_type)`
    usando a soma exata de energia (`sum_energy`), gerando a Tabela 4.8 exata com Recall,
    Precisão e F1-score (avaliando cada ataque contra os falsos positivos benignos da respectiva janela).
    """
    cols_out = [
        "window",
        "attack_category",
        "attack_type",
        "total_flows",
        "detected_tau95",
        "recall_tau95",
        "precision_tau95",
        "f1_tau95",
        "detected_tau_cal",
        "recall_tau_cal",
        "precision_tau_cal",
        "f1_tau_cal",
        "mean_energy",
    ]
    if not detection_rows:
        return pd.DataFrame(columns=cols_out)

    df_raw = pd.DataFrame(detection_rows)
    if "sum_energy" not in df_raw.columns:
        df_raw["sum_energy"] = df_raw["mean_energy"] * df_raw["total_flows"]

    df_agg = (
        df_raw.groupby(["window", "attack_category", "attack_type"], as_index=False)
        .agg(
            total_flows=("total_flows", "sum"),
            detected_tau95=("detected_tau95", "sum"),
            detected_tau_cal=("detected_tau_cal", "sum"),
            sum_energy=("sum_energy", "sum"),
        )
    )

    # Mapeia os falsos positivos benignos (FP) de cada janela (T2 e T3) para tau_0.95 e tau_cal
    fp_map = fp_by_window or {}
    fp_95 = df_agg["window"].map(lambda w: int(fp_map.get(w, (0, 0))[0])).to_numpy(dtype=np.float64)
    fp_cal = df_agg["window"].map(lambda w: int(fp_map.get(w, (0, 0))[1])).to_numpy(dtype=np.float64)

    tot = df_agg["total_flows"].to_numpy(dtype=np.float64)
    tp_95 = df_agg["detected_tau95"].to_numpy(dtype=np.float64)
    tp_cal = df_agg["detected_tau_cal"].to_numpy(dtype=np.float64)

    rec_95 = np.divide(tp_95, tot, out=np.zeros_like(tp_95), where=tot > 0)
    prec_95 = np.divide(tp_95, tp_95 + fp_95, out=np.zeros_like(tp_95), where=(tp_95 + fp_95) > 0)
    f1_95 = np.divide(2.0 * prec_95 * rec_95, prec_95 + rec_95, out=np.zeros_like(tp_95), where=(prec_95 + rec_95) > 0)

    rec_cal = np.divide(tp_cal, tot, out=np.zeros_like(tp_cal), where=tot > 0)
    prec_cal = np.divide(tp_cal, tp_cal + fp_cal, out=np.zeros_like(tp_cal), where=(tp_cal + fp_cal) > 0)
    f1_cal = np.divide(2.0 * prec_cal * rec_cal, prec_cal + rec_cal, out=np.zeros_like(tp_cal), where=(prec_cal + rec_cal) > 0)

    df_agg["recall_tau95"] = np.round(rec_95, 4)
    df_agg["precision_tau95"] = np.round(prec_95, 4)
    df_agg["f1_tau95"] = np.round(f1_95, 4)
    df_agg["recall_tau_cal"] = np.round(rec_cal, 4)
    df_agg["precision_tau_cal"] = np.round(prec_cal, 4)
    df_agg["f1_tau_cal"] = np.round(f1_cal, 4)
    df_agg["mean_energy"] = (df_agg["sum_energy"] / df_agg["total_flows"]).round(4)
    return (
        df_agg[cols_out]
        .sort_values(["window", "attack_category", "attack_type"])
        .reset_index(drop=True)
    )


def compute_metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def build_feature_histograms(X_5: np.ndarray, max_bin: int = 64) -> Dict[str, np.ndarray]:
    hists: Dict[str, np.ndarray] = {}
    for idx, feat in enumerate(FINAL_EFC_FEATURES):
        if len(X_5) == 0:
            hists[feat] = np.zeros(max_bin, dtype=np.int64)
        else:
            col = np.clip(X_5[:, idx].astype(np.int64), 0, max_bin - 1)
            hists[feat] = np.bincount(col, minlength=max_bin).astype(np.int64)
    return hists


def compute_psi_and_wasserstein_from_histograms(
    hist_t1: Dict[str, np.ndarray],
    hist_t2: Dict[str, np.ndarray],
    hist_t3: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Calcula o PSI e a Distância de Wasserstein 1D de forma exata a partir dos histogramas
    discretos (`np.bincount`) dos fluxos benignos de `T1`, `T2` e `T3` para os 5 atributos ablados.
    """
    def _psi_from_counts(c_ref: np.ndarray, c_cur: np.ndarray, eps: float = 1e-4) -> float:
        # PSI = sum((q_i - p_i) * ln(q_i / p_i)), com piso `eps = 1e-4` para evitar log(0)
        n_ref = float(np.sum(c_ref))
        n_cur = float(np.sum(c_cur))
        if n_ref <= 0 or n_cur <= 0:
            return 0.0
        # Considera apenas os bins que tiveram pelo menos 1 ocorrência na janela de referência OU na atual
        active = (c_ref > 0) | (c_cur > 0)
        psi_val = 0.0
        for idx in np.where(active)[0]:
            p = max(float(c_ref[idx]) / n_ref, eps)
            q = max(float(c_cur[idx]) / n_cur, eps)
            psi_val += (q - p) * math.log(q / p)
        return float(psi_val)

    def _wasserstein_from_counts(c_ref: np.ndarray, c_cur: np.ndarray) -> float:
        # Distância de Wasserstein 1D (Earth Mover's Distance) discreta = soma de |CDF_ref - CDF_cur|
        n_ref = float(np.sum(c_ref))
        n_cur = float(np.sum(c_cur))
        if n_ref <= 0 or n_cur <= 0:
            return 0.0
        cdf_ref = np.cumsum(c_ref, dtype=np.float64) / n_ref
        cdf_cur = np.cumsum(c_cur, dtype=np.float64) / n_cur
        return float(np.sum(np.abs(cdf_ref[:-1] - cdf_cur[:-1])))

    rows: List[Dict] = []
    comparisons = [
        ("T1_vs_T2", hist_t1, hist_t2),
        ("T1_vs_T3", hist_t1, hist_t3),
        ("T2_vs_T3", hist_t2, hist_t3),
    ]
    # Laço duplo: para cada par de janelas (T1 vs T2, T1 vs T3, T2 vs T3) e cada uma das 5 features abladas,
    # calcula PSI, Wasserstein e classifica o nível de deriva segundo a regra de referência (<0.10 / 0.10-0.25 / >=0.25)
    for comp_name, h_ref, h_cur in comparisons:
        for feat in FINAL_EFC_FEATURES:
            c_ref = h_ref[feat]
            c_cur = h_cur[feat]
            psi = _psi_from_counts(c_ref, c_cur)
            w_dist = _wasserstein_from_counts(c_ref, c_cur)
            status = (
                "Estável (< 0.10)"
                if psi < 0.10
                else ("Mudança Moderada (0.10-0.25)" if psi < 0.25 else "Mudança Significativa (>= 0.25)")
            )
            rows.append({
                "comparison": comp_name,
                "feature": feat,
                "psi": round(psi, 5),
                "wasserstein": round(w_dist, 5),
                "psi_diagnosis": status,
            })

    return pd.DataFrame(rows)


def write_window_chunk_to_csv_and_labels(
    X_5: np.ndarray,
    records: np.ndarray,
    file_meta_by_id: Dict[int, Dict],
    split_csv_path: Path,
    labels_csv_path: Optional[Path],
    window_name: str,
    write_split_header: bool,
    write_labels_header: bool,
    predictions_csv_path: Optional[Path] = None,
    energies: Optional[np.ndarray] = None,
    tau_95: Optional[float] = None,
    tau_cal: Optional[float] = None,
    write_pred_header: bool = False,
) -> None:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Materializa um único chunk de `T1_ablado`, `T2_ablado` ou `T3_ablado` e grava em disco
    (`T*_ablado.csv`, `meta_ablado/labels/labels.csv` e opcionalmente `results_ablado/predictions_T*.csv`),
    liberando a memória imediatamente ao final do bloco.
    """
    df_feat = pd.DataFrame(X_5, columns=FINAL_EFC_FEATURES)
    fids = records["file_id"].astype(np.int32)
    labels = records["label"].astype(np.int8)

    atk_type_1 = {fid: str(m["attack_type"]) for fid, m in file_meta_by_id.items()}
    atk_cat_1 = {fid: str(m["attack_category"]) for fid, m in file_meta_by_id.items()}
    camp_1 = {
        fid: ("attack_capture_spoofing" if m["has_ip_spoofing"] else "attack_capture")
        for fid, m in file_meta_by_id.items()
    }
    evid_1 = {
        fid: (
            "exact=1;ip_corr:spoofing_capture_benign_criterion_false"
            if m["has_ip_spoofing"]
            else "exact=1;ip_corr:extranet_attacker"
        )
        for fid, m in file_meta_by_id.items()
    }
    camp_0 = {
        fid: ("benign_capture" if m["is_benign_capture"] else "concurrent_benign")
        for fid, m in file_meta_by_id.items()
    }
    evid_0 = {
        fid: (
            "exact=1;source:benign_file"
            if m["is_benign_capture"]
            else f"extracted_benign=1;from_attack_file:{m['source_file']}"
        )
        for fid, m in file_meta_by_id.items()
    }
    src_file_map = {fid: str(m["source_file"]) for fid, m in file_meta_by_id.items()}

    s_fid = pd.Series(fids)
    is_atk = labels == 1

    df_gt = pd.DataFrame({
        "label": labels,
        "attack_type": np.where(is_atk, s_fid.map(atk_type_1), "benign"),
        "attack_category": np.where(is_atk, s_fid.map(atk_cat_1), "Benign"),
        "campaign": np.where(is_atk, s_fid.map(camp_1), s_fid.map(camp_0)),
        "evidence": np.where(is_atk, s_fid.map(evid_1), s_fid.map(evid_0)),
        "source_file": s_fid.map(src_file_map),
    })

    df_out = pd.concat([df_feat, df_gt], axis=1)
    df_out.to_csv(
        split_csv_path,
        mode="w" if write_split_header else "a",
        header=write_split_header,
        index=False,
    )

    if labels_csv_path is not None:
        df_gt.assign(window=window_name).to_csv(
            labels_csv_path,
            mode="w" if write_labels_header else "a",
            header=write_labels_header,
            index=False,
        )

    if predictions_csv_path is not None and energies is not None and tau_95 is not None and tau_cal is not None:
        df_pred = df_gt.copy()
        df_pred["energy"] = energies
        df_pred["pred_tau95"] = (energies >= tau_95).astype(np.int8)
        df_pred["pred_tau_cal"] = (energies >= tau_cal).astype(np.int8)
        df_pred.to_csv(
            predictions_csv_path,
            mode="w" if write_pred_header else "a",
            header=write_pred_header,
            index=False,
        )


def iter_compact_bin_file_slice(
    bin_path: Path,
    start_row: int,
    end_row: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[np.ndarray]:
    """
    Lê em chunks de `chunk_size` o intervalo `[start_row, end_row)` de um arquivo binário
    `COMPACT_FLOW_DTYPE` usando `np.memmap`.
    """
    if not bin_path.exists() or end_row <= start_row:
        return
    total_rows = bin_path.stat().st_size // COMPACT_FLOW_DTYPE.itemsize
    end_clamped = min(end_row, total_rows)
    if end_clamped <= start_row:
        return

    mmap_arr = np.memmap(bin_path, dtype=COMPACT_FLOW_DTYPE, mode="r", shape=(total_rows,))
    for pos in range(start_row, end_clamped, chunk_size):
        nxt = min(pos + chunk_size, end_clamped)
        yield np.array(mmap_arr[pos:nxt], copy=True)
    del mmap_arr


# =========================================================================================
# 4. ORQUESTRADOR DA ETAPA 3 ABLADA (`run_stage3_ablated_split_train_evaluate_efc`)
# =========================================================================================

def run_stage3_ablated_split_train_evaluate_efc(
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DATASET_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    delete_tmp_cache: bool = False,
    skip_large_csv: bool = False,
) -> Dict:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Executa a Etapa 3 (Estudo de Ablação com 5 atributos, sem `svc_port_bucket_enc`,
    `src_subnet24_enc` e `dst_subnet24_enc`), salvando todos os resultados e artefatos
    em diretórios/arquivos com sufixo `_ablado` (`results_ablado/`, `meta_ablado/`,
    `T1_ablado.csv`, `discretization_ablado.json`, etc.) dentro de `<output_dir>/`.
    """
    out_root = Path(output_dir)
    global FINAL_EFC_FEATURES
    FINAL_EFC_FEATURES = get_active_efc_features()
    manifest = load_or_reconstruct_stage1_manifest(out_root)

    file_meta_by_id: Dict[int, Dict] = {
        int(k): v for k, v in manifest["file_meta_by_id"].items()
    }
    benign_bin_files: List[Tuple[Path, int]] = [
        (Path(item["bin_path"]), int(item["count"]))
        for item in manifest["benign_bin_entries"]
    ]
    attack_bin_files: List[Tuple[int, Path, int]] = [
        (int(item["file_id"]), Path(item["bin_path"]), int(item["count"]))
        for item in manifest["attack_bin_entries"]
    ]

    total_benign = sum(cnt for _, cnt in benign_bin_files)
    total_attack = sum(cnt for _, _, cnt in attack_bin_files)
    print(
        f"[ETAPA 3 — ABLADO] Blocos carregados da Etapa 1: Benignos={total_benign:,} | Ataques={total_attack:,} "
        f"| Atributos mantidos={len(FINAL_EFC_FEATURES)} ({', '.join(FINAL_EFC_FEATURES)}) "
        f"| skip_large_csv={skip_large_csv} | RAM atual: {get_current_rss_mb():.0f} MB",
        flush=True,
    )

    # 1. Carrega e ordena os fluxos benignos em T1 (50%), T2 (25%) e T3 (25%)
    benign_arrays: List[np.ndarray] = []
    for b_path, cnt in benign_bin_files:
        if b_path.exists() and cnt > 0:
            benign_arrays.append(np.fromfile(b_path, dtype=COMPACT_FLOW_DTYPE))

    if benign_arrays:
        all_benign_rec = np.concatenate(benign_arrays)
        benign_arrays.clear()
        order_b = np.argsort(all_benign_rec["ts_ns"], kind="mergesort")
        all_benign_rec = all_benign_rec[order_b]
        del order_b
    else:
        all_benign_rec = np.zeros(0, dtype=COMPACT_FLOW_DTYPE)
    gc.collect()

    n_b = len(all_benign_rec)
    cut1 = int(0.50 * n_b)
    cut2 = int(0.75 * n_b)

    t1_rec = all_benign_rec[:cut1].copy()
    t2_benign_rec = all_benign_rec[cut1:cut2].copy()
    t3_benign_rec = all_benign_rec[cut2:].copy()
    del all_benign_rec
    gc.collect()

    benign_windows_summary = summarize_benign_temporal_windows(
        t1_rec=t1_rec,
        t2_benign_rec=t2_benign_rec,
        t3_benign_rec=t3_benign_rec,
        file_meta_by_id=file_meta_by_id,
        print_report=True,
    )

    # 2. Ajusta discretization_ablado.json exclusivamente em T1 (100% benigno, até 30 estados: 0..29)
    print(
        f"[ETAPA 3 — ABLADO] Ajustando discretization_ablado.json em T1 ({len(t1_rec):,} fluxos benignos, n_bins={DEFAULT_N_BINS}) | "
        f"RAM: {get_current_rss_mb():.0f} MB...",
        flush=True,
    )
    discretization_json_path = out_root / "discretization_ablado.json"
    discretizer_spec = fit_numerical_discretizer_from_compact_array(
        t1_rec,
        n_bins=DEFAULT_N_BINS,
        winsor_quantile=DEFAULT_WINSOR_QUANTILE,
        json_path=discretization_json_path,
    )

    X_t1 = discretize_compact_records_to_5_features(t1_rec, discretizer_spec)
    hist_t1 = build_feature_histograms(X_t1)

    # 3. Treinamento One-Class do EFC em T1 com 4 atributos (categorical_columns=[0..3], n_bins=30)
    print(
        f"[ETAPA 3 — ABLADO] Treinando EnergyBasedFlowClassifier em T1 ({len(X_t1):,} fluxos, "
        f"categorical_columns=[0..{len(FINAL_EFC_FEATURES)-1}], n_bins={DEFAULT_N_BINS}) | RAM: {get_current_rss_mb():.0f} MB...",
        flush=True,
    )
    efc_model = InstalledEFCModelWrapper(
        n_bins=DEFAULT_N_BINS,
        cutoff_quantile=DEFAULT_CUTOFF_QUANTILE,
        pseudocounts=DEFAULT_PSEUDOCOUNT_ALPHA,
        batch_size=chunk_size,
        categorical_columns=list(range(len(FINAL_EFC_FEATURES))),
        use_fast_cython_energy=True,
    )
    efc_model.fit_array(X_t1)
    tau_95 = efc_model.tau_95
    energies_t1_b = efc_model.compute_energies_array(X_t1)
    print(
        f"[ETAPA 3 — ABLADO] EFC ajustado: max_bin_={efc_model.max_bin_} | tau_95={tau_95:.4f} "
        f"| RAM: {get_current_rss_mb():.0f} MB",
        flush=True,
    )

    # 4. Exporta T1_ablado.csv (pequeno) e opcionalmente inicia meta_ablado/labels/labels.csv
    labels_dir = out_root / "meta_ablado" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    labels_csv_path: Optional[Path] = None if skip_large_csv else (labels_dir / "labels.csv")
    t1_csv_path = out_root / "T1_ablado.csv"
    t2_csv_path = out_root / "T2_ablado.csv"
    t3_csv_path = out_root / "T3_ablado.csv"

    n_t1 = len(t1_rec)
    if n_t1 == 0:
        pd.DataFrame(columns=FINAL_EFC_FEATURES + GROUND_TRUTH_COLUMNS).to_csv(t1_csv_path, index=False)
        if labels_csv_path is not None:
            pd.DataFrame(columns=GROUND_TRUTH_COLUMNS + ["window"]).to_csv(labels_csv_path, index=False)
    else:
        for s_idx in range(0, n_t1, chunk_size):
            e_idx = min(s_idx + chunk_size, n_t1)
            write_window_chunk_to_csv_and_labels(
                X_t1[s_idx:e_idx],
                t1_rec[s_idx:e_idx],
                file_meta_by_id,
                t1_csv_path,
                labels_csv_path,
                "T1",
                write_split_header=(s_idx == 0),
                write_labels_header=(s_idx == 0),
            )
    del X_t1, t1_rec
    gc.collect()

    # 5. Energias benignas de T2 e T3 e calibração exata da grade de 1.000 quantis em T2
    print(
        f"[ETAPA 3 — ABLADO] Calculando energias benignas de T2 e T3 e definindo grade de calibração | "
        f"RAM: {get_current_rss_mb():.0f} MB...",
        flush=True,
    )
    X_t2_b = discretize_compact_records_to_5_features(t2_benign_rec, discretizer_spec)
    X_t3_b = discretize_compact_records_to_5_features(t3_benign_rec, discretizer_spec)

    hist_t2 = build_feature_histograms(X_t2_b)
    hist_t3 = build_feature_histograms(X_t3_b)

    energies_t2_b = efc_model.compute_energies_array(X_t2_b)
    energies_t3_b = efc_model.compute_energies_array(X_t3_b)

    quantiles_grid = np.arange(
        CALIBRATION_QUANTILE_MIN, CALIBRATION_QUANTILE_MAX + 1e-9, CALIBRATION_QUANTILE_STEP
    )
    if len(energies_t2_b) > 0:
        tau_grid = np.quantile(energies_t2_b, np.minimum(quantiles_grid, 1.0))
    else:
        tau_grid = np.repeat(tau_95, len(quantiles_grid))

    e_t2_b_sorted = np.sort(energies_t2_b)
    n_t2_b = len(energies_t2_b)
    fp_grid_t2 = (n_t2_b - np.searchsorted(e_t2_b_sorted, tau_grid, side="left")).astype(np.int64)
    del e_t2_b_sorted

    tp_grid_t2 = np.zeros(len(tau_grid), dtype=np.int64)
    n_t2_a_total = 0

    e_min_seen = min(
        [float(np.min(arr)) for arr in (energies_t1_b, energies_t2_b, energies_t3_b) if len(arr) > 0]
        or [0.0]
    )
    e_max_seen = max(
        [float(np.max(arr)) for arr in (energies_t1_b, energies_t2_b, energies_t3_b) if len(arr) > 0]
        or [100.0]
    )

    print(
        f"[ETAPA 3 — ABLADO] Varrendo fluxos de ataque de T2 em chunks para calibrar tau_cal | "
        f"RAM: {get_current_rss_mb():.0f} MB...",
        flush=True,
    )
    for idx_atk, (file_id, a_path, n_atk) in enumerate(attack_bin_files):
        mid = n_atk // 2 if n_atk > 1 else n_atk
        for rec_chunk in iter_compact_bin_file_slice(a_path, 0, mid, chunk_size=chunk_size):
            X_chk = discretize_compact_records_to_5_features(rec_chunk, discretizer_spec)
            e_chk = efc_model.compute_energies_array(X_chk)
            if len(e_chk) > 0:
                c_min = float(np.min(e_chk))
                c_max = float(np.max(e_chk))
                if c_min < e_min_seen:
                    e_min_seen = c_min
                if c_max > e_max_seen:
                    e_max_seen = c_max
            e_chk_sorted = np.sort(e_chk)
            n_chk = len(e_chk_sorted)
            tp_grid_t2 += (n_chk - np.searchsorted(e_chk_sorted, tau_grid, side="left"))
            n_t2_a_total += n_chk
            del X_chk, e_chk, e_chk_sorted, rec_chunk
        if (idx_atk + 1) % 25 == 0 or (idx_atk + 1) == len(attack_bin_files):
            gc.collect()
            print(
                f"    ... [Calibração T2 — Ablado] {idx_atk + 1}/{len(attack_bin_files)} arquivos de ataque varridos "
                f"({n_t2_a_total:,} fluxos) | RAM: {get_current_rss_mb():.0f} MB",
                flush=True,
            )

    results_dir = out_root / "results_ablado"
    results_dir.mkdir(parents=True, exist_ok=True)

    calibration_rows: List[Dict] = []
    best_q_idx = 0
    best_f1_t2 = -1.0
    for idx_q in range(len(tau_grid)):
        tp_q = int(tp_grid_t2[idx_q])
        fp_q = int(fp_grid_t2[idx_q])
        tn_q = int(n_t2_b - fp_q)
        fn_q = int(n_t2_a_total - tp_q)
        m_q = compute_metrics_from_counts(tp_q, fp_q, tn_q, fn_q)
        calibration_rows.append({
            "quantile_q": round(float(quantiles_grid[idx_q]), 3),
            "cutoff_tau": float(tau_grid[idx_q]),
            **m_q,
        })
        if m_q["f1"] > best_f1_t2:
            best_f1_t2 = m_q["f1"]
            best_q_idx = idx_q

    best_quantile = round(float(quantiles_grid[best_q_idx]), 4)
    tau_cal = float(tau_grid[best_q_idx])
    df_calibration_curve = pd.DataFrame(calibration_rows)
    df_calibration_curve.to_csv(results_dir / "calibration_curve_T2.csv", index=False)

    print(
        f"[ETAPA 3 — ABLADO] Limiar calibrado em T2: q*={best_quantile:.3f} -> tau_cal={tau_cal:.4f} "
        f"(tau_95={tau_95:.4f}, F1_T2={best_f1_t2:.4f})",
        flush=True,
    )

    # 6. Acumuladores em streaming para Tabela 4.9 e Histogramas (CSV + PNG) em results_ablado/
    e_span = max(e_max_seen - e_min_seen, 10.0)
    hist_lo = e_min_seen - 0.15 * e_span
    hist_hi = e_max_seen + 0.25 * e_span

    stats_t1_b = StreamingEnergyStats("T1", "Benigno", hist_min=hist_lo, hist_max=hist_hi)
    stats_t2_b = StreamingEnergyStats("T2", "Benigno", hist_min=hist_lo, hist_max=hist_hi)
    stats_t2_a = StreamingEnergyStats("T2", "Ataque", hist_min=hist_lo, hist_max=hist_hi)
    stats_t3_b = StreamingEnergyStats("T3", "Benigno", hist_min=hist_lo, hist_max=hist_hi)
    stats_t3_a = StreamingEnergyStats("T3", "Ataque", hist_min=hist_lo, hist_max=hist_hi)

    stats_t1_b.update(energies_t1_b)
    stats_t2_b.update(energies_t2_b)
    stats_t3_b.update(energies_t3_b)
    del energies_t1_b

    # 7. Exportação opcional dos CSVs gigantes de T2_ablado/T3_ablado e avaliação completa
    pred_t2_path = results_dir / "predictions_T2.csv"
    pred_t3_path = results_dir / "predictions_T3.csv"

    fp_t2_95 = int(np.sum(energies_t2_b >= tau_95))
    tn_t2_95 = n_t2_b - fp_t2_95
    fp_t2_cal = int(np.sum(energies_t2_b >= tau_cal))
    tn_t2_cal = n_t2_b - fp_t2_cal

    n_t3_b = len(energies_t3_b)
    fp_t3_95 = int(np.sum(energies_t3_b >= tau_95))
    tn_t3_95 = n_t3_b - fp_t3_95
    fp_t3_cal = int(np.sum(energies_t3_b >= tau_cal))
    tn_t3_cal = n_t3_b - fp_t3_cal

    e_t3_b_sorted = np.sort(energies_t3_b)
    fp_grid_t3 = (n_t3_b - np.searchsorted(e_t3_b_sorted, tau_grid, side="left")).astype(np.int64)
    del e_t3_b_sorted
    tp_grid_t3 = np.zeros(len(tau_grid), dtype=np.int64)

    t2_wrote = False
    if not skip_large_csv:
        for s_idx in range(0, n_t2_b, chunk_size):
            e_idx = min(s_idx + chunk_size, n_t2_b)
            write_window_chunk_to_csv_and_labels(
                X_t2_b[s_idx:e_idx],
                t2_benign_rec[s_idx:e_idx],
                file_meta_by_id,
                t2_csv_path,
                labels_csv_path,
                "T2",
                write_split_header=(not t2_wrote),
                write_labels_header=(n_t1 == 0 and not t2_wrote),
                predictions_csv_path=pred_t2_path,
                energies=energies_t2_b[s_idx:e_idx],
                tau_95=tau_95,
                tau_cal=tau_cal,
                write_pred_header=(not t2_wrote),
            )
            t2_wrote = True
    del X_t2_b, t2_benign_rec, energies_t2_b
    gc.collect()

    t3_wrote = False
    if not skip_large_csv:
        for s_idx in range(0, n_t3_b, chunk_size):
            e_idx = min(s_idx + chunk_size, n_t3_b)
            write_window_chunk_to_csv_and_labels(
                X_t3_b[s_idx:e_idx],
                t3_benign_rec[s_idx:e_idx],
                file_meta_by_id,
                t3_csv_path,
                labels_csv_path,
                "T3",
                write_split_header=(not t3_wrote),
                write_labels_header=(n_t1 == 0 and not t2_wrote and not t3_wrote),
                predictions_csv_path=pred_t3_path,
                energies=energies_t3_b[s_idx:e_idx],
                tau_95=tau_95,
                tau_cal=tau_cal,
                write_pred_header=(not t3_wrote),
            )
            t3_wrote = True
    del X_t3_b, t3_benign_rec, energies_t3_b
    gc.collect()

    tp_t2_95, tp_t2_cal = 0, 0
    tp_t3_95, tp_t3_cal = 0, 0
    n_t3_a_total = 0
    detection_rows: List[Dict] = []

    print(
        f"[ETAPA 3 — ABLADO] Avaliando ataques de T2 e T3 em chunks (Tabelas 4.8 e 4.9, skip_large_csv={skip_large_csv}) | "
        f"RAM: {get_current_rss_mb():.0f} MB...",
        flush=True,
    )
    attack_window_tracker = StreamingTemporalWindowTracker(("T2", "T3"))

    for idx_atk, (file_id, a_path, n_atk) in enumerate(attack_bin_files):
        meta = file_meta_by_id[file_id]
        atk_cat = str(meta["attack_category"])
        atk_type = str(meta["attack_type"])
        src_file = str(meta.get("source_file", atk_type))
        mid = n_atk // 2 if n_atk > 1 else n_atk

        tot_2, det95_2, detcal_2, sum_e2 = 0, 0, 0, 0.0
        for rec_chunk in iter_compact_bin_file_slice(a_path, 0, mid, chunk_size=chunk_size):
            attack_window_tracker.update("T2", rec_chunk["ts_ns"], src_file)
            X_chk = discretize_compact_records_to_5_features(rec_chunk, discretizer_spec)
            e_chk = efc_model.compute_energies_array(X_chk)
            stats_t2_a.update(e_chk)
            d95 = int(np.sum(e_chk >= tau_95))
            dcal = int(np.sum(e_chk >= tau_cal))
            tot_2 += len(e_chk)
            det95_2 += d95
            detcal_2 += dcal
            sum_e2 += float(np.sum(e_chk))

            if not skip_large_csv:
                write_window_chunk_to_csv_and_labels(
                    X_chk,
                    rec_chunk,
                    file_meta_by_id,
                    t2_csv_path,
                    labels_csv_path,
                    "T2",
                    write_split_header=(not t2_wrote),
                    write_labels_header=False,
                    predictions_csv_path=pred_t2_path,
                    energies=e_chk,
                    tau_95=tau_95,
                    tau_cal=tau_cal,
                    write_pred_header=(not t2_wrote),
                )
                t2_wrote = True
            del X_chk, e_chk, rec_chunk

        tp_t2_95 += det95_2
        tp_t2_cal += detcal_2
        if tot_2 > 0:
            detection_rows.append({
                "window": "T2",
                "attack_category": atk_cat,
                "attack_type": atk_type,
                "total_flows": tot_2,
                "detected_tau95": det95_2,
                "detected_tau_cal": detcal_2,
                "sum_energy": sum_e2,
            })

        tot_3, det95_3, detcal_3, sum_e3 = 0, 0, 0, 0.0
        for rec_chunk in iter_compact_bin_file_slice(a_path, mid, n_atk, chunk_size=chunk_size):
            attack_window_tracker.update("T3", rec_chunk["ts_ns"], src_file)
            X_chk = discretize_compact_records_to_5_features(rec_chunk, discretizer_spec)
            e_chk = efc_model.compute_energies_array(X_chk)
            stats_t3_a.update(e_chk)
            e_chk_sorted_3 = np.sort(e_chk)
            tp_grid_t3 += (len(e_chk_sorted_3) - np.searchsorted(e_chk_sorted_3, tau_grid, side="left"))
            del e_chk_sorted_3
            d95 = int(np.sum(e_chk >= tau_95))
            dcal = int(np.sum(e_chk >= tau_cal))
            tot_3 += len(e_chk)
            det95_3 += d95
            detcal_3 += dcal
            sum_e3 += float(np.sum(e_chk))

            if not skip_large_csv:
                write_window_chunk_to_csv_and_labels(
                    X_chk,
                    rec_chunk,
                    file_meta_by_id,
                    t3_csv_path,
                    labels_csv_path,
                    "T3",
                    write_split_header=(not t3_wrote),
                    write_labels_header=False,
                    predictions_csv_path=pred_t3_path,
                    energies=e_chk,
                    tau_95=tau_95,
                    tau_cal=tau_cal,
                    write_pred_header=(not t3_wrote),
                )
                t3_wrote = True
            del X_chk, e_chk, rec_chunk

        n_t3_a_total += tot_3
        tp_t3_95 += det95_3
        tp_t3_cal += detcal_3
        if tot_3 > 0:
            detection_rows.append({
                "window": "T3",
                "attack_category": atk_cat,
                "attack_type": atk_type,
                "total_flows": tot_3,
                "detected_tau95": det95_3,
                "detected_tau_cal": detcal_3,
                "sum_energy": sum_e3,
            })
        if (idx_atk + 1) % 25 == 0 or (idx_atk + 1) == len(attack_bin_files):
            gc.collect()
            print(
                f"    ... [Avaliação T2/T3 — Ablado] {idx_atk + 1}/{len(attack_bin_files)} ({atk_type}): "
                f"T2={tot_2:,} | T3={tot_3:,} | RAM: {get_current_rss_mb():.0f} MB",
                flush=True,
            )

    attack_windows_summary = attack_window_tracker.finalize(print_report=True)

    fn_t2_95 = n_t2_a_total - tp_t2_95
    fn_t2_cal = n_t2_a_total - tp_t2_cal
    fn_t3_95 = n_t3_a_total - tp_t3_95
    fn_t3_cal = n_t3_a_total - tp_t3_cal

    metrics_t2_tau95 = compute_metrics_from_counts(tp_t2_95, fp_t2_95, tn_t2_95, fn_t2_95)
    metrics_t2_cal = compute_metrics_from_counts(tp_t2_cal, fp_t2_cal, tn_t2_cal, fn_t2_cal)
    metrics_t3_tau95 = compute_metrics_from_counts(tp_t3_95, fp_t3_95, tn_t3_95, fn_t3_95)
    metrics_t3_cal = compute_metrics_from_counts(tp_t3_cal, fp_t3_cal, tn_t3_cal, fn_t3_cal)

    # Tabela 4.8 consolidada em results_ablado/detection_by_attack.csv
    fp_by_window = {"T2": (fp_t2_95, fp_t2_cal), "T3": (fp_t3_95, fp_t3_cal)}
    df_detection_by_attack = consolidate_detection_by_attack(detection_rows, fp_by_window=fp_by_window)
    df_detection_by_attack.to_csv(results_dir / "detection_by_attack.csv", index=False)

    # Tabela 4.9 + Histogramas em results_ablado/
    all_energy_stats = [stats_t1_b, stats_t2_b, stats_t2_a, stats_t3_b, stats_t3_a]
    df_energy_stats = pd.DataFrame([s.to_summary_row() for s in all_energy_stats])
    df_energy_stats.to_csv(results_dir / "energy_stats_by_class.csv", index=False)

    df_energy_hist, _ = build_energy_histograms_dataframe(all_energy_stats, n_display_bins=80)
    df_energy_hist.to_csv(results_dir / "energy_histograms_T2_T3.csv", index=False)

    calibration_rows_t3: List[Dict] = []
    for idx_q in range(len(tau_grid)):
        tp_q3 = int(tp_grid_t3[idx_q])
        fp_q3 = int(fp_grid_t3[idx_q])
        tn_q3 = int(n_t3_b - fp_q3)
        fn_q3 = int(n_t3_a_total - tp_q3)
        m_q3 = compute_metrics_from_counts(tp_q3, fp_q3, tn_q3, fn_q3)
        calibration_rows_t3.append({
            "quantile_q": round(float(quantiles_grid[idx_q]), 3),
            "cutoff_tau": float(tau_grid[idx_q]),
            **m_q3,
        })
    df_calibration_curve_t3 = pd.DataFrame(calibration_rows_t3)

    saved_figures = save_energy_histogram_figures(
        df_hist=df_energy_hist,
        figures_dir=results_dir / "figures",
        tau_95=tau_95,
        tau_cal=tau_cal,
        best_quantile=best_quantile,
        df_calibration_curve=df_calibration_curve,
        df_calibration_curve_t3=df_calibration_curve_t3,
        stats_t3_b=stats_t3_b,
        stats_t3_a=stats_t3_a,
    )

    roc_cm_info = save_roc_and_confusion_matrix_figures(
        stats_t2_b=stats_t2_b,
        stats_t2_a=stats_t2_a,
        stats_t3_b=stats_t3_b,
        stats_t3_a=stats_t3_a,
        metrics_t2_tau95=metrics_t2_tau95,
        metrics_t2_cal=metrics_t2_cal,
        metrics_t3_tau95=metrics_t3_tau95,
        metrics_t3_cal=metrics_t3_cal,
        tau_95=tau_95,
        tau_cal=tau_cal,
        best_quantile=best_quantile,
        figures_dir=results_dir / "figures",
    )
    saved_figures.update(roc_cm_info.get("figures", {}))

    # Tabela 4.10 (Drift benigno das 5 features abladas)
    df_drift = compute_psi_and_wasserstein_from_histograms(hist_t1, hist_t2, hist_t3)
    df_drift.to_csv(results_dir / "drift_benign_report.csv", index=False)

    summary = {
        "experiment_setup": f"ablated_{len(FINAL_EFC_FEATURES)}_features",
        "removed_features": ABLATED_REMOVED_FEATURES,
        "efc_package_module": getattr(efc, "__file__", "efc"),
        "chunk_size": chunk_size,
        "skip_large_csv": bool(skip_large_csv),
        "efc_config": {
            "n_bins": DEFAULT_N_BINS,
            "cutoff_quantile": DEFAULT_CUTOFF_QUANTILE,
            "pseudocounts": DEFAULT_PSEUDOCOUNT_ALPHA,
            "categorical_columns": efc_model.categorical_columns,
            "max_bin_inferred": efc_model.max_bin_,
        },
        "final_efc_features_table_4_4": FINAL_EFC_FEATURES,
        "ip_correlation_summary": manifest.get("ip_correlation_summary", []),
        "separated_csv_files": manifest.get("separated_csv_files", {}),
        "auc_roc": {
            "T2": roc_cm_info["auc_roc_T2"],
            "T3": roc_cm_info["auc_roc_T3"],
        },
        "figures": saved_figures,
        "window_sizes": {
            "T1_total": n_t1,
            "T2_total": n_t2_b + n_t2_a_total,
            "T3_total": n_t3_b + n_t3_a_total,
        },
        "benign_temporal_windows": benign_windows_summary,
        "attack_temporal_windows": attack_windows_summary,
        "thresholds": {
            "tau_95_initial_T1": tau_95,
            "tau_calibrated_T2": tau_cal,
            "calibrated_quantile_q_star": best_quantile,
        },
        "metrics_T2": {
            "tau_95": metrics_t2_tau95,
            "tau_calibrated": metrics_t2_cal,
        },
        "metrics_T3": {
            "tau_95": metrics_t3_tau95,
            "tau_calibrated": metrics_t3_cal,
        },
    }

    with open(results_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if delete_tmp_cache:
        shutil.rmtree(out_root / "_tmp_chunks", ignore_errors=True)

    return summary


# Alias de compatibilidade
run_stage2_split_train_evaluate_efc = run_stage3_ablated_split_train_evaluate_efc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ETAPA 3 (ESTUDO DE ABLAÇÃO) — Divisão temporal (T1, T2, T3), discretização híbrida "
            "e treinamento/avaliação Out-of-Core com 5 atributos (sem svc_port_bucket_enc, "
            "src_subnet24_enc e dst_subnet24_enc), salvando em results_ablado/."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DATASET_DIR,
        help="Diretório raiz onde a Etapa 1 salvou _tmp_chunks/ (default: dataset_efc_oliveira2026).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Quantidade máxima de fluxos por chunk em memória (default: 25000).",
    )
    parser.add_argument(
        "--skip-large-csv",
        action="store_true",
        help=(
            "Pula a escrita dos CSVs gigantes linha-a-linha (T2_ablado.csv, T3_ablado.csv, "
            "meta_ablado/labels/labels.csv, results_ablado/predictions_*.csv), mantendo "
            "T1_ablado.csv, todas as tabelas (4.5, 4.6, 4.8, 4.9, 4.10), JSONs e figuras PNG."
        ),
    )
    parser.add_argument(
        "--delete-tmp-cache",
        action="store_true",
        help="Remove a pasta _tmp_chunks/ após concluir a Etapa 3 (por padrão ela é mantida).",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    print("=" * 92, flush=True)
    print("ETAPA 3 (ESTUDO DE ABLAÇÃO — 5 ATRIBUTOS) — TREINAMENTO E AVALIAÇÃO EFC (EM CHUNKS)", flush=True)
    print("=" * 92, flush=True)
    res = run_stage3_ablated_split_train_evaluate_efc(
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        delete_tmp_cache=args.delete_tmp_cache,
        skip_large_csv=args.skip_large_csv,
    )

    print("\n[1] TAMANHO DAS JANELAS TEMPORAIS GERADAS:")
    ws = res["window_sizes"]
    print(f"  - T1 (Treino 100% Benigno) : {ws['T1_total']:,} fluxos")
    print(f"  - T2 (Validação/Calibração): {ws['T2_total']:,} fluxos")
    print(f"  - T3 (Teste Prospectivo)   : {ws['T3_total']:,} fluxos")

    print("\n[2] CONFIGURAÇÃO DO `EnergyBasedFlowClassifier` (CENÁRIO ABLADO — 5 ATRIBUTOS):")
    cfg = res["efc_config"]
    print("  - Atributos mantidos : " + ", ".join(res["final_efc_features_table_4_4"]))
    print("  - Atributos removidos: " + ", ".join(res["removed_features"]))
    print(
        f"  - Parâmetros         : n_bins={cfg['n_bins']} | categorical_columns={cfg['categorical_columns']} "
        f"| max_bin_={cfg['max_bin_inferred']}"
    )

    print("\n[3] DESEMPENHO GLOBAL EM T2 E T3 (LIMIAR CALIBRADO — results_ablado/):")
    m2 = res["metrics_T2"]["tau_calibrated"]
    m3 = res["metrics_T3"]["tau_calibrated"]
    print(
        f"  - T2 (Validação) : F1={m2['f1']:.4f} | Precision={m2['precision']:.4f} "
        f"| Recall={m2['recall']:.4f} | FPR={m2['fpr']:.4f}"
    )
    print(
        f"  - T3 (Prospectivo): F1={m3['f1']:.4f} | Precision={m3['precision']:.4f} "
        f"| Recall={m3['recall']:.4f} | FPR={m3['fpr']:.4f}"
    )
    if res.get("figures"):
        print("\n[4] FIGURAS PNG GERADAS EM results_ablado/figures/:")
        for k_fig, p_fig in res["figures"].items():
            print(f"  - {k_fig}: {p_fig}")
    print("=" * 92, flush=True)
