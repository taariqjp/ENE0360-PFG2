# -*- coding: utf-8 -*-
"""
=========================================================================================
ETAPA 1 — CRIAÇÃO, PURIFICAÇÃO POR CORRELAÇÃO DE IP E PRÉ-PROCESSAMENTO DO DATASET YAF (.TXT)
ARQUITETURA 100% OUT-OF-CORE EM CHUNKS (BAIXO CONSUMO DE MEMÓRIA RAM PARA WSL 8–12 GB)
=========================================================================================
O QUE ESTE ARQUIVO FAZ (ETAPA 1 ISOLADA):
  1. Descobre recursivamente todos os arquivos tabulares `.txt` gerados pelo `yafscii`
     na pasta de entrada (`--input-dir ./setup`);
  2. Carrega ou gera o arquivo `categoricals.json` com as enumerações das Partes A, B, C e D;
  3. Lê cada arquivo `.txt` em blocos de `chunk_size` linhas (padrão: `50.000`), aplicando:
     - Correlação de endereços IP (`sip` e `dip`) conforme a Seção 3.2 do plano:
       * Subcaso 2.1 (Capturas de ataque SEM falsificação de IP): critério de detecção de
         fluxo benigno = VERDADEIRO (extrai fluxos benignos concorrentes para `benign_flows.csv`
         e mantém fluxos com participação de `Attackers` `192.168.1.100`–`.105` como ataque);
       * Subcaso 2.2 (Capturas de ataque COM falsificação de IP e semelhantes, como `IP Spoofing`,
         `Synonymous IP Flood`, `ARP Spoofing`, `Impersonation`, `Mirai`): critério de detecção
         de fluxo benigno = FALSO (`allow_benign_extraction = False`), mantendo todos os fluxos
         da captura como ataque (`label = 1`);
  4. Grava incrementalmente (em modo streaming) os arquivos `.csv` separados:
     - `separated_csv/benign_flows.csv`
     - `separated_csv/attack_flows_all.csv`
     - `separated_csv/attacks/<attack_type>.csv`
  5. Calcula de forma 100% vetorizada dentro de cada chunk as variáveis numéricas base
     (`bytes = oct + roct`, `packets = pkt + rpkt`, `duration`, `ts_ns`) e os 5 atributos
     categóricos codificados (`proto_enc`, `svc_port_bucket_enc`, `direction_enc`,
     `src_subnet24_enc`, `dst_subnet24_enc`), salvando os blocos binários compactos
     (`_tmp_chunks/*.bin`) e o manifesto `preprocessed_manifest.json` que serão consumidos
     diretamente pelo script da Etapa 2 (`etapa2_treinar_avaliar_efc.py`).
=========================================================================================
"""

import argparse
import gc
import json
import re
import shutil
import warnings
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =========================================================================================
# 1. CONSTANTES GLOBAIS, TOPOLOGIA DATASENSE E ENUMERAÇÕES OFICIAIS (`categoricals.json`)
# =========================================================================================

YAF_TXT_COLUMNS: List[str] = [
    "start-time", "end-time", "duration", "rtt", "proto", "sip", "sp",
    "dip", "dp", "iflags", "uflags", "riflags", "ruflags", "isn", "risn",
    "tag", "rtag", "pkt", "oct", "rpkt", "roct", "end-reason",
]

ESSENTIAL_YAF_COLS: List[str] = [
    "start-time", "duration", "proto", "sip", "sp", "dip", "dp", "pkt", "oct", "rpkt", "roct"
]

# Estrutura binária compacta em disco (36 bytes por fluxo) compartilhada com a Etapa 2
COMPACT_FLOW_DTYPE = np.dtype([
    ("ts_ns", "<i8"),               # 8 bytes: timestamp em nanosegundos
    ("bytes", "<i8"),               # 8 bytes: oct + roct
    ("packets", "<i8"),             # 8 bytes: pkt + rpkt
    ("duration", "<f4"),            # 4 bytes: duration
    ("proto_enc", "i1"),            # 1 byte : 0..2
    ("svc_port_bucket_enc", "i1"),  # 1 byte : 0..50
    ("direction_enc", "i1"),        # 1 byte : 0..8
    ("src_subnet24_enc", "i1"),     # 1 byte : 0..6
    ("dst_subnet24_enc", "i1"),     # 1 byte : 0..6
    ("label", "i1"),                # 1 byte : 0 ou 1
    ("file_id", "<i2"),             # 2 bytes: índice do arquivo .txt de origem
    ("pad", "<i4"),                 # 4 bytes: alinhamento
])

DEFAULT_CHUNK_SIZE: int = 25_000
DEFAULT_INPUT_YAF_TXT_DIR: str = "./setup"
DEFAULT_OUTPUT_DATASET_DIR: str = "dataset_efc_oliveira2026"

# Mapeamento de Endereços IP dos 7 Grupos da Topologia DataSense
DATASENSE_GROUP_IPS: Dict[str, Set[str]] = {
    "Network Infrastructure": {
        "192.168.1.1", "192.168.1.200", "192.168.1.205", "192.168.1.210",
        "192.168.1.255", "255.255.255.255", "224.0.0.251", "239.255.255.250", "0.0.0.0"
    },
    "Brokers & Edge Nodes": {
        "192.168.1.193", "192.168.1.195"
    },
    "IIoT / IoT Sensors": {
        f"192.168.1.{last_octet}" for last_octet in range(10, 24)
    },
    "Cameras": {
        f"192.168.1.{last_octet}" for last_octet in range(50, 58)
    },
    "Smart Plugs": {
        f"192.168.1.{last_octet}" for last_octet in range(80, 94)
    },
    "Attackers": {
        f"192.168.1.{last_octet}" for last_octet in range(100, 106)
    },
}

ATTACKERS_EXTRANET_IPS: Set[str] = DATASENSE_GROUP_IPS["Attackers"]
LEGITIMATE_LAN_IPS: Set[str] = (
    DATASENSE_GROUP_IPS["Network Infrastructure"]
    | DATASENSE_GROUP_IPS["Brokers & Edge Nodes"]
    | DATASENSE_GROUP_IPS["IIoT / IoT Sensors"]
    | DATASENSE_GROUP_IPS["Cameras"]
    | DATASENSE_GROUP_IPS["Smart Plugs"]
)

SUBNET_GROUP_ENCODING: Dict[str, int] = {
    "Network Infrastructure": 0,
    "Brokers & Edge Nodes": 1,
    "IIoT / IoT Sensors": 2,
    "Cameras": 3,
    "Smart Plugs": 4,
    "Attackers": 5,
    "Cloud": 6,
}

FLAT_IP_TO_GROUP_CODE: Dict[str, int] = {
    ip_addr: SUBNET_GROUP_ENCODING[grp_name]
    for grp_name, ip_set in DATASENSE_GROUP_IPS.items()
    for ip_addr in ip_set
}

PROTO_ENCODING: Dict[str, int] = {
    "TCP": 0,
    "UDP": 1,
    "undef": 2,
}

DIRECTION_ENCODING: Dict[str, int] = {
    "intra": 0,             # LAN -> LAN
    "lan2wan": 1,           # LAN -> WAN
    "wan2lan": 2,           # WAN -> LAN
    "wan2wan": 3,           # WAN -> WAN
    "lan2extranet": 4,      # LAN -> Extranet
    "extranet2lan": 5,      # Extranet -> LAN
    "extranet2wan": 6,      # Extranet -> WAN
    "wan2extranet": 7,      # WAN -> Extranet
    "extranet2extranet": 8, # Extranet -> Extranet
}

ZONE_MATRIX_DIRECTION_CODE: np.ndarray = np.array(
    [
        [0, 4, 1],  # src: LAN(0)      -> dst: LAN(0)=0, Extranet(1)=4, WAN(2)=1
        [5, 8, 6],  # src: Extranet(1) -> dst: LAN(0)=5, Extranet(1)=8, WAN(2)=6
        [2, 7, 3],  # src: WAN(2)      -> dst: LAN(0)=2, Extranet(1)=7, WAN(2)=3
    ],
    dtype=np.int8,
)

# Lista pré-conhecida das Top-50 portas de serviço (Parte B — `svc_port_bucket_enc`)
KNOWN_TOP_50_PORTS: List[int] = [
    5353,  # mDNS (Multicast DNS)
    137,   # NetBIOS Name Service (NBNS)
    1900,  # SSDP / UPnP (Simple Service Discovery Protocol)
    0,     # Sem porta de transporte (ICMP, ARP ou fluxo não TCP/UDP no YAF)
    771,   # ICMP Destination Unreachable - Port Unreachable (256*3 + 3 no YAF)
    123,   # NTP (Network Time Protocol)
    20002, # DNP3 / Serviço corporativo / IIoT
    443,   # HTTPS (HTTP Secure / TLS)
    53,    # DNS (Domain Name System)
    29810, # Descoberta de dispositivos Omada SDN (TP-Link)
    49153, # Porta efêmera / Dinâmica (RPC do Windows)
    1883,  # MQTT (Message Queuing Telemetry Transport)
    32100, # Protocolo Cloud P2P / Câmeras IP (iLnkP2P)
    34048, # DCERPC / Serviço associado a vulnerabilidades
    80,    # HTTP (Hypertext Transfer Protocol)
    19302, # Google STUN / WebRTC
    50003, # Porta efêmera / Dinâmica
    49160, # Porta efêmera / Dinâmica (RPC do Windows)
    67,    # DHCP Server (Bootstrap Protocol)
    68,    # DHCP Client (Bootstrap Protocol)
    6667,  # IRC (Internet Relay Chat)
    5223,  # Apple Push Notification Service (APNs)
    54988, # Porta efêmera / Dinâmica
    49184, # Porta efêmera / Dinâmica (RPC do Windows)
    769,   # ICMP Destination Unreachable - Host Unreachable (256*3 + 1 no YAF)
    8886,  # OMED Service / API e transferência
    853,   # DoT (DNS over TLS)
    5222,  # XMPP Client Connection (Jabber)
    54583, # Porta efêmera / Dinâmica
    41950, # Porta efêmera / Dinâmica
    49178, # Porta efêmera / Dinâmica (RPC do Windows)
    49158, # Porta efêmera / Dinâmica (RPC do Windows)
    49154, # Porta efêmera / Dinâmica (RPC do Windows)
    49582, # Porta efêmera / Dinâmica
    5338,  # Serviço corporativo / Proprietário
    49171, # Porta efêmera / Dinâmica (RPC do Windows)
    49164, # Porta efêmera / Dinâmica (RPC do Windows)
    49181, # Porta efêmera / Dinâmica (RPC do Windows)
    36295, # Porta efêmera / Dinâmica
    50696, # Porta efêmera / Dinâmica
    49172, # Porta efêmera / Dinâmica (RPC do Windows)
    49173, # Porta efêmera / Dinâmica (RPC do Windows)
    49175, # Porta efêmera / Dinâmica (RPC do Windows)
    45219, # Porta efêmera / Dinâmica
    19296, # Porta efêmera / Dinâmica
    36608, # Porta efêmera / Dinâmica
    49159, # Porta efêmera / Dinâmica (RPC do Windows)
    41214, # Porta efêmera / Dinâmica
    32791, # Porta efêmera / Dinâmica
    7000,  # Serviço corporativo / Proprietário / AFS
]

SVC_PORT_BUCKET_ENCODING: Dict[str, int] = {
    str(port): idx for idx, port in enumerate(KNOWN_TOP_50_PORTS)
}
SVC_PORT_BUCKET_ENCODING["other"] = 50

SPOOFING_AND_SIMILAR_KEYWORDS: Tuple[str, ...] = (
    "spoof",
    "synonymous",
    "arp_spoof",
    "arp-spoof",
    "arpspoof",
    "impersonat",
    "mirai",
    "mitm",
)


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
# 2. FUNÇÕES DE LEITURA EM CHUNKS, CORRELAÇÃO DE IP, SEPARAÇÃO EM CSV E PRÉ-PROCESSAMENTO
# =========================================================================================

def load_or_create_categoricals_json(json_path: Union[str, Path] = "categoricals.json") -> Dict:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Carrega o arquivo `categoricals.json` se já existir ou cria-o com todas as enumerações
    das Partes A, B, C e D da Etapa 2.3, garantindo que `svc_port_bucket_enc` esteja sempre
    sincronizado com a lista `KNOWN_TOP_50_PORTS` definida neste script.
    """
    path = Path(json_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            categoricals_data = json.load(f)
        # Garante sincronismo de svc_port_bucket_enc com KNOWN_TOP_50_PORTS do script
        if categoricals_data.get("svc_port_bucket_enc") != SVC_PORT_BUCKET_ENCODING:
            categoricals_data["svc_port_bucket_enc"] = SVC_PORT_BUCKET_ENCODING
            with open(path, "w", encoding="utf-8") as f:
                json.dump(categoricals_data, f, indent=2, ensure_ascii=False)
        return categoricals_data

    categoricals_data = {
        "metadata": {
            "description": (
                "Mapeamento de categorias fixas para codificação dos atributos categóricos "
                "(Partes A, B, C e D da Etapa 2.3) seguindo Oliveira (2026) adaptado à "
                "topologia DataSense com 3 zonas (LAN, Extranet, WAN)."
            ),
            "features_encoded": [
                "proto_enc",
                "svc_port_bucket_enc",
                "direction_enc",
                "src_subnet24_enc",
                "dst_subnet24_enc",
            ],
        },
        "proto_enc": PROTO_ENCODING,
        "direction_enc": DIRECTION_ENCODING,
        "src_subnet24_enc": SUBNET_GROUP_ENCODING,
        "dst_subnet24_enc": SUBNET_GROUP_ENCODING,
        "svc_port_bucket_enc": SVC_PORT_BUCKET_ENCODING,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(categoricals_data, f, indent=2, ensure_ascii=False)
    return categoricals_data


def discover_yaf_txt_files(
    input_dir: Optional[Union[str, Path]] = None,
    benign_dir: Optional[Union[str, Path]] = None,
    attack_dir: Optional[Union[str, Path]] = None,
    explicit_txt_files: Optional[List[Union[str, Path]]] = None,
) -> List[Path]:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Localiza recursivamente em disco todos os arquivos `.txt` gerados pelo `yafscii`.
    """
    # Lista acumuladora com todos os caminhos encontrados antes da remoção de duplicatas
    discovered: List[Path] = []

    # Caso 1: o usuário passou explicitamente uma lista de arquivos ou pastas
    if explicit_txt_files:
        # Percorre cada item informado na lista explícita
        for p in explicit_txt_files:
            path_obj = Path(p)
            # Se for um arquivo .txt individual, adiciona diretamente
            if path_obj.is_file() and path_obj.suffix.lower() == ".txt":
                discovered.append(path_obj.resolve())
            # Se for uma pasta, busca recursivamente todos os .txt em subpastas (rglob)
            elif path_obj.is_dir():
                discovered.extend(sorted(path_obj.rglob("*.txt")))

    # Caso 2: o usuário informou um diretório/arquivo específico para capturas benignas (--benign-dir)
    if benign_dir:
        b_path = Path(benign_dir)
        if b_path.is_file():
            discovered.append(b_path.resolve())
        elif b_path.is_dir():
            discovered.extend(sorted(b_path.rglob("*.txt")))

    # Caso 3: o usuário informou um diretório/arquivo específico para capturas de ataque (--attack-dir)
    if attack_dir:
        a_path = Path(attack_dir)
        if a_path.is_file():
            discovered.append(a_path.resolve())
        elif a_path.is_dir():
            discovered.extend(sorted(a_path.rglob("*.txt")))

    # Caso 4 (mais comum): se nada foi coletado acima, usa o diretório raiz padrão (--input-dir ./setup)
    if input_dir and not discovered:
        in_path = Path(input_dir)
        if in_path.is_file() and in_path.suffix.lower() == ".txt":
            discovered.append(in_path.resolve())
        elif in_path.is_dir():
            discovered.extend(sorted(in_path.rglob("*.txt")))

    # Deduplicação preservando a ordem determinística de descoberta
    unique_files: List[Path] = []
    seen: Set[Path] = set()
    for fpath in discovered:
        resolved = fpath.resolve()
        # Só adiciona se o caminho absoluto ainda não tiver sido visto
        if resolved not in seen:
            seen.add(resolved)
            unique_files.append(resolved)

    # Se nenhum .txt foi localizado em nenhum caminho, interrompe com erro explicativo
    if not unique_files:
        raise FileNotFoundError(
            "Nenhum arquivo '.txt' gerado pelo yafscii foi encontrado nos caminhos informados.\n"
            f"  - input_dir : {input_dir}\n"
            f"  - benign_dir: {benign_dir}\n"
            f"  - attack_dir: {attack_dir}\n"
            "Informe o diretório contendo seus arquivos .txt via `--input-dir <pasta>`."
        )

    return unique_files


def infer_ground_truth_from_txt_filename(txt_path: Union[str, Path]) -> Dict[str, Union[str, int, bool]]:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Infere se a captura é benigna ou de ataque, qual o `attack_type` e `attack_category`,
    e se envolve falsificação de IP e semelhantes (`has_ip_spoofing`), caso em que o critério
    de detecção de fluxo benigno é FALSO.
    """
    path_obj = Path(txt_path)
    # Normaliza nome do arquivo (sem extensão) e caminho completo em minúsculas para comparações seguras
    stem_lower = path_obj.stem.lower()
    full_lower = str(path_obj).replace("\\", "/").lower()

    # Condicional 1: se o caminho/nome indicar captura benigna (ex.: pasta benign_data/ ou "normal"),
    # marca imediatamente como captura puramente benigna (sem spoofing)
    if "benign" in full_lower or "normal" in stem_lower:
        return {
            "is_benign_capture": True,
            "attack_type": "benign",
            "attack_category": "Benign",
            "has_ip_spoofing": False,
            "source_file": path_obj.name,
        }

    # Condicional 2 (cadeia if/elif/else): identifica a macro-categoria do ataque pelo nome/caminho.
    # A ordem importa: "ddos" precisa ser testado ANTES de "dos" (pois "dos" é substring de "ddos"),
    # e "recon" precisa vir ANTES de "arp" (para que "recon/arp-ping" caia em Recon e não em MITM).
    if "ddos" in full_lower:
        category = "DDoS"
    elif "dos" in full_lower:
        category = "DoS"
    elif "recon" in full_lower or "scan" in full_lower:
        category = "Recon"
    elif "web" in full_lower or "sql" in full_lower or "xss" in full_lower or "cmd" in full_lower:
        category = "Web"
    elif "brute" in full_lower or "dictionary" in full_lower:
        category = "Bruteforce"
    elif "mitm" in full_lower or "spoof" in full_lower or "arp" in full_lower or "impersonat" in full_lower:
        category = "MITM"
    elif "malware" in full_lower or "mirai" in full_lower:
        category = "Malware"
    else:
        category = "Attack"

    # Higieniza o nome do cenário para usar como `attack_type` (substitui caracteres especiais por "_")
    attack_type_clean = re.sub(r"[^a-zA-Z0-9_\-]+", "_", path_obj.stem).strip("_").lower()

    # Condicional 3: decide se o cenário tem falsificação de IP (Subcaso 2.2) ou não (Subcaso 2.1).
    # - Cenários de reconhecimento (`recon`, `arp-ping`) NÃO falsificam IPs de sensores legítimos -> False.
    # - Demais cenários: verifica se alguma palavra-chave de SPOOFING_AND_SIMILAR_KEYWORDS aparece no caminho.
    if "recon" in full_lower or "arp-ping" in full_lower or "arp_ping" in full_lower:
        has_ip_spoofing = False
    else:
        has_ip_spoofing = any(kw in full_lower for kw in SPOOFING_AND_SIMILAR_KEYWORDS)

    return {
        "is_benign_capture": False,
        "attack_type": attack_type_clean,
        "attack_category": category,
        "has_ip_spoofing": has_ip_spoofing,
        "source_file": path_obj.name,
    }


def iter_yaf_txt_chunks(
    txt_path: Union[str, Path],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[pd.DataFrame]:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Lê um arquivo `.txt` do `yafscii` em blocos de no máximo `chunk_size` linhas por vez,
    usando um gerador (`yield`) para nunca carregar o arquivo inteiro na memória RAM.
    """
    path_obj = Path(txt_path)
    # Buffer temporário em memória que acumula até `chunk_size` linhas já quebradas em 22 colunas
    rows: List[List[str]] = []
    active_columns: List[str] = list(YAF_TXT_COLUMNS)
    n_expected: int = len(active_columns)
    essential_set: Set[str] = set(ESSENTIAL_YAF_COLS)

    def _rows_to_df(batch_rows: List[List[str]]) -> pd.DataFrame:
        # Converte o lote de listas em DataFrame com as colunas reais do cabeçalho (ou fallback YAF_TXT_COLUMNS)
        df_chunk = pd.DataFrame(batch_rows, columns=active_columns)
        # Remove espaços em branco laterais das colunas de chave (IP origem, IP destino e protocolo)
        df_chunk["sip"] = df_chunk["sip"].astype(str).str.strip()
        df_chunk["dip"] = df_chunk["dip"].astype(str).str.strip()
        df_chunk["proto"] = df_chunk["proto"].astype(str).str.strip()
        # Descarta linhas corrompidas/incompletas onde sip, dip ou proto estejam vazios
        valid_mask = (df_chunk["sip"] != "") & (df_chunk["dip"] != "") & (df_chunk["proto"] != "")
        return df_chunk.loc[valid_mask].reset_index(drop=True)

    # Abre o arquivo .txt em modo streaming (lê 1 linha do disco por iteração do laço `for`)
    with open(path_obj, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            # Pula linhas vazias, comentários (#) ou separadores visuais (---) gerados pelo yafscii
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            # Pula linhas de rodapé/resumo do yafscii ("totalFlows", "summary")
            if "totalFlows" in line or line.lower().startswith("summary"):
                continue
            # Pula qualquer linha que não seja tabular delimitada por pipe "|"
            if "|" not in line:
                continue

            # Divide a linha nas colunas separadas por "|" removendo espaços extras de cada célula
            parts = [cell.strip() for cell in line.split("|")]
            # Detecta a linha de cabeçalho ("start-time|end-time|...") e sincroniza a ordem real das colunas
            if parts[0].lower() in ("start-time", "starttime"):
                if essential_set.issubset(set(parts)):
                    active_columns = parts
                    n_expected = len(active_columns)
                continue

            # Garante exatamente `n_expected` (22) colunas: trunca se houver extras ou completa com ""
            if len(parts) >= n_expected:
                parts = parts[:n_expected]
            else:
                parts = parts + [""] * (n_expected - len(parts))
            rows.append(parts)

            # Quando o buffer atinge `chunk_size` linhas (ex.: 25.000), entrega o DataFrame via `yield`
            # e limpa imediatamente a lista `rows` para manter a RAM constante
            if len(rows) >= chunk_size:
                df_out = _rows_to_df(rows)
                rows.clear()
                if not df_out.empty:
                    yield df_out

    # Após o fim do arquivo, entrega o último bloco residual (se sobrou menos que `chunk_size` linhas)
    if rows:
        df_out = _rows_to_df(rows)
        rows.clear()
        if not df_out.empty:
            yield df_out


def correlate_ip_and_purify_flows(
    df_raw: pd.DataFrame,
    file_meta: Dict[str, Union[str, int, bool]],
    inplace: bool = False,
) -> pd.DataFrame:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Executa a Correlação de Endereços IP (`sip` e `dip`) da Seção 3.2 do plano sobre um chunk,
    atribuindo os rótulos de ground truth (Níveis 1, 2 e 3) de forma vetorizada.
    """
    # Guarda de segurança: se o chunk estiver vazio, retorna imediatamente sem processar
    if df_raw.empty:
        return df_raw if inplace else df_raw.copy()

    # Se inplace=True, modifica o DataFrame recebido diretamente para economizar RAM
    df = df_raw if inplace else df_raw.copy()
    source_file = str(file_meta["source_file"])
    is_benign_capture = bool(file_meta["is_benign_capture"])
    has_ip_spoofing = bool(file_meta["has_ip_spoofing"])
    scenario_attack_type = str(file_meta["attack_type"])
    scenario_attack_category = str(file_meta["attack_category"])

    # Máscara booleana vetorizada: True quando o IP de origem OU o IP de destino pertence
    # à zona Extranet / grupo Attackers (192.168.1.100 a 192.168.1.105)
    involved_extranet = (
        df["sip"].isin(ATTACKERS_EXTRANET_IPS) | df["dip"].isin(ATTACKERS_EXTRANET_IPS)
    )

    # CASO 1: Captura originalmente benigna (pasta benign_data/)
    if is_benign_capture:
        # Controle de sanidade: se existir qualquer pacote residual com IP de atacante, remove-o
        if involved_extranet.any():
            df = df.loc[~involved_extranet].reset_index(drop=True)
        df["label"] = np.int8(0)
        df["attack_type"] = "benign"
        df["attack_category"] = "Benign"
        df["campaign"] = "benign_capture"
        df["evidence"] = "exact=1;source:benign_file"
        df["source_file"] = source_file
        return df

    # CASO 2: Captura de ataque -> define se é permitido extrair fluxos benignos concorrentes
    allow_benign_extraction = not has_ip_spoofing

    # SUBCASO 2.2: Ataque COM falsificação de IP (spoofing) ou similares -> critério benigno = FALSO.
    # Como o atacante pode forjar IPs da LAN, NÃO podemos confiar no IP para extrair benignos;
    # logo, TODOS os fluxos do chunk permanecem rotulados como ataque (label = 1).
    if not allow_benign_extraction:
        df["label"] = np.int8(1)
        df["attack_type"] = scenario_attack_type
        df["attack_category"] = scenario_attack_category
        df["campaign"] = "attack_capture_spoofing"
        df["evidence"] = "exact=1;ip_corr:spoofing_capture_benign_criterion_false"
        df["source_file"] = source_file
        return df

    # SUBCASO 2.1: Ataque SEM falsificação de IP -> critério benigno = VERDADEIRO.
    # Usa `np.where(condição, valor_se_True, valor_se_False)` para rotular vetorizadamente:
    # - Se envolve Extranet/Attackers (True)  -> label = 1 (Ataque do cenário atual)
    # - Se ocorre só entre LAN/WAN (False)    -> label = 0 (Benigno concorrente extraído)
    df["label"] = np.where(involved_extranet, 1, 0).astype(np.int8)
    df["attack_type"] = np.where(involved_extranet, scenario_attack_type, "benign")
    df["attack_category"] = np.where(involved_extranet, scenario_attack_category, "Benign")
    df["campaign"] = np.where(involved_extranet, "attack_capture", "concurrent_benign")
    df["evidence"] = np.where(
        involved_extranet,
        "exact=1;ip_corr:extranet_attacker",
        f"extracted_benign=1;from_attack_file:{source_file}",
    )
    df["source_file"] = source_file
    return df


def append_chunk_to_separated_csv_files(
    df_chunk_purified: pd.DataFrame,
    output_dir: Union[str, Path],
    initialized_files: Set[Path],
    saved_paths: Dict[str, Path],
) -> None:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Grava incrementalmente (`mode='a'`) um único chunk já purificado nos arquivos `.csv` de
    `separated_csv/` (`benign_flows.csv`, `attack_flows_all.csv` e `attacks/<attack_type>.csv`).
    """
    sep_dir = Path(output_dir) / "separated_csv"
    attacks_dir = sep_dir / "attacks"
    sep_dir.mkdir(parents=True, exist_ok=True)
    attacks_dir.mkdir(parents=True, exist_ok=True)

    benign_csv_path = sep_dir / "benign_flows.csv"
    attack_all_csv_path = sep_dir / "attack_flows_all.csv"
    saved_paths["benign_flows"] = benign_csv_path
    saved_paths["attack_flows_all"] = attack_all_csv_path

    # Filtra apenas os fluxos benignos (label == 0) deste chunk
    df_b = df_chunk_purified.loc[df_chunk_purified["label"] == 0]
    if not df_b.empty:
        # Se o arquivo ainda não foi criado nesta execução, abre em modo escrita ("w") com cabeçalho;
        # nos chunks seguintes, abre em modo append ("a") sem repetir o cabeçalho.
        write_header = benign_csv_path not in initialized_files
        df_b.to_csv(
            benign_csv_path,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
        )
        initialized_files.add(benign_csv_path)

    # Filtra apenas os fluxos de ataque (label == 1) deste chunk
    df_a = df_chunk_purified.loc[df_chunk_purified["label"] == 1]
    if not df_a.empty:
        # Grava no consolidado geral de ataques (attack_flows_all.csv)
        write_header = attack_all_csv_path not in initialized_files
        df_a.to_csv(
            attack_all_csv_path,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
        )
        initialized_files.add(attack_all_csv_path)

        # Agrupa por `attack_type` para salvar cada tipo de ataque em seu próprio CSV individual
        for attack_type, df_sub in df_a.groupby("attack_type"):
            safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(attack_type)).strip("_")
            sub_path = attacks_dir / f"{safe_name}.csv"
            write_sub_header = sub_path not in initialized_files
            df_sub.to_csv(
                sub_path,
                mode="w" if write_sub_header else "a",
                header=write_sub_header,
                index=False,
            )
            initialized_files.add(sub_path)
            saved_paths[f"attack_{safe_name}"] = sub_path


def extract_base_numerical_and_ports(df: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Etapa 2.1: Calcula `bytes = oct + roct`, `packets = pkt + rpkt` e higieniza `duration`, `sp`, `dp`.
    """
    out = df if inplace else df.copy()
    # Converte strings numéricas do yafscii para inteiros de 64 bits; valores inválidos viram 0
    # e negativos são truncados em 0 (`clip(lower=0)`).
    oct_v = pd.to_numeric(out["oct"], errors="coerce").fillna(0).clip(lower=0).to_numpy(dtype=np.int64)
    roct_v = pd.to_numeric(out["roct"], errors="coerce").fillna(0).clip(lower=0).to_numpy(dtype=np.int64)
    pkt_v = pd.to_numeric(out["pkt"], errors="coerce").fillna(0).clip(lower=0).to_numpy(dtype=np.int64)
    rpkt_v = pd.to_numeric(out["rpkt"], errors="coerce").fillna(0).clip(lower=0).to_numpy(dtype=np.int64)

    # Soma volume de ida + volta (bidirecional do YAF): oct + roct e pkt + rpkt
    out["bytes"] = np.clip(oct_v + roct_v, 0, None)
    out["packets"] = np.clip(pkt_v + rpkt_v, 0, None)
    out["duration"] = (
        pd.to_numeric(out["duration"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .astype(np.float32)
    )

    # Laço sobre porta de origem ("sp") e porta de destino ("dp"): garante inteiro válido em [0, 65535]
    for pcol in ("sp", "dp"):
        out[pcol] = (
            pd.to_numeric(out[pcol], errors="coerce")
            .fillna(0)
            .clip(lower=0, upper=65535)
            .astype(np.int32)
        )
    return out


def encode_categorical_features(
    df: pd.DataFrame,
    categoricals_spec: Dict,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Etapa 2.3 (Partes A, B, C e D): Codifica de forma 100% vetorizada os 5 atributos categóricos
    finais da Tabela 4.4 (`proto_enc`, `svc_port_bucket_enc`, `direction_enc`,
    `src_subnet24_enc`, `dst_subnet24_enc`) como `int8`.
    """
    out = df if inplace else df.copy()

    # --- PARTE A: Protocolo (`proto_enc`: 0=TCP, 1=UDP, 2=undef) ---
    proto_map = categoricals_spec["proto_enc"]
    tcp_code = np.int8(proto_map.get("TCP", 0))
    udp_code = np.int8(proto_map.get("UDP", 1))
    undef_code = np.int8(proto_map.get("undef", 2))

    # Aceita tanto número IANA ("6", "17") quanto sigla textual ("TCP", "UDP"); qualquer outro vira "undef"
    proto_raw = out["proto"].astype(str).str.strip().str.upper()
    out["proto_enc"] = np.where(
        proto_raw.isin(["6", "TCP"]),
        tcp_code,
        np.where(proto_raw.isin(["17", "UDP"]), udp_code, undef_code),
    ).astype(np.int8)

    # --- PARTE B: Bucket de Porta de Serviço (`svc_port_bucket_enc`: 0..49 Top-50, 50="other") ---
    port_map = categoricals_spec.get("svc_port_bucket_enc", SVC_PORT_BUCKET_ENCODING)
    # Suporta tanto dicionário {"5353": 0, ..., "other": 50} quanto lista ordenada de portas
    if isinstance(port_map, dict):
        # Filtra apenas chaves numéricas (ignora a chave textual "other" na conversão para int)
        port_int_to_code: Dict[int, int] = {
            int(k): int(v)
            for k, v in port_map.items()
            if str(k).strip().isdigit()
        }
        other_code = int(port_map.get("other", 50))
    else:
        port_int_to_code = {
            int(p): idx for idx, p in enumerate(port_map) if str(p).strip().isdigit()
        }
        other_code = 50
    known_top50_set = set(port_int_to_code.keys())

    # Verifica vetorizadamente se a porta de origem (sp) e/ou de destino (dp) está na lista Top-50
    sp_arr = out["sp"].to_numpy(dtype=np.int32)
    dp_arr = out["dp"].to_numpy(dtype=np.int32)
    sp_in = np.isin(sp_arr, list(known_top50_set))
    dp_in = np.isin(dp_arr, list(known_top50_set))

    # Regra de seleção da porta de serviço representativa do fluxo:
    # - Escolhe `sp` se APENAS `sp` está nas Top-50, OU se ambas estão mas `sp` é porta bem conhecida
    #   (< 1024) e `dp` é efêmera (>= 1024);
    # - Caso contrário, usa `dp` se `dp` estiver nas Top-50;
    # - Se nenhuma das duas estiver nas Top-50, recebe -1 (que vira `other_code = 50` no `.fillna`).
    choose_sp = (sp_in & ~dp_in) | (sp_in & dp_in & (sp_arr < 1024) & (dp_arr >= 1024))
    chosen_port = np.where(choose_sp, sp_arr, np.where(dp_in, dp_arr, -1))
    out["svc_port_bucket_enc"] = (
        pd.Series(chosen_port, index=out.index)
        .map(port_int_to_code)
        .fillna(other_code)
        .astype(np.int8)
    )

    # --- PARTE D: Contexto Topológico (`src_subnet24_enc` e `dst_subnet24_enc`: 0..6) ---
    # Consulta o dicionário IP -> grupo DataSense (0..5); qualquer IP externo não listado cai em 6 ("Cloud")
    src_codes = out["sip"].map(FLAT_IP_TO_GROUP_CODE).fillna(6).astype(np.int8).to_numpy()
    dst_codes = out["dip"].map(FLAT_IP_TO_GROUP_CODE).fillna(6).astype(np.int8).to_numpy()
    out["src_subnet24_enc"] = src_codes
    out["dst_subnet24_enc"] = dst_codes

    # --- PARTE C: Direção do Tráfego (`direction_enc`: 0..8 via matriz 3x3 de zonas) ---
    # Converte o código do grupo (0..6) para o índice de zona:
    # - Grupos 0..4 -> Zona 0 (LAN)
    # - Grupo 5     -> Zona 1 (Extranet / Attackers)
    # - Grupo 6     -> Zona 2 (WAN / Cloud)
    src_zone = np.where(src_codes <= 4, 0, np.where(src_codes == 5, 1, 2))
    dst_zone = np.where(dst_codes <= 4, 0, np.where(dst_codes == 5, 1, 2))
    # Indexação matricial vetorizada 3x3: mapeia o par (src_zone, dst_zone) diretamente para 0..8
    out["direction_enc"] = ZONE_MATRIX_DIRECTION_CODE[src_zone, dst_zone]

    return out


def chunk_df_to_compact_struct_array(df_ess: pd.DataFrame, file_id: int) -> np.ndarray:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Empacota um chunk já enriquecido em um array NumPy estruturado (`COMPACT_FLOW_DTYPE`,
    36 bytes por fluxo) para gravação imediata em disco.
    """
    n = len(df_ess)
    arr = np.zeros(n, dtype=COMPACT_FLOW_DTYPE)
    ts_parsed = pd.to_datetime(df_ess["start-time"], errors="coerce")
    arr["ts_ns"] = ts_parsed.astype("datetime64[ns]").astype("int64").to_numpy(dtype=np.int64)
    arr["bytes"] = df_ess["bytes"].to_numpy(dtype=np.int64)
    arr["packets"] = df_ess["packets"].to_numpy(dtype=np.int64)
    arr["duration"] = df_ess["duration"].to_numpy(dtype=np.float32)
    arr["proto_enc"] = df_ess["proto_enc"].to_numpy(dtype=np.int8)
    arr["svc_port_bucket_enc"] = df_ess["svc_port_bucket_enc"].to_numpy(dtype=np.int8)
    arr["direction_enc"] = df_ess["direction_enc"].to_numpy(dtype=np.int8)
    arr["src_subnet24_enc"] = df_ess["src_subnet24_enc"].to_numpy(dtype=np.int8)
    arr["dst_subnet24_enc"] = df_ess["dst_subnet24_enc"].to_numpy(dtype=np.int8)
    arr["label"] = df_ess["label"].to_numpy(dtype=np.int8)
    arr["file_id"] = np.int16(file_id)
    return arr


# =========================================================================================
# 3. ORQUESTRADOR DA ETAPA 1 (`run_stage1_preprocess_dataset`)
# =========================================================================================

def run_stage1_preprocess_dataset(
    input_dir: Optional[Union[str, Path]] = DEFAULT_INPUT_YAF_TXT_DIR,
    benign_dir: Optional[Union[str, Path]] = None,
    attack_dir: Optional[Union[str, Path]] = None,
    txt_files: Optional[List[Union[str, Path]]] = None,
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DATASET_DIR,
    categoricals_path: Union[str, Path] = "categoricals.json",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    fresh: bool = False,
    skip_separated_csv: bool = False,
) -> Dict:
    """
    O QUE ESTA FUNÇÃO FAZ:
    Executa exclusivamente a Etapa 1 (leitura dos `.txt` em chunks, purificação por IP,
    exportação de `separated_csv/` e geração dos blocos pré-processados em `_tmp_chunks/`
    com `preprocessed_manifest.json`), mantendo o consumo de RAM estável (~300 MB).
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "_tmp_chunks"

    if fresh and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    categoricals_spec = load_or_create_categoricals_json(categoricals_path)

    discovered_txt_files = discover_yaf_txt_files(
        input_dir=input_dir,
        benign_dir=benign_dir,
        attack_dir=attack_dir,
        explicit_txt_files=txt_files,
    )

    print(
        f"[ETAPA 1] {len(discovered_txt_files)} arquivo(s) .txt encontrado(s). "
        f"Iniciando pré-processamento Out-of-Core (chunk_size={chunk_size:,})...",
        flush=True,
    )

    initialized_csv_files: Set[Path] = set()
    separated_csv_paths: Dict[str, Path] = {
        "benign_flows": out_root / "separated_csv" / "benign_flows.csv",
        "attack_flows_all": out_root / "separated_csv" / "attack_flows_all.csv",
    }
    ip_correlation_report: List[Dict] = []
    file_meta_by_id: Dict[str, Dict] = {}
    benign_bin_entries: List[Dict] = []
    attack_bin_entries: List[Dict] = []

    # Laço principal da Etapa 1: processa 1 arquivo .txt por vez para manter o uso de RAM baixo
    for file_id, txt_path in enumerate(discovered_txt_files):
        # Infere rótulos do cenário e se há IP spoofing a partir do nome/caminho do arquivo .txt
        meta = infer_ground_truth_from_txt_filename(txt_path)
        file_meta_by_id[str(file_id)] = meta

        # Define os caminhos dos arquivos binários (benigno e ataque) e do checkpoint JSON deste arquivo
        b_bin_path = tmp_dir / f"file_{file_id:04d}_benign.bin"
        a_bin_path = tmp_dir / f"file_{file_id:04d}_attack.bin"
        ckpt_json_path = tmp_dir / f"file_{file_id:04d}_done.json"

        # Checkpoint / Resume automático por arquivo .txt:
        # Se --fresh NÃO foi passado e o arquivo já possui checkpoint de conclusão, pula a leitura do .txt!
        # Além disso, se `has_ip_spoofing` mudou de True -> False (ex.: arp-ping), reclassifica direto no .bin!
        if not fresh and ckpt_json_path.exists():
            try:
                with open(ckpt_json_path, "r", encoding="utf-8") as jf:
                    ckpt = json.load(jf)
                # Confirma que o checkpoint pertence exatamente a este arquivo e foi concluído sem interrupção
                if ckpt.get("source_file") == meta["source_file"] and ckpt.get("completed") is True:
                    old_spoof = ckpt.get("report", {}).get("has_ip_spoofing")
                    # Condicional de reparo in-place: se antes estava marcado como spoofing=True e agora é False,
                    # separa benignos e ataques diretamente pelo campo `subnet24_enc == 5` (Attackers) no .bin
                    if old_spoof is True and meta["has_ip_spoofing"] is False and a_bin_path.exists():
                        arr = np.fromfile(a_bin_path, dtype=COMPACT_FLOW_DTYPE)
                        involved_extranet = (arr["src_subnet24_enc"] == 5) | (arr["dst_subnet24_enc"] == 5)
                        arr_atk = arr[involved_extranet].copy()
                        arr_ben = arr[~involved_extranet].copy()
                        del arr
                        # Se extraiu fluxos benignos concorrentes, grava (ou anexa) em file_XXXX_benign.bin
                        if len(arr_ben) > 0:
                            arr_ben["label"] = np.int8(0)
                            if b_bin_path.exists():
                                prev_b = np.fromfile(b_bin_path, dtype=COMPACT_FLOW_DTYPE)
                                arr_ben = np.concatenate([prev_b, arr_ben])
                            arr_ben.tofile(b_bin_path)
                        n_b_new = int(b_bin_path.stat().st_size // COMPACT_FLOW_DTYPE.itemsize) if b_bin_path.exists() else 0
                        # Se restaram fluxos de ataque, regrava file_XXXX_attack.bin; caso contrário remove o arquivo vazio
                        if len(arr_atk) > 0:
                            arr_atk["label"] = np.int8(1)
                            arr_atk.tofile(a_bin_path)
                            n_a_new = len(arr_atk)
                        else:
                            a_bin_path.unlink(missing_ok=True)
                            n_a_new = 0
                        # Atualiza as contagens e flags dentro do checkpoint JSON
                        ckpt["benign_flows_assigned"] = n_b_new
                        ckpt["attack_flows_assigned"] = n_a_new
                        ckpt["report"]["has_ip_spoofing"] = False
                        ckpt["report"]["benign_detection_criterion"] = True
                        ckpt["report"]["benign_flows_assigned"] = n_b_new
                        ckpt["report"]["attack_flows_assigned"] = n_a_new
                        with open(ckpt_json_path, "w", encoding="utf-8") as jf_out:
                            json.dump(ckpt, jf_out, indent=2)
                        print(
                            f"  [CORRIGIDO NO .BIN] ({file_id + 1}/{len(discovered_txt_files)}) "
                            f"{meta['source_file']:<32} -> Benignos extraídos: {n_b_new:>7,} | Ataques: {n_a_new:>9,}",
                            flush=True,
                        )

                    # Recupera as contagens do checkpoint e registra os arquivos binários no manifesto final
                    n_total_file = int(ckpt["total_flows"])
                    n_benign_file = int(ckpt["benign_flows_assigned"])
                    n_attack_file = int(ckpt["attack_flows_assigned"])
                    if n_benign_file > 0 and b_bin_path.exists():
                        benign_bin_entries.append({
                            "file_id": file_id,
                            "bin_path": str(b_bin_path),
                            "count": n_benign_file,
                        })
                    if n_attack_file > 0 and a_bin_path.exists():
                        attack_bin_entries.append({
                            "file_id": file_id,
                            "bin_path": str(a_bin_path),
                            "count": n_attack_file,
                        })
                    ip_correlation_report.append(ckpt["report"])
                    # Marca os CSVs já existentes como inicializados para evitar sobrescrever cabeçalhos
                    initialized_csv_files.add(separated_csv_paths["benign_flows"])
                    initialized_csv_files.add(separated_csv_paths["attack_flows_all"])
                    safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(meta["attack_type"])).strip("_")
                    sub_csv = out_root / "separated_csv" / "attacks" / f"{safe_name}.csv"
                    if n_attack_file > 0:
                        initialized_csv_files.add(sub_csv)
                        separated_csv_paths[f"attack_{safe_name}"] = sub_csv
                    print(
                        f"  [CACHE-OK] ({file_id + 1}/{len(discovered_txt_files)}) {meta['source_file']:<32} | "
                        f"Total: {n_total_file:>9,} | Benignos: {n_benign_file:>7,} | "
                        f"Ataques: {n_attack_file:>9,} | RAM: {get_current_rss_mb():.0f} MB",
                        flush=True,
                    )
                    # Pula direto para o próximo arquivo .txt do laço externo
                    continue
            except Exception:
                # Se o checkpoint estiver corrompido, ignora o erro e reprocessa este .txt normalmente
                pass

        # Limpa eventuais restos de execuções interrompidas antes de reprocessar este arquivo .txt
        b_bin_path.unlink(missing_ok=True)
        a_bin_path.unlink(missing_ok=True)

        n_total_file = 0
        n_benign_file = 0
        n_attack_file = 0
        chunk_counter = 0

        # Abre os dois arquivos binários de saída (benigno e ataque) e processa o .txt em chunks
        with open(b_bin_path, "wb") as bf, open(a_bin_path, "wb") as af:
            # Laço interno: cada iteração recebe um DataFrame de até `chunk_size` (25.000) fluxos
            for df_raw_chunk in iter_yaf_txt_chunks(txt_path, chunk_size=chunk_size):
                chunk_counter += 1
                # Passo A: aplica a correlação de IP e purificação (Subcasos 2.1 e 2.2)
                df_purified_chunk = correlate_ip_and_purify_flows(df_raw_chunk, meta, inplace=True)
                del df_raw_chunk

                # Atualiza os contadores acumulados deste arquivo .txt
                n_total_file += len(df_purified_chunk)
                n_b_chunk = int((df_purified_chunk["label"] == 0).sum())
                n_a_chunk = int((df_purified_chunk["label"] == 1).sum())
                n_benign_file += n_b_chunk
                n_attack_file += n_a_chunk

                # 1) Escrita incremental (streaming) em `separated_csv/` (pulada se --skip-separated-csv)
                if not skip_separated_csv:
                    append_chunk_to_separated_csv_files(
                        df_purified_chunk, out_root, initialized_csv_files, separated_csv_paths
                    )

                # 2) Mantém apenas as colunas essenciais e libera o DataFrame grande de 22 colunas
                df_ess = df_purified_chunk[ESSENTIAL_YAF_COLS + ["label"]].copy()
                del df_purified_chunk

                # Extrai bytes/packets/duration/portas e codifica os 5 atributos categóricos em int8
                extract_base_numerical_and_ports(df_ess, inplace=True)
                encode_categorical_features(df_ess, categoricals_spec, inplace=True)

                # 3) Empacota o chunk em registro binário compacto (36 bytes/fluxo) e grava em disco
                struct_arr = chunk_df_to_compact_struct_array(df_ess, file_id)
                del df_ess

                # Separa por máscara booleana e grava benignos (label==0) em bf e ataques (label==1) em af
                b_mask = struct_arr["label"] == 0
                if np.any(b_mask):
                    bf.write(struct_arr[b_mask].tobytes())
                a_mask = ~b_mask
                if np.any(a_mask):
                    af.write(struct_arr[a_mask].tobytes())
                del struct_arr

                # A cada 10 chunks (250.000 fluxos), força coleta de lixo (gc) e imprime progresso/RAM
                if chunk_counter % 10 == 0:
                    gc.collect()
                    print(
                        f"    ... [{file_id + 1}/{len(discovered_txt_files)}] {meta['source_file']}: "
                        f"{n_total_file:,} fluxos processados | RAM: {get_current_rss_mb():.0f} MB",
                        flush=True,
                    )

        # Registra o binário de benignos no manifesto se houve pelo menos 1 fluxo benigno;
        # caso contrário, apaga o arquivo .bin vazio para manter `_tmp_chunks/` limpo
        if n_benign_file > 0:
            benign_bin_entries.append({
                "file_id": file_id,
                "bin_path": str(b_bin_path),
                "count": n_benign_file,
            })
        else:
            b_bin_path.unlink(missing_ok=True)

        # Mesmo procedimento para o binário de ataques
        if n_attack_file > 0:
            attack_bin_entries.append({
                "file_id": file_id,
                "bin_path": str(a_bin_path),
                "count": n_attack_file,
            })
        else:
            a_bin_path.unlink(missing_ok=True)

        rep_entry = {
            "source_file": meta["source_file"],
            "is_benign_capture": meta["is_benign_capture"],
            "has_ip_spoofing": meta["has_ip_spoofing"],
            "benign_detection_criterion": False if meta["has_ip_spoofing"] else True,
            "total_flows": n_total_file,
            "benign_flows_assigned": n_benign_file,
            "attack_flows_assigned": n_attack_file,
        }
        ip_correlation_report.append(rep_entry)

        with open(ckpt_json_path, "w", encoding="utf-8") as jf:
            json.dump(
                {
                    "source_file": meta["source_file"],
                    "completed": True,
                    "total_flows": n_total_file,
                    "benign_flows_assigned": n_benign_file,
                    "attack_flows_assigned": n_attack_file,
                    "report": rep_entry,
                },
                jf,
                indent=2,
            )

        gc.collect()
        print(
            f"  [OK] ({file_id + 1}/{len(discovered_txt_files)}) {meta['source_file']:<32} | "
            f"Total: {n_total_file:>9,} | Benignos: {n_benign_file:>7,} | "
            f"Ataques: {n_attack_file:>9,} | RAM: {get_current_rss_mb():.0f} MB",
            flush=True,
        )

    total_benign = sum(int(item["count"]) for item in benign_bin_entries)
    total_attack = sum(int(item["count"]) for item in attack_bin_entries)

    manifest = {
        "output_dir": str(out_root),
        "categoricals_path": str(categoricals_path),
        "chunk_size": chunk_size,
        "total_benign_flows": total_benign,
        "total_attack_flows": total_attack,
        "file_meta_by_id": file_meta_by_id,
        "benign_bin_entries": benign_bin_entries,
        "attack_bin_entries": attack_bin_entries,
        "separated_csv_files": {k: str(v) for k, v in separated_csv_paths.items()},
        "ip_correlation_summary": ip_correlation_report,
    }

    manifest_path = tmp_dir / "preprocessed_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)

    print(
        f"\n[ETAPA 1 CONCLUÍDA] Total Benignos={total_benign:,} | Total Ataques={total_attack:,}\n"
        f"  - Manifesto salvo em: {manifest_path}\n"
        f"  - CSVs separados em : {out_root / 'separated_csv'}\n"
        f"  - Próximo passo     : python etapa2_treinar_avaliar_efc.py --output-dir {out_root}",
        flush=True,
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ETAPA 1 — Leitura em chunks dos arquivos .txt (yafscii), correlação de IP, "
            "exportação de separated_csv/ e geração dos blocos pré-processados."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=DEFAULT_INPUT_YAF_TXT_DIR,
        help="Diretório raiz contendo os arquivos .txt gerados pelo yafscii (default: ./setup).",
    )
    parser.add_argument(
        "--benign-dir",
        type=str,
        default=None,
        help="Diretório (ou arquivo .txt) opcional específico para as capturas benignas.",
    )
    parser.add_argument(
        "--attack-dir",
        type=str,
        default=None,
        help="Diretório (ou arquivo .txt) opcional específico para as capturas de ataque.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DATASET_DIR,
        help="Diretório de saída do dataset (default: dataset_efc_oliveira2026).",
    )
    parser.add_argument(
        "--categoricals",
        type=str,
        default="categoricals.json",
        help="Caminho para o arquivo categoricals.json.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Quantidade máxima de fluxos por chunk em memória (default: 25000).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignora o checkpoint anterior em _tmp_chunks/ e reprocessa todos os arquivos .txt do zero.",
    )
    parser.add_argument(
        "--skip-separated-csv",
        action="store_true",
        help="Não reescreve os arquivos de texto em separated_csv/ (muito mais rápido caso separated_csv/ já exista).",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    print("=" * 92, flush=True)
    print("ETAPA 1 — CRIAÇÃO, CORRELAÇÃO DE IP E PRÉ-PROCESSAMENTO DO DATASET YAF (.TXT)", flush=True)
    print("=" * 92, flush=True)
    run_stage1_preprocess_dataset(
        input_dir=args.input_dir,
        benign_dir=args.benign_dir,
        attack_dir=args.attack_dir,
        output_dir=args.output_dir,
        categoricals_path=args.categoricals,
        chunk_size=args.chunk_size,
        fresh=args.fresh,
        skip_separated_csv=args.skip_separated_csv,
    )
    print("=" * 92, flush=True)
