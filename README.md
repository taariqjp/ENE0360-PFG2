# NIDS Baseado em Fluxos IPFIX em Ambientes IIoT: Construção de Dataset e Avaliação do Classificador EFC sob Deriva Temporal

Repositório oficial com o código-fonte, arquivos de configuração, levantamento das Top-50 portas benignas e resultados experimentais do Trabalho de Conclusão de Curso (TCC) submetido ao Departamento de Engenharia Elétrica (ENE) da Faculdade de Tecnologia (FT) da **Universidade de Brasília (UnB)**.

- **Autor:** Taariq de Jesus Padilha
- **Orientador:** Prof. Dr. João José Costa Gondim (UnB/FT/ENE)
- **Curso:** Engenharia de Redes de Comunicação (2026)

---

## Visão Geral do Projeto

Este trabalho adapta a metodologia de construção de *datasets* realistas sob deriva temporal de **Oliveira (2025, 2026)** às capturas brutas (`.pcap`) do *benchmark* **DataSense** (Firouzi et al., 2025) para avaliação *one-class* do **Classificador de Fluxos Baseado em Energia (EFC)** em redes de Internet das Coisas Industrial (IIoT).

O *pipeline* é organizado em quatro estágios reprodutíveis em arquitetura *Out-of-Core* (`chunk_size = 25.000`, serialização compacta em 36 bytes/fluxo):

1. **Extração IPFIX (`scripts/yaf_300s.sh`)**: conversão das capturas `.pcap`/`.pcapng` via sensor **YAF 3.0** (`--flow-stats`, `--idle-timeout=300`, `--active-timeout=86400`) e exportação tabular via `yafscii`.
2. **Levantamento de Portas (`scripts/top_ports_all.py`)**: identificação empírica das Top-50 portas exclusivamente nas capturas benignas (`scripts/top_portas_combinado.csv`) para evitar vazamento de portas de ataque.
3. **Etapa 1 (`etapa1_preprocessar_dataset_yaf.py`)**: ingestão em *streaming*, correlação topológica de endereços IP (separando capturas benignas puras, ataques sem *spoofing* com extração de benignos concorrentes e cenários com *spoofing*/*Mirai*), codificação categórica (`categoricals.json`) e gravação em blocos binários (`_tmp_chunks/*.bin`).
4. **Etapa 2 (`etapa2_treinar_avaliar_efc.py` / `.ipynb`) e Etapa 3 (`etapa3_treinar_avaliar_efc_ablado.py` / `.ipynb`)**: particionamento cronológico estrito (`T1` 50% treino / `T2` 25% validação e calibração / `T3` 25% teste prospectivo), discretização híbrida ajustada exclusivamente sobre `T1`, treinamento *one-class* do pacote oficial `efc`, avaliação completa (8 atributos) em `results/` e avaliação por ablação (5 atributos comportamentais/direcionais) em `results_ablado/`.

---

## Estrutura do Repositório

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── categoricals.json                       # Especificação das variáveis categóricas (Partes A–D)
├── etapa1_preprocessar_dataset_yaf.py      # Etapa 1: purificação Out-of-Core e compactação binária
├── etapa2_treinar_avaliar_efc.py           # Etapa 2: divisão temporal, EFC (8 atributos) e métricas
├── etapa2_treinar_avaliar_efc.ipynb        # Notebook equivalente da Etapa 2
├── etapa3_treinar_avaliar_efc_ablado.py    # Etapa 3: avaliação por ablação (5 atributos)
├── etapa3_treinar_avaliar_efc_ablado.ipynb # Notebook equivalente da Etapa 3
├── scripts/
│   ├── yaf_300s.sh                         # Script em lote YAF + yafscii
│   ├── top_ports_all.py                    # Levantamento das Top-50 portas benignas
│   ├── top_portas_combinado.csv            # Top-50 portas combinadas (sp + dp) extraídas do benigno
│   ├── discretization.json                 # Parâmetros de discretização ajustados em T1 (Etapa 2)
│   └── discretization_ablado.json          # Parâmetros de discretização ajustados em T1 (Etapa 3)
├── results/
│   ├── metrics_summary.json                # Métricas consolidadas do Cenário 1 (8 atributos)
│   └── figures/                            # Gráficos (estabilidade, calibração, FPR/FNR, ROC, CM)
└── results_ablado/
    ├── metrics_summary.json                # Métricas consolidadas do Cenário 2 (Ablação — 5 atributos)
    └── figures/                            # Gráficos do cenário ablado
```

> **Nota sobre os arquivos de captura e fluxos extraídos:** Os arquivos brutos `.pcap` do *DataSense* e os arquivos compactados `.zip`/`.txt` de fluxos YAF extraídos (que ultrapassam 4 GB no total) **não estão versionados neste repositório** devido ao limite de tamanho do GitHub. Apenas o arquivo leve `scripts/top_portas_combinado.csv` e as configurações/resultados consolidados acompanham este código.

---

## Pré-Requisitos e Instalação (Ubuntu 26.04.1 LTS / WSL2)

Todos os experimentos foram executados em **Ubuntu 26.04.1 LTS** (via **WSL2**), com compilação nativa do extrator YAF e do pacote oficial do EFC.

### 1. Ambiente Python (Miniconda)

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc

conda create -n EFC python=3.12 ipykernel -y
conda activate EFC

pip install cython numpy setuptools wheel
pip install joblib threadpoolctl
conda install pandas scikit-learn openpyxl -y
pip install matplotlib
# Opcional (caso utilize ambientes com PyTorch/CUDA):
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

### 2. Dependências de Sistema, `libfixbuf` e YAF 3.0

Instale as bibliotecas de desenvolvimento exigidas para compilar o extrator IPFIX a partir do código-fonte oficial da CERT/SEI (`https://tools.netsa.cert.org/`):

```bash
sudo apt update
sudo apt install -y build-essential libglib2.0-dev pkg-config libpcap-dev

# Verificar dependências instaladas
dpkg -l | grep -E "libglib2.0|libpcap"
```

#### Compilação do `libfixbuf-3.0.0.alpha1`
Baixe em <https://tools.netsa.cert.org/fixbuf/download.html>:

```bash
tar -zxf libfixbuf-3.0.0.alpha1.tar.gz
cd libfixbuf-3.0.0.alpha1/
./configure
make
sudo make install
```

#### Compilação do `yaf-3.0.0.alpha4`
Baixe em <https://tools.netsa.cert.org/yaf/install.html>:

```bash
tar -xvzf yaf-3.0.0.alpha4.tar.gz
cd yaf-3.0.0.alpha4/
./configure
make clean
./configure CFLAGS="-D_GNU_SOURCE"
make
sudo make install
sudo ldconfig
```

### 3. Instalação do Pacote Oficial `EFC-package`

```bash
conda activate EFC
sudo apt update && sudo apt install -y build-essential python3-dev

git clone https://github.com/EnergyBasedFlowClassifier/EFC-package
cd EFC-package/
pip install cython numpy setuptools wheel
pip install --no-build-isolation .
python -c "import efc; print('EFC pronto para uso!')"
```

---

## Como Reproduzir o *Pipeline*

### Passo 1 — Extração de Fluxos IPFIX (`.pcap` $\to$ `.txt`)

Após descompactar as capturas do *DataSense* (`tar -Jxf "arquivo.tar.xz"`), execute o *script* em lote para gerar os arquivos `.yaf` e convertê-los para texto tabular delimitado por `|`:

```bash
chmod +x scripts/yaf_300s.sh
./scripts/yaf_300s.sh /caminho/para/pcaps ./yaf_300s ./yafscii_300s
```

Comandos individuais executados pelo *script*:

```bash
yaf --in <file>.pcap \
    --out <file>.yaf \
    --flow-stats \
    --idle-timeout=300 \
    --active-timeout=86400

yafscii --in <file>.yaf \
        --out <file>.txt \
        --tabular \
        --print-header
```

### Passo 2 — Levantamento das Top-50 Portas Benignas (Opcional)

O perfil resultante já está salvo em `scripts/top_portas_combinado.csv` e codificado em `categoricals.json`. Para reproduzir sobre os `.txt` benignos:

```bash
cd /caminho/para/txts_benignos
python /caminho/para/repo/scripts/top_ports_all.py
```

### Passo 3 — Etapa 1: Purificação por IP e Compactação Binária

Organize os arquivos `.txt` do `yafscii` em um diretório raiz (por exemplo, `./setup/` com as subpastas benignas e de ataque do *DataSense*) e execute:

```bash
python etapa1_preprocessar_dataset_yaf.py \
    --input-dir ./setup \
    --output-dir dataset_efc_oliveira2026 \
    --categoricals categoricals.json \
    --chunk-size 25000
```

Flags úteis:
- `--fresh`: ignora *checkpoints* anteriores em `_tmp_chunks/` e reprocessa do zero.
- `--skip-separated-csv`: grava apenas os blocos binários compactos de 36 bytes/fluxo em `_tmp_chunks/`, pulando a escrita dos CSVs completos (reduz significativamente o tempo de execução e I/O).

### Passo 4 — Etapas 2 e 3: Treinamento, Calibração e Ablação

**Cenário 1 — Conjunto completo (8 atributos):**
```bash
python etapa2_treinar_avaliar_efc.py \
    --output-dir dataset_efc_oliveira2026 \
    --chunk-size 25000 \
    --skip-large-csv
```

**Cenário 2 — Estudo de ablação (5 atributos comportamentais/direcionais):**
```bash
python etapa3_treinar_avaliar_efc_ablado.py \
    --output-dir dataset_efc_oliveira2026 \
    --chunk-size 25000 \
    --skip-large-csv
```

Os notebooks `etapa2_treinar_avaliar_efc.ipynb` e `etapa3_treinar_avaliar_efc_ablado.ipynb` executam exatamente os mesmos fluxos de avaliação de forma interativa.

---

## Síntese dos Resultados Obtidos

Base consolidada após purificação: **351.385.402 fluxos bidirecionais** (`T1`: 47.315 benignos; `T2`: 23.658 benignos + 175.645.160 ataques; `T3`: 23.658 benignos + 175.645.611 ataques).

| Cenário | Janela / Limiar | Cutoff ($\tau$) | Precisão | Recall | $F_1$-score | FPR | FNR | AUC-ROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cenário 1 (8 atrib.)** | $T_2$ — Padrão $\tau_{0,95}(T_1)$ | 275,1738 | 0,999988 | 0,992876 | 0,996419 | 0,0867 | 0,0071 | 0,9983 |
| | $T_2$ — Calibrado ($q^*=0{,}913$) | 275,0734 | 0,999988 | 0,992877 | 0,996420 | 0,0870 | 0,0071 | 0,9983 |
| | $T_3$ — Padrão $\tau_{0,95}(T_1)$ | 275,1738 | 0,999983 | 0,993910 | 0,996937 | 0,1275 | 0,0061 | 0,9983 |
| | $T_3$ — Prospectivo $\tau_{\mathrm{cal}}$ | 275,0734 | 0,999983 | 0,993910 | 0,996937 | 0,1275 | 0,0061 | 0,9983 |
| **Cenário 2 (Ablado — 5 atrib.)** | $T_2$ — Padrão $\tau_{0,95}(T_1)$ | 121,6263 | 0,999995 | 0,969657 | 0,984592 | 0,0366 | 0,0303 | 0,9907 |
| | $T_2$ — Calibrado ($q^*=0{,}903$) | 115,3797 | 0,999987 | 0,971316 | 0,985443 | 0,0970 | 0,0287 | 0,9907 |
| | $T_3$ — Padrão $\tau_{0,95}(T_1)$ | 121,6263 | 0,999998 | 0,971046 | 0,985310 | 0,0139 | 0,0290 | 0,9955 |
| | $T_3$ — Prospectivo $\tau_{\mathrm{cal}}$ | 115,3797 | 0,999993 | 0,972259 | 0,985931 | 0,0508 | 0,0277 | 0,9955 |

Principais conclusões:
- No **Cenário 1**, valores de $\mathrm{AUC} = 0{,}9983$ refletem *overfitting* induzido por atributos topológicos e de serviço (`svc_port_bucket_enc`, `src_subnet24_enc`, `dst_subnet24_enc`), embora a consistência entre $T_2$ e $T_3$ já valide a robustez temporal da metodologia.
- No **Cenário 2 (Ablação)**, observa-se aprendizado mais realista ($\mathrm{AUC} = 0{,}9907$ em $T_2$ e $0{,}9955$ em $T_3$) e forte mitigação de *data drift*; além disso, sob desbalanceamento extremo, o ponto operacional padrão próximo a $q = 95\%$ ($\mathrm{FPR} = 1{,}39\%$ e $\mathrm{Recall} = 97{,}10\%$ em $T_3$) controla muito melhor os falsos positivos do que a calibração guiada exclusivamente pelo $F_1$-*score*.

---

## Referências Principais

- **Firouzi, R. et al.** *DataSense: A Real-World IIoT Benchmark Dataset for Cyber-Attack Detection and Multi-Layer Telemetry Correlation*, 2025.
- **Pontes, C. F. T. et al.** *A New Method for Flow-Based Network Intrusion Detection Using the Inverse Potts Model*. IEEE Transactions on Network and Service Management, v. 18, n. 2, p. 1125–1136, 2021. DOI: `10.1109/TNSM.2021.3075503`.
- **Oliveira, E. R. de; Albuquerque, R. de O.; Gondim, J. J. C.** *Methodology for Building Realistic Network Intrusion Detection Datasets: A Case Study with the Energy-Based Flow Classifier*. IEEE WCNPS, Brasília, 2025. DOI: `10.1109/WCNPS69127.2025.11295886`.
- **Oliveira, E. R. de.** *Datasets Realistas para NIDS Baseados em Fluxos: Uma Proposta de Metodologia para Construção e Avaliação de Detectores sob Deriva Temporal*. Dissertação de Mestrado, UnB, 2026.

---

## Licença

Este projeto é distribuído sob a licença **MIT**. Consulte o arquivo [LICENSE](LICENSE) para mais detalhes.
