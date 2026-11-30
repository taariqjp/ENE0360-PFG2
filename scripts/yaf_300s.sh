#!/usr/bin/env bash
set -euo pipefail

# Diretório onde estão os PCAPs (passado como 1º argumento ou assume o diretório atual '.')
PCAP_DIR="${1:-.}"
# Diretório onde as tabelas .txt e arquivos .yaf serão salvos
OUT1_DIR="${2:-./yaf_300s}"
OUT2_DIR="${3:-./yafscii_300s}"
mkdir -p "$OUT1_DIR"
mkdir -p "$OUT2_DIR"

echo "=== Iniciando Processamento de Fluxos ==="
echo "Origem PCAP : $PCAP_DIR"
echo "Destino TXT : $OUT2_DIR"
echo "-----------------------------------------"

# Habilita busca sem erro se não houver correspondências
shopt -s nullglob
pcaps=("$PCAP_DIR"/*.pcap "$PCAP_DIR"/*.pcapng)

if [ ${#pcaps[@]} -eq 0 ]; then
    echo "Nenhum arquivo .pcap ou .pcapng encontrado em: $PCAP_DIR"
    exit 1
fi

total=${#pcaps[@]}
contador=1

for pcap in "${pcaps[@]}"; do
    filename=$(basename "$pcap")
    base="${filename%.*}"

    yaf_out="$OUT1_DIR/${base}.yaf"
    txt_out="$OUT2_DIR/${base}.txt"

    echo "[$contador/$total] Processando: $filename"

    # 1. Extração do PCAP para fluxo binário YAF
    # Mantém active-timeout longo para não fragmentar sessões e flow-stats habilitado
    yaf --in "$pcap" \
        --out "$yaf_out" \
        --flow-stats \
        --idle-timeout=300 \
        --active-timeout=86400

    # 2. Conversão do binário YAF para texto tabular com cabeçalho
    yafscii --in "$yaf_out" \
            --out "$txt_out" \
            --tabular \
            --print-header

    echo "    -> Gerado: $txt_out"

    # Caso queira remover o .yaf intermediário para poupar espaço em disco, descomente a linha abaixo:
    # rm -f "$yaf_out"

    contador=$((contador + 1))
done

echo "-----------------------------------------"
echo "Concluído! Todos os arquivos .txt foram gerados em: $OUT2_DIR"
