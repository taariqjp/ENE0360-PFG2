import glob
from collections import Counter
import pandas as pd

def processar_yafscii_portas_completas(diretorio_txts, top_n=50):
    contador_sp = Counter()         # Portas de Origem (sp)
    contador_dp = Counter()         # Portas de Destino (dp)
    contador_combinado = Counter()  # Sp e Dp combinados (pool geral de portas)
    
    arquivos = glob.glob(f"{diretorio_txts}/*.txt")
    
    if not arquivos:
        print(f"Nenhum arquivo .txt encontrado em: {diretorio_txts}")
        return

    print(f"Processando {len(arquivos)} arquivos yafscii...")
    linhas_lidas = 0

    for arquivo in arquivos:
        try:
            with open(arquivo, 'r', encoding='utf-8', errors='ignore') as f:
                for linha in f:
                    linha = linha.strip()
                    # Ignora linhas vazias e cabeçalhos
                    if not linha or linha.startswith('start-time'):
                        continue
                    
                    linhas_lidas += 1
                    partes = linha.split('|')
                    
                    # No seu formato yafscii:
                    # Índice 6 = sp (porta de origem)
                    # Índice 8 = dp (porta de destino)
                    if len(partes) > 8:
                        sp = partes[6].strip()
                        dp = partes[8].strip()
                        
                        valid_sp = sp.isdigit()
                        valid_dp = dp.isdigit()
                        
                        if valid_sp:
                            contador_sp[sp] += 1
                            contador_combinado[sp] += 1
                            
                        if valid_dp:
                            contador_dp[dp] += 1
                            contador_combinado[dp] += 1
                            
        except Exception as e:
            print(f"Erro ao ler o arquivo {arquivo}: {e}")

    print(f"Linhas válidas processadas: {linhas_lidas}\n")

    # Base total para o percentual combinado (soma de todas as ocorrências de sp e dp válidas)
    total_ocorrencias_combinadas = sum(contador_combinado.values())

    # Função auxiliar para gerar DataFrame formatado com percentual
    def gerar_dataframe_top(contador, total_base):
        dados = []
        for porta, freq in contador.most_common(top_n):
            percentual = (freq / total_base) * 100 if total_base > 0 else 0
            dados.append({
                'Porta': porta,
                'Frequência': freq,
                'Percentual (%)': round(percentual, 4)
            })
        return pd.DataFrame(dados)

    # Gera os DataFrames para Origem, Destino e Combinado
    df_sp = gerar_dataframe_top(contador_sp, linhas_lidas)
    df_dp = gerar_dataframe_top(contador_dp, linhas_lidas)
    df_combinado = gerar_dataframe_top(contador_combinado, total_ocorrencias_combinadas)

    # Salva os resultados em arquivos CSV separados
    df_sp.to_csv("top_portas_origem.csv", index=False)
    df_dp.to_csv("top_portas_destino.csv", index=False)
    df_combinado.to_csv("top_portas_combinado.csv", index=False)

    # Exibe os resultados no console
    print(f"--- TOP {top_n} PORTAS DE ORIGEM (Source Ports - sp) ---")
    print(df_sp.to_string(index=False))
    print("\n[+] Salvo em 'top_portas_origem.csv'\n")

    print(f"--- TOP {top_n} PORTAS DE DESTINO (Destination Ports - dp) ---")
    print(df_dp.to_string(index=False))
    print("\n[+] Salvo em 'top_portas_destino.csv'\n")

    print(f"--- TOP {top_n} PORTAS COMBINADAS (Origem + Destino) ---")
    print(df_combinado.to_string(index=False))
    print("\n[+] Salvo com sucesso em 'top_portas_combinado.csv'")

if __name__ == "__main__":
    # Altere para o diretório onde estão os seus arquivos .txt do yafscii
    DIRETORIO = "./" 
    processar_yafscii_portas_completas(diretorio_txts=DIRETORIO, top_n=50)
