"""
wilcoxon.py
-----------
Implementa o Teste de Wilcoxon de Postos Sinalizados (Signed-Rank Test)
para amostras pareadas.

Hipóteses:
  H0: distribuição das diferenças é simétrica em torno de 0
  H1: distribuição não é simétrica em torno de 0

Regra de decisão:
  - n <= 25 : comparação com tabela crítica interna de Wilcoxon
  - n >  25 : aproximação Normal (Z)
"""

import math
from core.distribuicoes import pvalor_normal_bicaudal, pvalor_normal_unicaudal


# ─────────────────────────────────────────
#  TABELA CRÍTICA DE WILCOXON
#  Valores críticos inferiores (W_critico) para alpha=0.05 bicaudal
#  Fonte: tabelas clássicas de Wilcoxon 
#  Rejeita H0 se T <= W_critico
# ─────────────────────────────────────────

TABELA_WILCOXON_005 = {
    5: 0,   6: 2,   7: 3,   8: 5,   9: 7,
    10: 8,  11: 10, 12: 13, 13: 17, 14: 21,
    15: 25, 16: 29, 17: 34, 18: 40, 19: 46,
    20: 52, 21: 58, 22: 65, 23: 73, 24: 81,
    25: 89
}

TABELA_WILCOXON_001 = {
    5: None, 6: None, 7: 0,  8: 1,   9: 3,
    10: 5,   11: 7,   12: 9, 13: 12, 14: 15,
    15: 19,  16: 23,  17: 27,18: 32, 19: 37,
    20: 43,  21: 49,  22: 55,23: 62, 24: 69,
    25: 76
}


def atribuir_postos(valores_absolutos):
    """
    Atribui postos (ranks) a uma lista de valores absolutos,
    tratando empates com a média dos postos.

    Parâmetros
    ----------
    valores_absolutos : list of float

    Retorna
    -------
    postos : list of float
        Postos correspondentes, na mesma ordem dos valores de entrada.
    """
    n = len(valores_absolutos)

    # Cria pares (valor, índice_original) e ordena por valor
    indexados = sorted(enumerate(valores_absolutos), key=lambda p: p[1])

    postos = [0.0] * n
    i = 0

    while i < n:
        j = i
        # Encontra o bloco de empates (valores iguais)
        while j < n - 1 and indexados[j + 1][1] == indexados[i][1]:
            j += 1

        # Média dos postos para o bloco de empates (postos começam em 1)
        posto_medio = (i + 1 + j + 1) / 2.0

        # Atribui o posto médio a todos do bloco
        for k in range(i, j + 1):
            idx_original = indexados[k][0]
            postos[idx_original] = posto_medio

        i = j + 1

    return postos


def teste_wilcoxon(x, y, alpha=0.05, alternativa="bicaudal"):
    """
    Executa o Teste de Wilcoxon de Postos Sinalizados completo.

    Parâmetros
    ----------
    x          : list of float — vetor de observações (antes / grupo 1)
    y          : list of float — vetor de observações (depois / grupo 2)
    alpha      : float         — nível de significância (padrão 0.05)
    alternativa: str           — 'bicaudal', 'maior' ou 'menor'

    Retorna
    -------
    resultado : dict com todos os detalhes do teste
    """

    from core.dados import calcular_diferencas

    # ── Passo 1: Diferenças ──────────────────────────────────────────
    diferencas = calcular_diferencas(x, y)

    # ── Passo 2: Remove empates (d = 0) ──────────────────────────────
    empates = sum(1 for d in diferencas if d == 0)
    d_validas = [d for d in diferencas if d != 0]
    n = len(d_validas)

    if empates > 0:
        print(f"[AVISO] {empates} empate(s) (d=0) removido(s). "
              f"n efetivo = {n}")

    if n == 0:
        raise ValueError("Nenhuma diferença não-nula. "
                         "Teste de Wilcoxon não pode ser realizado.")

    # ── Passo 3: Valores absolutos ───────────────────────────────────
    abs_validas = [abs(d) for d in d_validas]

    # ── Passo 4: Atribui postos aos |d_i| ───────────────────────────
    postos = atribuir_postos(abs_validas)

    # ── Passo 5: Soma dos postos positivos e negativos ───────────────
    W_pos = sum(postos[i] for i in range(n) if d_validas[i] > 0)
    W_neg = sum(postos[i] for i in range(n) if d_validas[i] < 0)

    # Verificação: W+ + W- deve ser igual a n(n+1)/2
    soma_esperada = n * (n + 1) / 2
    assert abs((W_pos + W_neg) - soma_esperada) < 1e-9, \
        f"Erro interno: W+ + W- = {W_pos + W_neg} ≠ {soma_esperada}"

    # ── Passo 6: Estatística de teste ────────────────────────────────
    if alternativa == "bicaudal":
        W_stat = min(W_pos, W_neg)
    elif alternativa == "maior":
        W_stat = W_pos
    elif alternativa == "menor":
        W_stat = W_neg
    else:
        raise ValueError("alternativa deve ser 'bicaudal', 'maior' ou 'menor'.")

    # ── Passo 7: Decisão e p-valor ───────────────────────────────────
    metodo_usado  = ""
    rejeitar_H0   = False
    pvalor        = None
    W_critico     = None
    Z             = None

    if n <= 25:
        # ── Tabela crítica ───────────────────────────────────────────
        metodo_usado = "Tabela Crítica de Wilcoxon"

        tabela = TABELA_WILCOXON_005 if alpha >= 0.05 else TABELA_WILCOXON_001
        W_critico = tabela.get(n, None)

        if W_critico is None:
            print(f"[AVISO] Tabela não disponível para n={n} e "
                  f"alpha={alpha}. Não é possível decidir pela tabela.")
            rejeitar_H0 = None
        else:
            rejeitar_H0 = W_stat <= W_critico

        # p-valor aproximado via Normal mesmo para n pequeno (informativo)
        media_W  = n * (n + 1) / 4
        desvio_W = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        Z        = (W_stat - media_W) / desvio_W

        if alternativa == "bicaudal":
            pvalor = pvalor_normal_bicaudal(Z)
        elif alternativa == "maior":
            pvalor = pvalor_normal_unicaudal(Z, cauda="direita")
        else:
            pvalor = pvalor_normal_unicaudal(Z, cauda="esquerda")

    else:
        # ── Aproximação Normal (n > 25) ──────────────────────────────
        metodo_usado = "Aproximação Normal (Z)"

        media_W  = n * (n + 1) / 4
        desvio_W = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)

        # Correção de continuidade
        Z = (W_stat - 0.5 - media_W) / desvio_W

        if alternativa == "bicaudal":
            pvalor = pvalor_normal_bicaudal(Z)
        elif alternativa == "maior":
            pvalor = pvalor_normal_unicaudal(Z, cauda="direita")
        else:
            pvalor = pvalor_normal_unicaudal(Z, cauda="esquerda")

        rejeitar_H0 = pvalor < alpha

    # ── Resultado final ──────────────────────────────────────────────
    resultado = {
        "teste"        : "Teste de Wilcoxon (Postos Sinalizados)",
        "n_total"      : len(diferencas),
        "n_efetivo"    : n,
        "empates"      : empates,
        "W_positivo"   : round(W_pos, 4),
        "W_negativo"   : round(W_neg, 4),
        "W_stat"       : round(W_stat, 4),
        "W_critico"    : W_critico,
        "Z_aprox"      : round(Z, 4) if Z is not None else None,
        "pvalor"       : round(pvalor, 6) if pvalor is not None else None,
        "metodo"       : metodo_usado,
        "alternativa"  : alternativa,
        "alpha"        : alpha,
        "rejeitar_H0"  : rejeitar_H0,
        "conclusao"    : (
            "Rejeita-se H0: há evidência de assimetria significativa "
            "nas diferenças." if rejeitar_H0 else
            "Não se rejeita H0: sem evidência suficiente de assimetria."
        ) if rejeitar_H0 is not None else
            "Decisão indisponível: n fora do intervalo da tabela."
    }

    return resultado