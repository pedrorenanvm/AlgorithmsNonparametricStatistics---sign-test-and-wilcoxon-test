"""
sinais.py
---------
Implementa o Teste dos Sinais para amostras pareadas.

Hipóteses:
  H0: mediana das diferenças = 0  (P(+) = P(-) = 0.5)
  H1: mediana das diferenças ≠ 0  (bicaudal)
      mediana das diferenças > 0  (unicaudal direita)
      mediana das diferenças < 0  (unicaudal esquerda)

Regra de decisão:
  - n <= 25 : distribuição Binomial exata
  - n >  25 : aproximação Normal (Z)
"""

import math
from core.distribuicoes import (
    pvalor_binomial_bicaudal,
    pvalor_normal_bicaudal,
    pvalor_normal_unicaudal
)


def extrair_sinais(diferencas):
    """
    Extrai os sinais das diferenças pareadas.

    Regras:
      d > 0  → sinal '+'
      d < 0  → sinal '-'
      d = 0  → descartado (empate)

    Parâmetros
    ----------
    diferencas : list of float

    Retorna
    -------
    dict com chaves:
        'positivos'  : int — contagem de sinais +
        'negativos'  : int — contagem de sinais -
        'empates'    : int — pares descartados (d = 0)
        'n_efetivo'  : int — n válido (sem empates)
    """
    positivos = 0
    negativos = 0
    empates   = 0

    for d in diferencas:
        if d > 0:
            positivos += 1
        elif d < 0:
            negativos += 1
        else:
            empates += 1

    n_efetivo = positivos + negativos

    if empates > 0:
        print(f"[AVISO] {empates} empate(s) (d=0) descartado(s). "
              f"n efetivo = {n_efetivo}")

    return {
        "positivos": positivos,
        "negativos": negativos,
        "empates":   empates,
        "n_efetivo": n_efetivo
    }


def teste_sinais(x, y, alpha=0.05, alternativa="bicaudal"):
    """
    Executa o Teste dos Sinais completo para amostras pareadas.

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

    # ── Passo 2: Sinais ──────────────────────────────────────────────
    info_sinais = extrair_sinais(diferencas)
    T_pos = info_sinais["positivos"]
    T_neg = info_sinais["negativos"]
    n     = info_sinais["n_efetivo"]

    # ── Passo 3: Verificação de n mínimo ────────────────────────────
    if n == 0:
        raise ValueError("Nenhum par válido após remoção de empates. "
                         "Teste não pode ser realizado.")

    # ── Passo 4: Estatística de teste ────────────────────────────────
    # Para bicaudal: T = min(T+, T-)
    # Para unicaudal: T = T+ (alternativa 'maior') ou T- ('menor')

    if alternativa == "bicaudal":
        T_stat = min(T_pos, T_neg)
    elif alternativa == "maior":
        T_stat = T_pos
    elif alternativa == "menor":
        T_stat = T_neg
    else:
        raise ValueError("alternativa deve ser 'bicaudal', 'maior' ou 'menor'.")

    # ── Passo 5: P-valor ─────────────────────────────────────────────
    metodo_usado = ""

    if n <= 25:
        # Distribuição Binomial exata
        metodo_usado = "Binomial Exata"

        if alternativa == "bicaudal":
            pvalor = pvalor_binomial_bicaudal(T_stat, n)
        else:
            # Para unicaudal: P(X <= T_stat) com p=0.5
            from core.distribuicoes import prob_binomial
            pvalor = sum(prob_binomial(k, n) for k in range(T_stat + 1))

    else:
        # Aproximação Normal (n > 25)
        metodo_usado = "Aproximação Normal (Z)"

        # Correção de continuidade: ±0.5
        if alternativa == "bicaudal":
            Z = (T_stat + 0.5 - n / 2) / math.sqrt(n / 4)
            pvalor = pvalor_normal_bicaudal(Z)
        elif alternativa == "maior":
            Z = (T_stat - 0.5 - n / 2) / math.sqrt(n / 4)
            pvalor = pvalor_normal_unicaudal(Z, cauda="direita")
        else:
            Z = (T_stat + 0.5 - n / 2) / math.sqrt(n / 4)
            pvalor = pvalor_normal_unicaudal(Z, cauda="esquerda")

        T_stat = round(Z, 4)  # reporta Z quando usa aproximação

    # ── Passo 6: Decisão ─────────────────────────────────────────────
    rejeitar_H0 = pvalor < alpha

    # ── Resultado final ──────────────────────────────────────────────
    resultado = {
        "teste"           : "Teste dos Sinais",
        "n_total"         : len(diferencas),
        "n_efetivo"       : n,
        "empates"         : info_sinais["empates"],
        "T_positivos"     : T_pos,
        "T_negativos"     : T_neg,
        "estatistica"     : T_stat,
        "metodo"          : metodo_usado,
        "alternativa"     : alternativa,
        "alpha"           : alpha,
        "pvalor"          : round(pvalor, 6),
        "rejeitar_H0"     : rejeitar_H0,
        "conclusao"       : (
            "Rejeita-se H0: há evidência estatística de diferença "
            "significativa." if rejeitar_H0 else
            "Não se rejeita H0: sem evidência suficiente de diferença."
        )
    }

    return resultado