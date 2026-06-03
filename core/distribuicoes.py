"""
distribuicoes.py
----------------
Implementa do zero as funções de distribuição necessárias:
  - Binomial (para Teste dos Sinais com n pequeno)
  - Normal padrão acumulada (para aproximações assintóticas)
  - Cálculo de p-valor bicaudal e unicaudal
"""

import math


# ─────────────────────────────────────────
#  FUNÇÕES AUXILIARES
# ─────────────────────────────────────────

def fatorial(n):
    """
    Calcula n! recursivamente.
    Usa math.factorial por robustez, mas exposta como função própria
    para fins didáticos e de modularidade.
    """
    if n < 0:
        raise ValueError("Fatorial não definido para números negativos.")
    return math.factorial(n)


def combinacao(n, k):
    """
    Calcula C(n, k) = n! / (k! * (n-k)!) — coeficiente binomial.

    Parâmetros
    ----------
    n : int  — total de elementos
    k : int  — elementos escolhidos

    Retorna
    -------
    float : valor de C(n, k)
    """
    if k < 0 or k > n:
        return 0.0
    return float(fatorial(n) // (fatorial(k) * fatorial(n - k)))


# ─────────────────────────────────────────
#  DISTRIBUIÇÃO BINOMIAL
# ─────────────────────────────────────────

def prob_binomial(k, n, p=0.5):
    """
    Probabilidade pontual da distribuição Binomial: P(X = k).

    Parâmetros
    ----------
    k : int   — número de sucessos
    n : int   — número de tentativas
    p : float — probabilidade de sucesso (padrão 0.5)

    Retorna
    -------
    float : P(X = k)
    """
    if not (0.0 <= p <= 1.0):
        raise ValueError("p deve estar entre 0 e 1.")
    return combinacao(n, k) * (p ** k) * ((1 - p) ** (n - k))


def pvalor_binomial_bicaudal(T, n, p=0.5):
    """
    Calcula o p-valor bicaudal para o Teste dos Sinais usando
    a distribuição Binomial exata.

    Lógica: P(X <= T_obs) * 2, onde T_obs = min(T+, T-)

    Parâmetros
    ----------
    T : int  — estatística de teste (menor contagem de sinais)
    n : int  — número de pares válidos (sem empates)
    p : float — probabilidade sob H0 (padrão 0.5)

    Retorna
    -------
    float : p-valor bicaudal
    """
    # Soma P(X = 0) + P(X = 1) + ... + P(X = T)
    prob_acumulada = sum(prob_binomial(k, n, p) for k in range(T + 1))

    # p-valor bicaudal: multiplica por 2 (distribuição simétrica com p=0.5)
    pvalor = 2 * prob_acumulada

    # Limita ao máximo de 1.0 por arredondamento
    return min(pvalor, 1.0)


# ─────────────────────────────────────────
#  DISTRIBUIÇÃO NORMAL PADRÃO
# ─────────────────────────────────────────

def normal_cdf(z):
    """
    Função de distribuição acumulada (CDF) da Normal Padrão N(0,1).
    Usa a função de erro de Gauss (math.erf) — implementação precisa.

    P(Z <= z) = (1 + erf(z / sqrt(2))) / 2

    Parâmetros
    ----------
    z : float — valor da variável normal padronizada

    Retorna
    -------
    float : P(Z <= z)
    """
    return (1.0 + math.erf(z / math.sqrt(2.0))) / 2.0


def pvalor_normal_bicaudal(z):
    """
    Calcula o p-valor bicaudal a partir de uma estatística Z.

    p-valor = 2 * P(Z <= -|z|) = 2 * (1 - P(Z <= |z|))

    Parâmetros
    ----------
    z : float — estatística Z calculada

    Retorna
    -------
    float : p-valor bicaudal
    """
    return 2.0 * (1.0 - normal_cdf(abs(z)))


def pvalor_normal_unicaudal(z, cauda="esquerda"):
    """
    Calcula o p-valor unicaudal a partir de uma estatística Z.

    Parâmetros
    ----------
    z     : float — estatística Z calculada
    cauda : str   — 'esquerda' ou 'direita'

    Retorna
    -------
    float : p-valor unicaudal
    """
    if cauda == "esquerda":
        return normal_cdf(z)
    elif cauda == "direita":
        return 1.0 - normal_cdf(z)
    else:
        raise ValueError("cauda deve ser 'esquerda' ou 'direita'.")