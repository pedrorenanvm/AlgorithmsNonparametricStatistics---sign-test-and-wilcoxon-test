"""
dados.py
--------
Responsável por validar e pré-processar os vetores de entrada
antes de qualquer cálculo estatístico.

Trata: NaN, amostras n=1, tipos inválidos, vetores de tamanhos diferentes.
"""

import math

def validar_e_limpar(x, y):
    """
    Recebe dois vetores pareados x e y, valida e remove pares
    inválidos (NaN em qualquer um dos elementos do par).

    Parâmetros
    ----------
    x : list ou list-like
        Vetor de observações do grupo 1 (ex: medições antes).
    y : list ou list-like
        Vetor de observações do grupo 2 (ex: medições depois).

    Retorna
    -------
    x_limpo : list of float
    y_limpo : list of float

    Levanta
    -------
    TypeError  : se x ou y não forem listas ou contiverem não-números.
    ValueError : se x e y tiverem tamanhos diferentes ou estiverem vazios
                 após a limpeza.
    """

    # --- Verificação de tipo ---
    if not isinstance(x, (list, tuple)) or not isinstance(y, (list, tuple)):
        raise TypeError("Os vetores x e y devem ser listas ou tuplas.")

    # --- Verificação de tamanho ---
    if len(x) != len(y):
        raise ValueError(
            f"Os vetores devem ter o mesmo tamanho. "
            f"Recebido: len(x)={len(x)}, len(y)={len(y)}"
        )

    x_limpo = []
    y_limpo = []
    pares_removidos = 0

    for i, (xi, yi) in enumerate(zip(x, y)):

        # Verifica se os elementos são numéricos
        if not isinstance(xi, (int, float)) or not isinstance(yi, (int, float)):
            raise TypeError(
                f"Elemento não numérico encontrado no índice {i}: "
                f"x[{i}]={xi}, y[{i}]={yi}"
            )

        # Remove pares com NaN em qualquer posição
        if math.isnan(xi) or math.isnan(yi):
            pares_removidos += 1
            continue

        x_limpo.append(float(xi))
        y_limpo.append(float(yi))

    if pares_removidos > 0:
        print(f"[AVISO] {pares_removidos} par(es) removido(s) por conter NaN.")

    # --- Verificação pós-limpeza ---
    if len(x_limpo) == 0:
        raise ValueError("Nenhum par válido restou após a remoção de NaN.")

    if len(x_limpo) == 1:
        print("[AVISO] Amostra com n=1 após limpeza. Resultados podem ser "
              "estatisticamente inválidos.")

    return x_limpo, y_limpo


def calcular_diferencas(x, y):
    """
    Calcula as diferenças pareadas d_i = x_i - y_i.

    Parâmetros
    ----------
    x : list of float
    y : list of float

    Retorna
    -------
    diferencas : list of float
        Lista com as diferenças d_i = x_i - y_i.
    """
    return [xi - yi for xi, yi in zip(x, y)]