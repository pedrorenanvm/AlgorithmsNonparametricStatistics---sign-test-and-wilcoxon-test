"""
Cenários de teste
Cobre: n < 15, NaN, n=1, robustez a erros.
"""

import math
from core.dados   import validar_e_limpar
from core.sinais  import teste_sinais
from core.wilcoxon import teste_wilcoxon


def _exibir(resultado):
    print("-" * 55)
    for chave, valor in resultado.items():
        print(f"  {chave:<20}: {valor}")
    print("-" * 55)


def cenario_1_basico():
    """Dados pareados com n=10 (n < 15) — caso padrão."""
    print("\n══ CENÁRIO 1: Dados pareados n=10 ══")
    x = [85, 90, 78, 92, 88, 76, 95, 83, 87, 91]
    y = [80, 85, 75, 90, 82, 74, 89, 79, 84, 88]
    x, y = validar_e_limpar(x, y)
    _exibir(teste_sinais(x, y))
    _exibir(teste_wilcoxon(x, y))


def cenario_2_com_empates():
    """Dados com empates (d=0) — testa descarte correto."""
    print("\n══ CENÁRIO 2: Presença de empates ══")
    x = [5, 8, 6, 7, 9, 6]
    y = [5, 6, 7, 7, 8, 6]   
    x, y = validar_e_limpar(x, y)
    _exibir(teste_sinais(x, y))
    _exibir(teste_wilcoxon(x, y))


def cenario_3_com_nan():
    """Dados com NaN — testa remoção e aviso."""
    print("\n══ CENÁRIO 3: Dados com NaN ══")
    nan = float("nan")
    x = [10, nan, 15, 12, nan, 18]
    y = [8,  9,   nan, 11, 14,  16]
    x, y = validar_e_limpar(x, y)
    _exibir(teste_sinais(x, y))
    _exibir(teste_wilcoxon(x, y))


def cenario_4_n1():
    """Amostra com n=1 após limpeza — testa aviso de robustez."""
    print("\n══ CENÁRIO 4: n=1 após limpeza ══")
    nan = float("nan")
    x = [10, nan, nan]
    y = [8,  nan, nan]
    x, y = validar_e_limpar(x, y)
    try:
        _exibir(teste_sinais(x, y))
        _exibir(teste_wilcoxon(x, y))
    except Exception as e:
        print(f"  [ERRO ESPERADO] {e}")


def cenario_5_sem_diferenca():
    """H0 verdadeira — esperamos não rejeitar."""
    print("\n══ CENÁRIO 5: H0 verdadeira (sem efeito real) ══")
    x = [50, 51, 49, 52, 50, 48, 51, 50]
    y = [50, 50, 50, 51, 49, 50, 50, 51]
    x, y = validar_e_limpar(x, y)
    _exibir(teste_sinais(x, y))
    _exibir(teste_wilcoxon(x, y))


def rodar_todos():
    print("\n" + "═" * 55)
    print("   VALIDAÇÃO DOS ALGORITMOS")
    print("═" * 55)
    cenario_1_basico()
    cenario_2_com_empates()
    cenario_3_com_nan()
    cenario_4_n1()
    cenario_5_sem_diferenca()
    print("\n✔ Validação concluída.")