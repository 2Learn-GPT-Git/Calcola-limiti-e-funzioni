import sys

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp


X = sp.symbols("x")


def parse_expression(expr_text: str) -> sp.Expr:
    return sp.sympify(expr_text, locals={"x": X})


def parse_limit_value(value_text: str) -> sp.Expr:
    normalized = value_text.strip().lower()
    if normalized in {"inf", "+inf", "infty", "+infty", "oo", "+oo"}:
        return sp.oo
    if normalized in {"-inf", "-infty", "-oo"}:
        return -sp.oo
    return sp.sympify(value_text)


def prompt_float(prompt: str) -> float:
    while True:
        raw = input(prompt).strip()
        try:
            return float(raw)
        except ValueError:
            print("Valore non valido. Inserisci un numero.")


def plot_function(expr: sp.Expr, x_min: float, x_max: float) -> None:
    if x_min >= x_max:
        raise ValueError("Il minimo deve essere minore del massimo.")

    x_values = np.linspace(x_min, x_max, 400)
    func = sp.lambdify(X, expr, modules=["numpy"])

    with np.errstate(all="ignore"):
        y_values = func(x_values)

    plt.figure(figsize=(8, 4.5))
    plt.plot(x_values, y_values, label=f"f(x) = {sp.simplify(expr)}")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.title("Grafico della funzione")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.tight_layout()
    plt.show()


def compute_limit(expr: sp.Expr, point: sp.Expr) -> sp.Expr:
    return sp.limit(expr, X, point)


def main() -> int:
    print("Calcolo grafico e limiti")
    print("Inserisci una funzione di x (es: sin(x)/x, x**2 + 3):")

    try:
        expr_text = input("> ").strip()
        expr = parse_expression(expr_text)
    except (sp.SympifyError, SyntaxError) as exc:
        print(f"Funzione non valida: {exc}")
        return 1

    print("\nIntervallo per il grafico:")
    x_min = prompt_float("x minimo: ")
    x_max = prompt_float("x massimo: ")

    try:
        plot_function(expr, x_min, x_max)
    except Exception as exc:
        print(f"Errore nel disegno della funzione: {exc}")

    print("\nCalcolo del limite")
    print("Inserisci il valore a cui tende x (es: 0, 2, inf, -inf):")
    try:
        limit_point_text = input("> ")
        limit_point = parse_limit_value(limit_point_text)
        result = compute_limit(expr, limit_point)
        print(f"Limite per x -> {limit_point}: {result}")
    except Exception as exc:
        print(f"Errore nel calcolo del limite: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
