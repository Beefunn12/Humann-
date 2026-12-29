"""Safe numeric expressions for stage2d. Any number in a stage2d shot may be a constant or a string such as
"lerp(16, 72, eio((lt - 0.5) / 2.1)) if lt >= 0.5 else 0". Names: lt (shot time), T (cut-to-cut span), gt (video
time), f (video frame), the shot's own `vars` (evaluated in order), plus element-local names (e.g. z, D).
Only arithmetic, comparisons, and/or/not, `a if c else b` and the whitelisted functions below are allowed."""
from __future__ import annotations
import ast
import math

_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.Name,
            ast.Constant, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub,
            ast.UAdd, ast.Not, ast.And, ast.Or, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def eio(v):  # cosine ease in-out
    v = clamp(v)
    return 0.5 - 0.5 * math.cos(math.pi * v)


def eout(v):  # cubic ease out
    v = clamp(v)
    return 1 - (1 - v) ** 3


def lerp(a, b, k):
    return a + (b - a) * k


def heartbeat(t, bpm=72):
    """Lub-dub double pulse in [0, ~1] (same law as layers2d.geometry.heartbeat)."""
    ph = (t * bpm / 60.0) % 1.0
    return math.exp(-((ph - 0.05) / 0.04) ** 2) + 0.6 * math.exp(-((ph - 0.22) / 0.05) ** 2)


def bump(x, c, w):
    d = (x - c) / w
    return 0.5 * (1 + math.cos(math.pi * d)) if abs(d) < 1 else 0.0


FUNCS = {"clamp": clamp, "eio": eio, "eout": eout, "lerp": lerp, "heartbeat": heartbeat, "bump": bump,
         "sin": math.sin, "cos": math.cos, "exp": math.exp, "sqrt": math.sqrt, "abs": abs, "min": min, "max": max,
         "int": int, "float": float, "floor": math.floor, "pi": math.pi}

_CACHE: dict[str, object] = {}


def compile_expr(src: str):
    if src in _CACHE:
        return _CACHE[src]
    tree = ast.parse(src, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"expression not allowed ({type(node).__name__}): {src}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in FUNCS):
            raise ValueError(f"function not allowed in: {src}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool, type(None))):
            raise ValueError(f"only numeric constants allowed: {src}")
    code = compile(tree, "<stage2d>", "eval")
    _CACHE[src] = code
    return code


def ev(v, env: dict):
    """Evaluate a constant, an expression string, or a list of them."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, (list, tuple)):
        return [ev(x, env) for x in v]
    if isinstance(v, str):
        return eval(compile_expr(v), {"__builtins__": {}, **FUNCS}, env)
    raise TypeError(f"not a number or expression: {v!r}")


def eval_vars(vars_: dict, env: dict) -> dict:
    """Evaluate the shot's `vars` in order; each may use the ones before it."""
    out = dict(env)
    for k, v in (vars_ or {}).items():
        out[k] = ev(v, out)
    return out
