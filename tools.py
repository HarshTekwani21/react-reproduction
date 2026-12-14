"""Tools for the ReAct reproduction: safe calculator + local doc search."""
import ast
import os
import re


# ---------------------------------------------------------------- calculator
def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"unsupported constant: {node.value!r}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_node(node.operand)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise ValueError(f"unsupported operator: {type(node.op).__name__}")
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def safe_calculate(expr):
    """Evaluate an arithmetic expression via AST walking. No eval() is used."""
    expr = str(expr).strip()
    if not expr:
        raise ValueError("empty expression")
    tree = ast.parse(expr, mode="eval")
    result = _eval_node(tree)
    # Present ints cleanly (26 rather than 26.0) when the value is integral.
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


# ---------------------------------------------------------------- doc search
class DocSearch:
    def __init__(self, docs_dir):
        self.docs_dir = docs_dir
        self.docs = {}  # filename -> text
        if os.path.isdir(docs_dir):
            for name in sorted(os.listdir(docs_dir)):
                if name.endswith(".txt"):
                    with open(os.path.join(docs_dir, name), encoding="utf-8") as f:
                        self.docs[name] = f.read()

    def search(self, query):
        terms = [t for t in re.findall(r"[a-z0-9]+", str(query).lower()) if len(t) > 2]
        if not terms:
            return "No matching document passage found."
        best_name, best_score, best_line = None, 0, ""
        for name, text in self.docs.items():
            lowered = text.lower()
            score = sum(lowered.count(t) for t in terms)
            if score > best_score:
                best_score = score
                best_name = name
                # Pick the line mentioning the most distinct query terms
                # (so the informative body line beats a title line).
                best_line = ""
                best_line_score = -1
                for line in text.splitlines():
                    low = line.lower()
                    line_score = sum(1 for t in terms if t in low)
                    if line_score > best_line_score and line.strip():
                        best_line_score = line_score
                        best_line = line.strip()
        if best_name is None or best_score == 0:
            return "No matching document passage found."
        return f"[{best_name}] {best_line}"


def build_registry(docs_dir):
    searcher = DocSearch(docs_dir)
    return {
        "calculator": lambda arg: safe_calculate(arg),
        "search_docs": lambda arg: searcher.search(arg),
    }
