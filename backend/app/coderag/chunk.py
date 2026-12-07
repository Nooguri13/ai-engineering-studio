"""Split source files into retrieval chunks along code structure (functions, classes, methods)."""
import ast
import re

LANGS = {".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
         ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".rb": "ruby", ".php": "php", ".c": "c",
         ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp", ".cs": "csharp", ".swift": "swift", ".scala": "scala",
         ".sh": "shell", ".sql": "sql", ".md": "markdown", ".rst": "text", ".txt": "text", ".toml": "config",
         ".yaml": "config", ".yml": "config", ".json": "config", ".cfg": "config", ".ini": "config", ".html": "html",
         ".css": "css", ".vue": "javascript", ".svelte": "javascript"}
NAMES = {"Dockerfile": "config", "Makefile": "config", "README": "markdown"}
WINDOW, OVERLAP, MAX_LINES = 60, 10, 80
JS_DECL = re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?\s+(\w+)|class\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=|"
                     r"(?:interface|type|enum)\s+(\w+))")
GENERIC_DECL = re.compile(r"^\s{0,4}(?:pub\s+|public\s+|private\s+|static\s+|export\s+)*(?:func|fn|def|class|struct|impl|"
                          r"interface|trait|enum|module)\s+\(?[\w\s*]*?\)?\s*(\w+)")


def language(path: str) -> str | None:
    name = path.rsplit("/", 1)[-1]
    if name in NAMES or name.split(".")[0] in NAMES:
        return NAMES.get(name) or NAMES[name.split(".")[0]]
    m = re.search(r"\.[^./]+$", name)
    return LANGS.get(m.group(0).lower()) if m else None


def _chunk(path: str, lang: str, lines: list[str], start: int, end: int, symbol: str, kind: str) -> dict:
    """start/end are 1-based inclusive."""
    return {"path": path, "language": lang, "start": start, "end": end, "symbol": symbol, "kind": kind,
            "text": "\n".join(lines[start - 1:end])}


def _windows(path, lang, lines, start=1, end=None, symbol="", kind="block") -> list[dict]:
    end = end or len(lines)
    out, s = [], start
    while s <= end:
        e = min(s + WINDOW - 1, end)
        if "".join(lines[s - 1:e]).strip():
            out.append(_chunk(path, lang, lines, s, e, symbol, kind))
        if e == end:
            break
        s = e - OVERLAP + 1
    return out


def _fill_gaps(path, lang, lines, chunks) -> list[dict]:
    """Module-level code between definitions (imports, constants, routes) becomes its own chunks."""
    covered = [False] * (len(lines) + 1)
    for c in chunks:
        for i in range(c["start"], c["end"] + 1):
            covered[i] = True
    out, i = [], 1
    while i <= len(lines):
        if covered[i]:
            i += 1
            continue
        j = i
        while j + 1 <= len(lines) and not covered[j + 1]:
            j += 1
        out += _windows(path, lang, lines, i, j, "", "module")
        i = j + 1
    return out


def _python(path, lines, text) -> list[dict]:
    tree = ast.parse(text)
    out = []

    def start_of(node):
        return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out += _sized(path, "python", lines, start_of(node), node.end_lineno, node.name, "function")
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            s, e = start_of(node), node.end_lineno
            if e - s + 1 <= MAX_LINES or not methods:
                out += _sized(path, "python", lines, s, e, node.name, "class")
                out[-1]["methods"] = [[m.name, start_of(m), m.end_lineno] for m in methods]
                continue
            header_end = start_of(methods[0]) - 1
            out.append(_chunk(path, "python", lines, s, max(header_end, s), node.name, "class"))
            for m in methods:
                out += _sized(path, "python", lines, start_of(m), m.end_lineno, f"{node.name}.{m.name}", "method")
    return out + _fill_gaps(path, "python", lines, out)


def _sized(path, lang, lines, s, e, symbol, kind) -> list[dict]:
    if e - s + 1 <= MAX_LINES:
        return [_chunk(path, lang, lines, s, e, symbol, kind)]
    return _windows(path, lang, lines, s, e, symbol, kind)


def _by_declarations(path, lang, lines, pattern) -> list[dict]:
    starts = []
    for i, line in enumerate(lines, 1):
        m = pattern.match(line)
        if m:
            starts.append((i, next(g for g in m.groups() if g)))
    if not starts:
        return _windows(path, lang, lines)
    out = _windows(path, lang, lines, 1, starts[0][0] - 1, "", "module") if starts[0][0] > 1 else []
    for n, (s, name) in enumerate(starts):
        e = starts[n + 1][0] - 1 if n + 1 < len(starts) else len(lines)
        while e > s and not lines[e - 1].strip():
            e -= 1
        out += _sized(path, lang, lines, s, e, name, "definition")
    return out


def chunk_file(path: str, text: str, structured: bool = True) -> list[dict]:
    lang = language(path) or "text"
    lines = text.splitlines()
    if not lines:
        return []
    if structured:
        if lang == "python":
            try:
                return sorted(_python(path, lines, text), key=lambda c: c["start"])
            except SyntaxError:
                pass
        elif lang in ("javascript", "typescript"):
            return _by_declarations(path, lang, lines, JS_DECL)
        elif lang in ("go", "rust", "java", "kotlin", "ruby", "php", "csharp", "swift", "scala", "cpp", "c"):
            return _by_declarations(path, lang, lines, GENERIC_DECL)
    return _windows(path, lang, lines)


def code_tokens(text: str) -> list[str]:
    """Identifiers plus their camelCase / snake_case parts: `getUserById` -> getuserbyid, get, user, by, id."""
    out = []
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text):
        lw = w.lower()
        out.append(lw)
        parts = [p.lower() for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", w)]
        if len(parts) > 1:
            out += parts
    return out
