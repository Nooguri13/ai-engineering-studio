"""Fetch a public GitHub repository as a zip archive and pick out its source files."""
import io
import os
import re
import zipfile
from pathlib import Path

import httpx

from app.coderag.chunk import language

GH = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/([A-Za-z0-9._-]{1,100}?)"
                r"(?:\.git)?/?(?:tree/([\w./-]{1,200}))?/?$")
SKIP_DIRS = {"node_modules", ".git", "dist", "build", "vendor", "__pycache__", ".venv", "venv", "site-packages", ".next",
             "target", "coverage", ".mypy_cache", ".pytest_cache", "third_party", "out", ".idea", ".vscode"}
SKIP_FILES = re.compile(r"(\.min\.(js|css)$|lock(\.json)?$|\.lock$|\.map$)")
MAX_ZIP = 60 * 2**20
MAX_FILE = 200 * 2**10
MAX_FILES = 3000
MAX_TOTAL = 30 * 2**20
STUDIO = Path(__file__).resolve().parents[3]


def parse_url(url: str) -> tuple[str, str, str | None]:
    m = GH.match(url.strip())
    if not m:
        raise ValueError("Use a GitHub repository URL like https://github.com/owner/repo (optionally /tree/branch)")
    return m.group(1), m.group(2), m.group(3)


def download(owner: str, repo: str, ref: str | None) -> bytes:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "ai-engineering-studio"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    url = f"https://api.github.com/repos/{owner}/{repo}/zipball/{ref or ''}".rstrip("/")
    with httpx.Client(timeout=60, headers=headers) as client:
        for _ in range(3):  # api.github.com redirects to codeload.github.com; follow only those hosts
            with client.stream("GET", url) as r:
                if r.is_redirect:
                    url = r.headers["location"]
                    if httpx.URL(url).host not in ("codeload.github.com", "api.github.com"):
                        raise ValueError("Unexpected redirect from GitHub")
                    headers.pop("Authorization", None) if httpx.URL(url).host != "api.github.com" else None
                    continue
                if r.status_code == 404:
                    raise ValueError(f"Repository {owner}/{repo}{'@' + ref if ref else ''} not found (or private)")
                if r.status_code != 200:
                    raise ValueError(f"GitHub returned HTTP {r.status_code}")
                buf = io.BytesIO()
                for part in r.iter_bytes():
                    buf.write(part)
                    if buf.tell() > MAX_ZIP:
                        raise ValueError(f"Repository archive is larger than {MAX_ZIP // 2**20} MB")
                return buf.getvalue()
    raise ValueError("Too many redirects from GitHub")


def _keep(path: str, size: int) -> bool:
    parts = path.split("/")
    return (size <= MAX_FILE and not any(p in SKIP_DIRS or p.startswith(".") and p not in (".github",) for p in parts[:-1])
            and not SKIP_FILES.search(parts[-1]) and language(path) is not None)


def _text(data: bytes) -> str | None:
    if b"\0" in data[:4096]:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = text.splitlines() or [""]
    return None if sum(map(len, lines)) / len(lines) > 300 else text  # minified / generated


def files_from_zip(data: bytes) -> dict[str, str]:
    out, total = {}, 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if info.is_dir() or "/" not in info.filename:
                continue
            path = info.filename.split("/", 1)[1]  # drop the "owner-repo-sha/" top directory
            if not path or not _keep(path, info.file_size):
                continue
            text = _text(z.read(info))
            if text is None:
                continue
            total += len(text)
            if len(out) >= MAX_FILES or total > MAX_TOTAL:
                raise ValueError(f"Repository has more than {MAX_FILES} source files or {MAX_TOTAL // 2**20} MB of text; "
                                 "index a smaller repository or a sub-project")
            out[path] = text
    if not out:
        raise ValueError("No source files found in the repository")
    return out


def studio_files(subdirs=("backend/app",)) -> dict[str, str]:
    """This Studio's own source, as an offline demo repository."""
    out = {}
    for sub in subdirs:
        for p in sorted((STUDIO / sub).rglob("*")):
            rel = p.relative_to(STUDIO).as_posix()
            if p.is_file() and _keep(rel, p.stat().st_size) and (t := _text(p.read_bytes())) is not None:
                out[rel] = t
    return out
