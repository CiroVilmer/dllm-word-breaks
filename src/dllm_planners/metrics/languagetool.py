"""LanguageTool for `grammar@1`: the pinned release (where it comes from, how it is fetched and
checked), the Java check, and a local-server checker that returns plain match dicts.

Source [sourced: language-tool-python 3.4.0, `download_lt.py` and `integrity.toml`, read
2026-11-02]: the package downloads LanguageTool `LT_VERSION` (its default, `LTP_DOWNLOAD_VERSION`)
from `LT_URL` and checks `LT_SHA256` from its own manifest. Its `download()` refuses to run without
Java, so `scripts/fetch_languagetool.py` fetches and checks the same zip itself and unpacks it into
`DEFAULT_LT_DIR` (gitignored .cache/), which is passed to the package as `LTP_PATH`; the package
then finds the release and downloads nothing. Licences [sourced: COPYING.txt of the 6.8 release;
the package's METADATA]: LanguageTool is LGPL 2.1 (its bundled libraries and resources have their
own, third-party-licenses/README.txt); language-tool-python is GPL-3.0-only. The server needs
Java >= `JAVA_MIN` (LanguageTool >= 6.6, per the package).

Determinism [hypothesis: same release, same settings and same text give the same matches; checked
by the integration test when Java is present]: a local server only (never the public API), the
release pinned explicitly, languages `LT_LANG` (es, en-US), no mother tongue, no extra spellings,
no n-gram language model, the default level (not picky), and every rule left as the release ships
it. Every row records the release, the zip sha256, the package version and the Java version.

Integrity: `fetch` writes a stamp next to the release folder (`LanguageTool-<v>.sha256.json`: the
zip sha256 and the sha256 of every unpacked file) only after a checked download and unpack; the
checker re-hashes the folder against the stamp before it starts a server, so a changed, partial
or hand-copied folder never scores. One server per language, created on first use with its
language set once (no per-check language switch, no extra /v2/languages request): an experiment
with both languages runs two JVMs (memory not measured)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from dllm_planners.metrics.downloads import Opener, download_verified, sha256_file
from dllm_planners.models.registry import ROOT

LT_VERSION = "6.8"
# releases >= 6.7 are served from the package's GitHub releases (`BASE_URL_NEW_RELEASES`);
# languagetool.org/download/ answers 404 for 6.8 [measured: 2026-11-02]
LT_URL = (
    "https://github.com/jxmorris12/language_tool_python/releases/download/"
    f"LanguageTool-{LT_VERSION}/LanguageTool-{LT_VERSION}.zip"
)
LT_SHA256 = "6a7f6b67b779ae9505f7579f0c41453ea8d1bd72ae750bdc2c55ba974281467d"
LT_PACKAGE = "language-tool-python"
LT_PACKAGE_VERSION = "3.4.0"
LT_LANG = {"es": "es", "en": "en-US"}
JAVA_MIN = 17
DEFAULT_LT_DIR = ROOT / ".cache" / "language_tool_python"
FETCH_HINT = "run `uv run python scripts/fetch_languagetool.py` first"
_JAVA_RE = re.compile(r'(?:java|openjdk)(?: version)? "?(\d+)(?:\.(\d+))?')


def release_dir(dest: Path = DEFAULT_LT_DIR) -> Path:
    return Path(dest) / f"LanguageTool-{LT_VERSION}"


def stamp_path(dest: Path = DEFAULT_LT_DIR) -> Path:
    return Path(dest) / f"LanguageTool-{LT_VERSION}.sha256.json"


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def installed(dest: Path = DEFAULT_LT_DIR) -> bool:
    """A release folder with its stamp (not re-hashed: `verify_release` does that)."""
    return stamp_path(dest).is_file() and (release_dir(dest) / "languagetool-server.jar").is_file()


def verify_release(dest: Path = DEFAULT_LT_DIR) -> None:
    """Raise ValueError unless the release folder matches its stamp, file by file."""
    stamp = stamp_path(dest)
    if not stamp.is_file():
        raise ValueError(f"{release_dir(dest)} has no stamp {stamp.name}; {FETCH_HINT}")
    want = json.loads(stamp.read_text(encoding="utf-8"))
    if want.get("version") != LT_VERSION or want.get("zip_sha256") != LT_SHA256:
        raise ValueError(f"{stamp} is not the stamp of the pinned release; {FETCH_HINT}")
    got = _tree_hashes(release_dir(dest))
    files = want["files"]
    differ = {k for k in got if k in files and got[k] != files[k]}
    changed = sorted((set(got) ^ set(files)) | differ)
    if changed:
        raise ValueError(
            f"{release_dir(dest)} differs from its stamp ({len(changed)} file(s), e.g. "
            f"{changed[:3]}); delete the folder and its stamp, then {FETCH_HINT}"
        )


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    for name in zf.namelist():
        parts = PurePosixPath(name.replace("\\", "/")).parts
        if name.startswith(("/", "\\")) or ".." in parts or (parts and ":" in parts[0]):
            raise ValueError(f"unsafe path in the LanguageTool zip: {name!r}")
    zf.extractall(dest)


def fetch(
    dest: Path = DEFAULT_LT_DIR,
    *,
    opener: Opener | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Download the pinned zip (sha256 checked), unpack it into `dest` and write the stamp;
    returns the release folder. A stamped folder is re-verified and reused; a folder without a
    stamp is refused (it was not unpacked by this function)."""
    dest = Path(dest)
    out = release_dir(dest)
    if stamp_path(dest).is_file():
        verify_release(dest)
        return out
    if out.exists():
        raise ValueError(
            f"{out} exists without a stamp (not unpacked by fetch_languagetool.py); delete it first"
        )
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp_dir = Path(tmp)
        archive = download_verified(
            LT_URL, tmp_dir / f"LanguageTool-{LT_VERSION}.zip", LT_SHA256, opener=opener, log=log
        )
        unpack = tmp_dir / "unpack"
        with zipfile.ZipFile(archive) as zf:
            _safe_extract(zf, unpack)
        src = unpack / out.name
        if not src.is_dir():
            raise ValueError(f"{LT_URL} has no {out.name}/ folder")
        files = _tree_hashes(src)
        src.replace(out)
    stamp = {"version": LT_VERSION, "zip_sha256": LT_SHA256, "files": files}
    stamp_path(dest).write_text(json.dumps(stamp, indent=1, sort_keys=True), encoding="utf-8")
    log(f"unpacked {out} ({len(files)} files, stamp {stamp_path(dest).name})")
    return out


def parse_java_major(text: str) -> int | None:
    """Major version from `java -version` output ("1.8.0" -> 8, "17.0.12" -> 17)."""
    m = _JAVA_RE.search(text)
    if not m:
        return None
    major = int(m.group(1))
    if major == 1 and m.group(2) is not None:
        return int(m.group(2))
    return major


def java_version() -> tuple[int | None, str]:
    """(major or None, first line of `java -version` or why there is none)."""
    java = shutil.which("java")
    if java is None:
        return None, "no `java` on the PATH"
    try:
        out = subprocess.run(  # noqa: S603 (java from shutil.which)
            [java, "-version"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError) as err:
        return None, f"`java -version` failed: {err}"
    text = (out.stderr + out.stdout).strip()
    return parse_java_major(text), (text.splitlines() or [""])[0]


def java_status() -> tuple[bool, str]:
    """(usable, reason): Java >= JAVA_MIN on the PATH."""
    major, line = java_version()
    if major is None:
        if line.startswith("no `java`"):
            return False, f"{line} (LanguageTool {LT_VERSION} needs Java >= {JAVA_MIN})"
        return False, f"could not read the Java version: {line[:200]!r}"
    if major < JAVA_MIN:
        return False, f"Java {major} found, LanguageTool {LT_VERSION} needs Java >= {JAVA_MIN}"
    return True, f"Java {major} ({line})"


def package_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(LT_PACKAGE)
    except PackageNotFoundError:
        return None


class Checker(Protocol):
    def check(self, text: str, lang: str) -> list[dict[str, Any]]:
        """Every match of `text`: rule_id, category, issue_type, offset, length, text."""
        ...

    def info(self, lang: str) -> dict[str, str]: ...

    def close(self) -> None: ...


def _match_dict(m: Any, text: str) -> dict[str, Any]:
    """A match as stored in rows. `offset` is in Python characters (the client converts
    LanguageTool's UTF-16 offsets); `text` is sliced from the checked text with it (the client's
    `matched_text` slices its context with the unconverted offset, wrong after a 4-byte
    character)."""
    return {
        "rule_id": m.rule_id,
        "category": m.category,
        "issue_type": m.rule_issue_type,
        "offset": m.offset,
        "length": m.error_length,
        "text": text[m.offset : m.offset + m.error_length],
    }


class LanguageToolChecker:
    """Local LanguageTool servers of the pinned release (from `DEFAULT_LT_DIR`, verified against
    its stamp), one per language, each started on first use with its language set once. Every
    failure (no Java, a server that does not start, a bad answer) is an OSError."""

    def __init__(self, lt_dir: Path = DEFAULT_LT_DIR) -> None:
        self.lt_dir = Path(lt_dir)
        self._tools: dict[str, Any] = {}
        self._java = ""
        self._verified = False

    def _preflight(self) -> None:
        if self._verified:
            return
        if not installed(self.lt_dir):
            raise FileNotFoundError(
                f"LanguageTool {LT_VERSION} not found in {self.lt_dir}; {FETCH_HINT}"
            )
        ok, reason = java_status()
        if not ok:
            raise OSError(reason)
        if os.environ.get("LTP_JAR_DIR_PATH"):
            raise OSError("unset LTP_JAR_DIR_PATH: grammar@1 uses only the pinned release")
        got = package_version()
        if got != LT_PACKAGE_VERSION:
            raise OSError(f"{LT_PACKAGE} {got} installed, grammar@1 pins {LT_PACKAGE_VERSION}")
        try:
            verify_release(self.lt_dir)
        except ValueError as err:
            raise OSError(str(err)) from err
        self._java = java_version()[1]
        self._verified = True

    def _tool(self, lang: str) -> Any:
        if lang not in self._tools:
            self._preflight()
            os.environ["LTP_PATH"] = str(self.lt_dir)
            import language_tool_python

            try:
                self._tools[lang] = language_tool_python.LanguageTool(
                    LT_LANG[lang], language_tool_download_version=LT_VERSION
                )
            except Exception as err:  # LanguageToolError (ServerError, JavaError, ...) and others
                raise OSError(f"LanguageTool {LT_VERSION} did not start: {err}") from err
        return self._tools[lang]

    def check(self, text: str, lang: str) -> list[dict[str, Any]]:
        tool = self._tool(lang)
        try:
            return [_match_dict(m, text) for m in tool.check(text)]
        except Exception as err:  # LanguageToolError derives from Exception
            raise OSError(f"LanguageTool {LT_VERSION} check failed: {err}") from err

    def info(self, lang: str) -> dict[str, str]:
        return {
            "lt_version": LT_VERSION,
            "lt_language": LT_LANG[lang],
            "lt_zip_sha256": LT_SHA256,
            "lt_package": f"{LT_PACKAGE}=={package_version()}",
            "java_version": self._java,
        }

    def close(self) -> None:
        for tool in self._tools.values():
            tool.close()
        self._tools = {}
