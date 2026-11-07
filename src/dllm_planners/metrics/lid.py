"""fastText language identification for `language_fidelity@1`: the `lid.176.bin` model (where it
comes from, how it is fetched and checked) and a one-line `predict` wrapper.

Source [sourced: fasttext.cc/docs/en/language-identification.html, read 2026-11-02]: `lid.176.bin`
(126 MB; the compressed `.ftz` is less accurate and LCB uses the `.bin`), 176 languages, labels
`__label__<code>`. Licence of the model: CC BY-SA 3.0. Cite Joulin et al. 1607.01759 and
1612.03651. The file is not committed: `scripts/fetch_lid.py` downloads it from `LID_URL` into
`DEFAULT_LID_PATH` (gitignored .cache/) and checks `LID_SHA256` (pinned from our download on
2026-11-02, Last-Modified 2019-01-18; Meta publishes no hash); loading checks it again.

Package: `fasttext-wheel==0.9.2` [approved by Ciro, 2026-11-02], not the official `fasttext`
(LCB pins 0.9.3). The official package has only an sdist plus a macOS wheel and fails to compile
on Windows with MSVC 2019 [measured: 2026-11-02]. `fasttext-wheel` 0.9.2 has wheels for Windows
and Linux, and its C++ `src/` is identical to the official 0.9.2 sdist's; the official 0.9.3
differs from both in about 10 files of `src/` (args, densematrix, dictionary, fasttext, model,
...) and in the pybind file [measured: diff -rq of the three sdists, 2026-11-02]. In all of them
the one-line `predict(str)` does `np.array(probs, copy=False)`, which raises with numpy 2
[sourced: FastText.py of the sdists]. The list form `predict([line], k=1, threshold=0.0)` goes
through `multilinePredict` without that call, and `Identifier.predict` uses it: it gives the
same label and the same float as the one-line C++ call `model.f.predict(line + "\\n", 1, 0.0,
"strict")` that LCB's `lid_model.predict(line)` makes, on 3,672 lines (MGSM + IFEval prompts and
the smoke strings, both readings) [measured: 2026-11-02]. Switching package means changing
`LID_PACKAGE` and the pyproject line; the wrapper needs only `predict(list, k, threshold)`. No
numerical parity check of 0.9.2 against 0.9.3 was run."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from dllm_planners.metrics.downloads import Opener, download_verified, verify_file
from dllm_planners.models.registry import ROOT

LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
LID_SHA256 = "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e"
LID_LICENSE = "CC-BY-SA-3.0"
LID_PACKAGE = "fasttext-wheel"
DEFAULT_LID_PATH = ROOT / ".cache" / "fasttext" / "lid.176.bin"
FETCH_HINT = "run `uv run python scripts/fetch_lid.py` first"
LABEL_PREFIX = "__label__"


class Identifier(Protocol):
    def predict(self, line: str) -> tuple[str, float]:
        """(language code, probability) of the top-1 label of one line (no newline)."""
        ...

    def info(self) -> dict[str, str]: ...


def fetch(
    path: Path = DEFAULT_LID_PATH,
    *,
    opener: Opener | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    return download_verified(LID_URL, path, LID_SHA256, opener=opener, log=log)


def package_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(LID_PACKAGE)
    except PackageNotFoundError:
        return None


class FastTextIdentifier:
    """`lid.176.bin` loaded once (sha256 checked first)."""

    def __init__(self, path: Path = DEFAULT_LID_PATH) -> None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"fastText model not found at {path}; {FETCH_HINT}")
        verify_file(path, LID_SHA256)
        import fasttext

        self._model: Any = fasttext.load_model(str(path))
        self.path = path

    def predict(self, line: str) -> tuple[str, float]:
        if "\n" in line:
            raise ValueError("predict processes one line at a time (remove '\\n')")
        (labels,), (probs,) = self._model.predict([line], k=1, threshold=0.0)
        if len(labels) == 0:
            return "unknown", 0.0
        return labels[0].removeprefix(LABEL_PREFIX), float(probs[0])

    def info(self) -> dict[str, str]:
        return {
            "lid_model": self.path.name,
            "lid_sha256": LID_SHA256,
            "lid_package": f"{LID_PACKAGE}=={package_version()}",
        }


@lru_cache(maxsize=1)
def get_identifier() -> FastTextIdentifier:
    return FastTextIdentifier()
