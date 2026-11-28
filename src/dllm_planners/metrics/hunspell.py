"""Hunspell dictionaries for `broken_words@2`: where they come from, how they are fetched and
checked, and how they are loaded (spylls, pure Python).

Source [sourced: github.com/LibreOffice/dictionaries at commit `DICT_COMMIT`, folders es/ and en/]:
- Spanish: 22 of the 23 `es/es_*` dictionaries of the RLA-ES project, tri-licensed GPL >= 3,
  LGPL >= 3 or MPL >= 1.1 (es/LICENSE.md). Their .dic files all differ, so the union needs all of
  them. Left out: es_UY, whose .aff does not load in spylls 0.1.7 (the SFX block at line 6053
  announces 138 rules and has 137, so the next block's header is read as a rule) [measured:
  2026-11-02]; the files are used as published, never patched.
- English: `en/en_US` (SCOWL word list, Kevin Atkinson's permissive licence; affix file under
  Ispell's BSD licence, README_en_US.txt) and `en/en_GB` (LGPL, README_en_GB.txt).

Added 2026-11-27 (same commit; folders listed that day) [sourced: the README of each folder]:
- German: `de/de_DE_frami` (igerman98 plus the unreviewed "frami" additions, GPL 2 or 3,
  README_de_DE_frami.txt; the de_AT and de_CH variants are not used).
- French: `fr_FR/dictionaries/fr` (the only French spelling dictionary in that folder).
- Russian: `ru_RU/ru_RU` (Alexander I. Lebedev, BSD-style licence, README_ru_RU.txt).
- Swahili: `sw_TZ/sw_TZ` (Alberto Escudero-Pascual, release 1.1 of 2005, README_sw_TZ.txt).
- Telugu: `te_IN/te_IN` (IndLinux Aspell list adapted to Hunspell by Arjuna Rao Chavala, GPL >= 2,
  README_te_IN.txt).
- Bengali: none. `bn_BD/bn_BD.aff` does not load in spylls 0.1.7: affix headers such as
  `SFX X Y 2$` (line 142) are not integers, and with those fixed by hand a later header still
  fails [measured: 2026-11-27, on a scratch copy]; Hunspell's own reader uses atoi and tolerates
  them. As with es_UY the files are never patched, so Bengali has no Hunspell dictionary and
  `broken_words@2` uses wordfreq only for it (`metrics/broken_words_v2.py`).
Japanese, Chinese and Thai get no dictionary: they have no whitespace word boundaries and
`broken_words@2` refuses them.

The files (about 36 MB) are not committed: `scripts/fetch_dictionaries.py` downloads them from the
pinned commit into `DEFAULT_DICT_DIR` (under the gitignored .cache/) and checks every sha256
against `SHA256`; loading checks them again, so a changed file never scores silently."""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from dllm_planners.models.registry import ROOT

DICT_COMMIT = "4f1df64b2e8e14751aa7c2205d170ca016071315"
BASE_URL = f"https://raw.githubusercontent.com/LibreOffice/dictionaries/{DICT_COMMIT}"
DEFAULT_DICT_DIR = ROOT / ".cache" / "hunspell" / DICT_COMMIT
ES_REGIONS = "AR BO CL CO CR CU DO EC ES GQ GT HN MX NI PA PE PH PR PY SV US VE".split()
EXCLUDED_DICTS = ("es_UY", "bn_BD")  # do not load in spylls 0.1.7, see the module doc
LANG_DICTS: dict[str, tuple[str, ...]] = {
    "es": tuple(f"es_{r}" for r in ES_REGIONS),
    "en": ("en_US", "en_GB"),
    "de": ("de_DE_frami",),
    "fr": ("fr",),
    "ru": ("ru_RU",),
    "bn": (),  # bn_BD is excluded (module doc): wordfreq only
    "sw": ("sw_TZ",),
    "te": ("te_IN",),
}
# repo folder of a dictionary, when it is not the part of the name before the first "_"
DICT_FOLDERS = {"fr": "fr_FR/dictionaries", "ru_RU": "ru_RU", "sw_TZ": "sw_TZ", "te_IN": "te_IN"}
SHA256 = {
    "es_AR.aff": "e9a96514295f8664db270d024c345700ccb9410a384eb71aec0fe5f0931d8c70",
    "es_BO.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_CL.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_CO.aff": "243d5dc50b68261dd10118799724beb95a6c19d4f9d6848ebfc977430bf2f8e2",
    "es_CR.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_CU.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_DO.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_EC.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_ES.aff": "e73a9bf8e1383f4986a5dc9e2fbed49371c0c61f511c626d15586bd433c1cad9",
    "es_GQ.aff": "674c5a4b4d39fd3b4452f045a4e6e0649db4a2ce23f5903df8c311e21f1a757c",
    "es_GT.aff": "2cdfcb8d86b70090b3f23f2fe2b6d9d6cfa5f76c803fa8229c674af2b87e6adc",
    "es_HN.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_MX.aff": "d966cb748e4a688ed75ec84b50c0835ac438e5325ee4fce703a093794f9cba7e",
    "es_NI.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_PA.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_PE.aff": "d966cb748e4a688ed75ec84b50c0835ac438e5325ee4fce703a093794f9cba7e",
    "es_PH.aff": "674c5a4b4d39fd3b4452f045a4e6e0649db4a2ce23f5903df8c311e21f1a757c",
    "es_PR.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_PY.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_SV.aff": "dc8213bb8fb08e51dd5869b348d873de23f89e3315656396ca3031fe1d7ffcea",
    "es_US.aff": "674c5a4b4d39fd3b4452f045a4e6e0649db4a2ce23f5903df8c311e21f1a757c",
    "es_VE.aff": "d966cb748e4a688ed75ec84b50c0835ac438e5325ee4fce703a093794f9cba7e",
    "es_AR.dic": "4fe3e193425bb3841ee218d36a9fc95d85b8daa8909363bdbba55a2f9f4e3d1d",
    "es_BO.dic": "c882b993a0ae83c94ab94c4b84a8f8300979e0e44fc4dceb2f15eaba521a30e7",
    "es_CL.dic": "e249a50ed9c9b939801bd2ba12099c9decb59217782c59fc65e7f72831b0b401",
    "es_CO.dic": "10f5e38e1c6898194cd860c237b1569725f721eb5eb0705e3a7158c69652c226",
    "es_CR.dic": "073b27663394a297eb1c896419b5b5518bd5b345acfe244d00968433ad9709bd",
    "es_CU.dic": "3fc1bb0eeffdb99ec8851166453b8d32745da51e9d1036c689f2512dd22c887c",
    "es_DO.dic": "194293e1785b2a0ce9b8166cdc4164afebc1ef57db92305786b32350fcb13832",
    "es_EC.dic": "caeea1b6bb09c80ca1ff36c81a02ca868fe709f330ac4303806cbf1cd7a6bc0b",
    "es_ES.dic": "6975dddec3d5d2c676069537bc67b4b5f786c65c5d4cf6703a82acf779ac9ec1",
    "es_GQ.dic": "967175eb16b2cccd8f1ed327098c279848840fff6fe0f729fcf614ec77c54380",
    "es_GT.dic": "f424e3546db88d36b38bbc735fd01126296a4f7500ca1368d7017fac561107e7",
    "es_HN.dic": "a1fa7c74a68cb4e7746bae221dd53a27467c320a1cdc2d712cf55926896ee28d",
    "es_MX.dic": "44ce35af220962c68f97962776639bef271f7d90a85ba924b539a36e33315f82",
    "es_NI.dic": "4d7ecc54d369aab904733e64729fffa42413412e14e6a27a32f7fbd56e9161b9",
    "es_PA.dic": "bd87e7e25b776d8fe96c4197360909b41d45289ec91c7c47eb000948c04a3ae2",
    "es_PE.dic": "1d810a0a319fee329000538cf4df76621bb71228172558b87490f8b9c19b9d75",
    "es_PH.dic": "ce05ef779b88e398b9949cb873ee3cf0827685884116d48250d157f50faeb9b3",
    "es_PR.dic": "11e0815f41a25aac5d6871a13767b1c14a1c6ad5a7c40b359fc4c22f8297ff7f",
    "es_PY.dic": "f9a18929f9e5234bc4aba83df1744351156932cb47b77b2ed3358c3170bb41ff",
    "es_SV.dic": "3a015f4469046d37806bf374c4d88149cdf570f467a60732f50d736f23d9cac5",
    "es_US.dic": "d46932a5c0ec3881fdf265333df4de45a73de51741baedcb5bb54d37b03979c8",
    "es_VE.dic": "57eb3aa695c24e1f8f469ac86367b952194c08ee25bc2b761ba4681686ccc723",
    "en_GB.aff": "0fd6ed120ef28957847d98ba5149b117e27116cf81b5aa36208453f6755a36fd",
    "en_US.aff": "e746c882dd6f303c2c46e7452804b9201115a6942cfeb15f18f8edf774d2e24e",
    "en_GB.dic": "04e90f34f5263bf26780e9c4a442e9ad16584e227af49ddd1b3b21b01df5b29c",
    "en_US.dic": "f0b1a234bd178bdd01875b2a392a9647f888b8fe879f79c52aae62c2759b3647",
    # added 2026-11-27 [measured: downloaded from BASE_URL that day]
    "de_DE_frami.aff": "646bf3333ac69c23e9d794533ee5241d6f755c359e8fe10a648f87613743d594",
    "de_DE_frami.dic": "4ca3c958b0e5545910999bc246f668840bf8ede3df8e5e6790d05edd5a586c38",
    "fr.aff": "c176610cd5dc4846806a65ddd029f422d87978bf58f224aa44222662a16a2de5",
    "fr.dic": "b78a868e31dd6e373b6c3217969afb898a9acde828a5e7ef97308da42218c88c",
    "ru_RU.aff": "38ce7d4af78e211e9bafe4bf7e3d6a2c420591136cb738ec6648f8fdf6524cd7",
    "ru_RU.dic": "f6047416a0204adbecf3a451b874ec8a97ee37e2cbc714466ef04d8dbcc0d6fc",
    "sw_TZ.aff": "1626aaf2b428ebcc6112abe742e95d4ebcc6576af65fad3ba2d32ddb403f3049",
    "sw_TZ.dic": "e17d7c89fc5479198692d73aef8c23edd20d441347311a79befd67f79be62c28",
    "te_IN.aff": "24883e46a03ebb381f40ce2c0ae59c30c6e3e14808de224c0005935bf3565b1e",
    "te_IN.dic": "d8f2eb5301199b1e8874545c9ffc5058fc1d2cc76ea1fdf0765338501906b719",
}
FETCH_HINT = "run `uv run python scripts/fetch_dictionaries.py` first"


def files_of(langs: Iterable[str]) -> list[str]:
    """File names (`es_AR.aff`, ...) of every dictionary of the given languages."""
    return [
        f"{name}.{ext}" for lang in langs for name in LANG_DICTS[lang] for ext in ("aff", "dic")
    ]


def file_url(name: str) -> str:
    stem = name.rsplit(".", 1)[0]
    folder = DICT_FOLDERS.get(stem, name.split("_", 1)[0])
    return f"{BASE_URL}/{folder}/{name}"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(path: Path, name: str | None = None) -> None:
    """Raise ValueError unless the file's sha256 is the pinned one."""
    name = name or Path(path).name
    got = sha256_of(path)
    if got != SHA256[name]:
        raise ValueError(f"{path}: sha256 {got} differs from the pinned {SHA256[name]}")


def fetch(
    dest: Path = DEFAULT_DICT_DIR,
    langs: Iterable[str] = ("es", "en"),
    *,
    opener: Callable[[str], bytes] | None = None,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Download the missing dictionary files of `langs` into `dest` and check every file's
    sha256 (existing ones too). A download with the wrong hash is not kept."""

    def default_open(url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (pinned https)
            return response.read()

    get = opener or default_open
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in files_of(langs):
        path = dest / name
        if not path.is_file():
            data = get(file_url(name))
            got = hashlib.sha256(data).hexdigest()
            if got != SHA256[name]:
                raise ValueError(f"{file_url(name)}: sha256 {got} differs from {SHA256[name]}")
            tmp = path.with_name(name + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            log(f"fetched {name}")
        verify(path, name)
        paths.append(path)
    return paths


def load_dictionaries(lang: str, dict_dir: Path = DEFAULT_DICT_DIR) -> list[Any]:
    """The spylls `Dictionary` objects of one language, after checking their hashes."""
    from spylls.hunspell import Dictionary

    dict_dir = Path(dict_dir)
    out = []
    for name in LANG_DICTS[lang]:
        for ext in ("aff", "dic"):
            path = dict_dir / f"{name}.{ext}"
            if not path.is_file():
                raise FileNotFoundError(f"missing Hunspell file {path}: {FETCH_HINT}")
            verify(path)
        out.append(Dictionary.from_files(str(dict_dir / name)))
    return out
