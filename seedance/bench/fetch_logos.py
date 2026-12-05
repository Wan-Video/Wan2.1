"""Fetch official brand marks for the benchmark charts.

    python -m seedance.bench.fetch_logos          # download everything
    python -m seedance.bench.fetch_logos --list   # show the manifest
    python -m seedance.bench.fetch_logos --only sora,veo

Logos come from two community icon collections, not from vendor sites:

* **lobe-icons** (github.com/lobehub/lobe-icons, MIT) — AI-provider and model
  marks: OpenAI/Sora, Runway, Pika, Luma, Kling, Hunyuan, CogVideo, ByteDance,
  Qwen/Alibaba, and more.
* **Simple Icons** (github.com/simple-icons/simple-icons, CC0-1.0) — general
  brand marks, used where lobe-icons has no entry.

**The marks themselves remain the trademarks of their owners.** The collections'
licences cover the SVG files, not the underlying brands. Downloaded files land
in ``seedance/bench/logos/`` and are picked up automatically by the chart
renderer. If your use is commercial, check each brand's usage guidelines — or
delete the file and fall back to the built-in monogram, which is what happens
when a logo is absent.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .logos import logo_dir

__all__ = ["LogoSource", "MANIFEST", "fetch", "fetch_all"]

LOBE = (
    "https://raw.githubusercontent.com/lobehub/lobe-icons/master/"
    "packages/static-svg/icons/{name}.svg"
)
SIMPLE = "https://raw.githubusercontent.com/simple-icons/simple-icons/develop/icons/{name}.svg"


@dataclass(frozen=True)
class LogoSource:
    """Where one chart key's mark comes from."""

    key: str  # the key used in results JSON
    collection: str  # "lobe" | "simple"
    name: str  # file name inside that collection
    owner: str  # trademark holder, for the NOTICE
    note: str = ""

    @property
    def url(self) -> str:
        return (LOBE if self.collection == "lobe" else SIMPLE).format(name=self.name)

    @property
    def license(self) -> str:
        return "MIT (lobe-icons)" if self.collection == "lobe" else "CC0-1.0 (Simple Icons)"


MANIFEST: Tuple[LogoSource, ...] = (
    # the models charted by the shipped result sets
    LogoSource("seedance", "lobe", "doubao", "ByteDance",
               "Seedance ships under ByteDance's Doubao/Seed family"),
    LogoSource("bytedance", "lobe", "bytedance", "ByteDance"),
    LogoSource("wan", "lobe", "qwen", "Alibaba",
               "Wan is Alibaba's video family; Qwen is the closest official mark"),
    LogoSource("alibaba", "lobe", "alibaba", "Alibaba"),
    LogoSource("sora", "lobe", "sora", "OpenAI"),
    LogoSource("openai", "lobe", "openai", "OpenAI"),
    LogoSource("veo", "lobe", "gemini", "Google",
               "Veo has no separate mark in either collection; Gemini is Google's model brand"),
    LogoSource("google", "simple", "google", "Google"),
    LogoSource("kling", "lobe", "kling", "Kuaishou"),
    LogoSource("kuaishou", "simple", "kuaishou", "Kuaishou"),
    LogoSource("runway", "lobe", "runway", "Runway"),
    LogoSource("pika", "lobe", "pika", "Pika Labs"),
    LogoSource("luma", "lobe", "luma", "Luma AI"),
    LogoSource("hunyuan", "lobe", "hunyuan", "Tencent"),
    LogoSource("tencent", "lobe", "tencent", "Tencent"),
    LogoSource("cogvideo", "lobe", "cogvideo", "Zhipu AI"),
    LogoSource("zhipu", "lobe", "zhipu", "Zhipu AI"),
    LogoSource("svd", "lobe", "stability", "Stability AI"),
    LogoSource("ltx", "lobe", "lightricks", "Lightricks"),
    LogoSource("minimax", "lobe", "minimax", "MiniMax"),
    LogoSource("hailuo", "lobe", "hailuo", "MiniMax"),
    LogoSource("vidu", "lobe", "vidu", "Shengshu"),
    LogoSource("videopoet", "simple", "google", "Google", "VideoPoet is a Google model"),
    LogoSource("meta", "lobe", "meta", "Meta"),
    LogoSource("huggingface", "simple", "huggingface", "Hugging Face"),
    LogoSource("nvidia", "simple", "nvidia", "NVIDIA"),
)

NOTICE_HEADER = """# Third-party brand marks

These SVGs were fetched by `python -m seedance.bench.fetch_logos`. They are
included so the benchmark charts show each model's real mark instead of a
placeholder monogram.

**Each mark is the trademark of its owner, listed below.** The collection
licences (MIT for lobe-icons, CC0-1.0 for Simple Icons) cover the SVG files,
not the brands. Inclusion here is nominative use — identifying which model a
bar refers to — and implies no affiliation with or endorsement by any of these
companies. If you redistribute these charts or use them commercially, check the
relevant brand guidelines. Deleting a file is always safe: the chart falls back
to a built-in monogram.

| file | brand owner | collection | licence |
|---|---|---|---|
"""


def _download(url: str, timeout: int = 20) -> Optional[bytes]:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
            if response.status != 200:
                return None
            data = response.read()
    except Exception:
        return None
    if b"<svg" not in data[:400]:
        return None
    return data


def fetch(
    source: LogoSource, directory: Optional[str] = None, *, overwrite: bool = True
) -> Optional[str]:
    """Download one mark. Returns the path, or ``None`` if it could not be fetched."""
    directory = directory or logo_dir()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{source.key}.svg")
    if os.path.exists(path) and not overwrite:
        return path
    data = _download(source.url)
    if data is None:
        return None
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def fetch_all(
    keys: Optional[Sequence[str]] = None,
    directory: Optional[str] = None,
    *,
    overwrite: bool = True,
    verbose: bool = True,
) -> Dict[str, Optional[str]]:
    """Fetch the manifest (or a subset). Writes a NOTICE with the attributions."""
    directory = directory or logo_dir()
    wanted = [s for s in MANIFEST if keys is None or s.key in set(keys)]
    results: Dict[str, Optional[str]] = {}
    got: List[LogoSource] = []
    for source in wanted:
        path = fetch(source, directory, overwrite=overwrite)
        results[source.key] = path
        if path:
            got.append(source)
        if verbose:
            print(f"[{'ok  ' if path else 'FAIL'}] {source.key:<12} <- "
                  f"{source.collection}:{source.name}")

    if got:
        lines = [NOTICE_HEADER]
        for source in sorted(got, key=lambda s: s.key):
            note = f" — {source.note}" if source.note else ""
            lines.append(
                f"| `{source.key}.svg` | {source.owner}{note} | "
                f"{'lobe-icons' if source.collection == 'lobe' else 'Simple Icons'} | "
                f"{source.license} |"
            )
        lines.append("")
        with open(os.path.join(directory, "NOTICE.md"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, help="comma-separated keys to fetch")
    parser.add_argument("--list", action="store_true", help="print the manifest and exit")
    parser.add_argument("--dir", default=None, help="target directory")
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        print(f"{'key':<12}{'owner':<16}{'source'}")
        for source in MANIFEST:
            print(f"{source.key:<12}{source.owner:<16}{source.collection}:{source.name}")
        return 0

    keys = [k.strip() for k in args.only.split(",")] if args.only else None
    results = fetch_all(keys, args.dir, overwrite=not args.no_overwrite)
    missing = [k for k, v in results.items() if v is None]
    print()
    print(f"{len(results) - len(missing)}/{len(results)} fetched into {args.dir or logo_dir()}")
    if missing:
        print(f"not available: {', '.join(missing)} — those keep their monogram tiles")
    print("re-render the charts with: python -m seedance.bench.make_charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
