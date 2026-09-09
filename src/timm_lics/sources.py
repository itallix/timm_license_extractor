# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import re
import urllib.request

from .net import fetch

class SourceHeader:
    """The first N lines of a timm source file's raw content on GitHub."""

    _GITHUB_REPO_RE = re.compile(r"https?://github\.com/([\w.-]+)/([\w.-]+)")
    _LICENSED_RE = re.compile(r"licensed\s+([A-Za-z0-9][\w.+\-]*(?:\s[\w.+\-]+){0,3})", re.IGNORECASE)
    _LICENSE_LINE_RE = re.compile(r"License:\s*(https?://\S+)\s*\(([^)]+)\)", re.IGNORECASE)

    def __init__(self, raw_url: str, blob_url: str, lines: int = 40):
        self._raw_url = raw_url
        self._blob_url = blob_url
        self._lines = lines
        self._text: str | None = None

    def text(self) -> str:
        if self._text is None:
            with urllib.request.urlopen(self._raw_url, timeout=10) as resp:
                raw = resp.read(16000).decode("utf-8", errors="ignore")
            self._text = "\n".join(raw.splitlines()[: self._lines])
        return self._text

    def blob_url(self) -> str:
        return self._blob_url

    def external_repo(self) -> str | None:
        """First external repo mentioned anywhere in the header (arch-agnostic)."""
        return self._first_external_repo_in(self.text())

    def external_repo_for(self, arch_id: str) -> str | None:
        """The external repo specifically associated with the given architecture, when
        the header describes multiple architectures each with their own repo (e.g.
        byobnet.py listing gernet_*, repvgg_*, mobileone_* separately). Falls back to
        the header-wide first match if no architecture-specific section is found."""
        family = arch_id.split("_")[0].lower()
        paragraphs = re.split(r"\n\s*\n", self.text())
        matching = [p for p in paragraphs if family and family in p.lower()]
        for paragraph in matching:
            repo = self._first_external_repo_in(paragraph)
            if repo:
                return repo
        return self.external_repo()

    def _first_external_repo_in(self, text: str) -> str | None:
        for owner, repo in self._GITHUB_REPO_RE.findall(text):
            if owner.lower() == "huggingface" and repo.lower() == "pytorch-image-models":
                continue
            return f"{owner}/{repo}"
        return None

    def _paragraphs_for(self, arch_id: str) -> list[str]:
        family = arch_id.split("_")[0].lower()
        paragraphs = re.split(r"\n\s*\n", self.text())
        matching = [p for p in paragraphs if family and family in p.lower()]
        return matching or paragraphs

    def stated_license_for(self, arch_id: str) -> str | None:
        """An explicit 'licensed X' statement found in the paragraph describing this
        architecture, if any — e.g. 'Code and weights: <url>, licensed MIT'."""
        for paragraph in self._paragraphs_for(arch_id):
            match = self._LICENSED_RE.search(paragraph)
            if match:
                return match.group(1).strip().rstrip(".")
            match = self._LICENSE_LINE_RE.search(paragraph)
            if match:
                return match.group(2).strip()
        return None


class ExternalRepoLicense:
    """A LICENSE file's text fetched from an external GitHub repo (main/master, common filenames)."""

    _cache: dict[str, tuple[str | None, str | None]] = {}
    _FILENAMES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-APACHE", "COPYING")

    def __init__(self, owner_repo: str):
        self._owner_repo = owner_repo

    def text_and_url(self) -> tuple[str | None, str | None]:
        if self._owner_repo not in self._cache:
            self._cache[self._owner_repo] = self._fetch()
        return self._cache[self._owner_repo]

    def _fetch(self) -> tuple[str | None, str | None]:
        for branch in ("main", "master"):
            for filename in self._FILENAMES:
                url = f"https://raw.githubusercontent.com/{self._owner_repo}/{branch}/{filename}"
                try:
                    status, data = fetch(url)
                    if status == 200:
                        blob = f"https://github.com/{self._owner_repo}/blob/{branch}/{filename}"
                        return data.decode("utf-8", errors="ignore"), blob
                except Exception:
                    continue
        return None, None


class ModelCardReadme:
    """A Hugging Face model card's README.md raw text."""

    def __init__(self, repo_id: str):
        self._repo_id = repo_id

    def text(self) -> str | None:
        for branch in ("main", "master"):
            url = f"https://huggingface.co/{self._repo_id}/raw/{branch}/README.md"
            try:
                with urllib.request.urlopen(url, timeout=10) as resp:
                    if resp.status == 200:
                        return resp.read(4000).decode("utf-8", errors="ignore")
            except Exception:
                continue
        return None

    def blob_url(self) -> str:
        return f"https://huggingface.co/{self._repo_id}/blob/main/README.md"
