# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import Protocol
from dataclasses import dataclass
import time

from loguru import logger

from .prompt import Prompt
from .sources import SourceHeader, ExternalRepoLicense, ModelCardReadme

@dataclass(frozen=True)
class License:
    """An SPDX identifier paired with the URL it was derived from."""

    identifier: str
    source: str

    def is_known(self) -> bool:
        value = self.identifier.strip().lower()
        return value not in {"", "other", "not specified", "license field not found in card metadata"}


class LlmLicenseExtractor:
    """A single OpenAI chat completion configured with one system prompt."""

    def __init__(self, client, prompt: Prompt, model: str = "gpt-5-mini"):
        self._client = client
        self._prompt = prompt
        self._model = model

    def identifier_for(self, content: str) -> str:
        start = time.perf_counter()
        kwargs = dict(
            model=self._model,
            messages=[
                {"role": "system", "content": self._prompt.text()},
                {"role": "user", "content": content},
            ],
        )
        if not self._model.startswith("gpt-5"):
            kwargs["temperature"] = 0
        completion = self._client.chat.completions.create(**kwargs)
        identifier = completion.choices[0].message.content.strip()
        logger.info(
            "LLM {:<16} -> {:<20}  {:.2f}s  {} chars in",
            self._prompt.name(), identifier, time.perf_counter() - start, len(content),
        )
        return identifier


class LicenseSource(Protocol):
    def license(self) -> License: ...


class ArchitectureCodeLicense:
    """The code license for one architecture within a (possibly multi-arch) source file."""

    def __init__(self, header: SourceHeader, arch_id: str, extractor: LlmLicenseExtractor):
        self._header = header
        self._arch_id = arch_id
        self._extractor = extractor

    def license(self) -> License:
        try:
            stated = self._header.stated_license_for(self._arch_id)
            if stated:
                content = (
                    f"The header of a source code file explicitly states 'licensed {stated}' for "
                    f"the model architecture '{self._arch_id}'. Map '{stated}' to its correct SPDX "
                    "identifier (e.g. 'MIT' -> MIT, 'Apache 2.0' -> Apache-2.0). Reply with ONLY the "
                    "SPDX identifier."
                )
                return License(self._extractor.identifier_for(content), self._header.blob_url())

            external_repo = self._header.external_repo_for(self._arch_id)
            license_text, license_url = (None, None)
            if external_repo:
                license_text, license_url = ExternalRepoLicense(external_repo).text_and_url()

            if license_text:
                content = (
                    f"Model architecture: {self._arch_id}\n\n"
                    f"Source file header (may include authorship/rewrite notes):\n\n{self._header.text()}\n\n"
                    f"The following is the content of a LICENSE file from {external_repo}, "
                    "which was mentioned in the header as a reference — only use this LICENSE if the header "
                    "indicates the code was copied/derived from it, not if the header states the code was "
                    f"independently rewritten:\n\n{license_text}"
                )
                source = license_url
            else:
                content = (
                    f"Model architecture: {self._arch_id}\n\n"
                    "The following is the header of a source code file. It may either state a "
                    "license directly, or reference another repository/LICENSE file for licensing "
                    f"terms.\n\nHeader:\n\n{self._header.text()}"
                )
                source = self._header.blob_url()

            return License(self._extractor.identifier_for(content), source)
        except Exception as e:
            return License(f"Error: {e}", self._header.blob_url())


class DefaultLicense:
    """A constant fallback license, used as the last resort in a FirstKnownLicense chain."""

    def __init__(self, identifier: str, source: str):
        self._license = License(identifier, source)

    def license(self) -> License:
        return self._license


class ArchitectureWeightsLicense:
    """The weights/checkpoint license for one architecture, inferred from a source header."""

    def __init__(self, header: SourceHeader, arch_id: str, extractor: LlmLicenseExtractor):
        self._header = header
        self._arch_id = arch_id
        self._extractor = extractor

    def license(self) -> License:
        try:
            content = (
                f"Model architecture: {self._arch_id}\n\n"
                f"The following is the header of a source code file:\n\nHeader:\n\n{self._header.text()}"
            )
            identifier = self._extractor.identifier_for(content)
            return License(identifier, self._header.blob_url())
        except Exception as e:
            return License(f"Error: {e}", self._header.blob_url())


class HubCardLicense:
    """The license declared in a Hugging Face model repo's card metadata."""

    def __init__(self, api, repo_id: str):
        self._api = api
        self._repo_id = repo_id

    def license(self) -> License:
        readme_url = f"https://huggingface.co/{self._repo_id}/blob/main/README.md"
        try:
            info = self._api.model_info(self._repo_id)
        except Exception as e:
            return License(f"Error: {e}", readme_url)

        card = info.card_data or {}
        lic = card.get("license")
        if lic and str(lic) != "other":
            return License(str(lic), readme_url)
        if card.get("license_name"):
            return License(str(card["license_name"]), readme_url)
        return License("other", readme_url)


class HubReadmeLicense:
    """A license inferred from a model card's README prose (+ any external LICENSE it references)."""

    def __init__(self, repo_id: str, extractor: LlmLicenseExtractor):
        self._repo_id = repo_id
        self._extractor = extractor

    def license(self) -> License:
        readme = ModelCardReadme(self._repo_id)
        text = readme.text()
        if not text:
            return License("License field not found in card metadata", readme.blob_url())

        external_repo = SourceHeader.__new__  # n/a - reuse regex directly below
        import re
        match = re.search(r"https?://github\.com/([\w.-]+)/([\w.-]+)", text)
        license_text, license_url = (None, None)
        if match:
            license_text, license_url = ExternalRepoLicense(f"{match.group(1)}/{match.group(2)}").text_and_url()

        if license_text:
            content = f"The following is the content of a LICENSE file from {match.group(1)}/{match.group(2)}:\n\n{license_text}"
            source = license_url
        else:
            content = (
                "The following is a Hugging Face model card README. It may state a license directly "
                "(e.g. in YAML front matter or prose), or reference another repository/LICENSE file "
                f"for licensing terms.\n\nREADME:\n\n{text}"
            )
            source = readme.blob_url()

        try:
            return License(self._extractor.identifier_for(content), source)
        except Exception as e:
            return License(f"Error: {e}", source)


class FirstKnownLicense:
    """Tries each license source in order, returning the first one that's actually known.
    Replaces the manual if/elif hub-vs-source precedence chain in the original main()."""

    def __init__(self, *sources: LicenseSource):
        self._sources = sources

    def license(self) -> License:
        last = License("Not specified", "N/A")
        for source in self._sources:
            last = source.license()
            if last.is_known():
                return last
        return last


class Memoized:
    """Caches a LicenseSource's result by a given key, avoiding duplicate network/LLM calls."""

    _cache: dict = {}

    def __init__(self, key, inner: LicenseSource):
        self._key = key
        self._inner = inner

    def license(self) -> License:
        if self._key not in Memoized._cache:
            Memoized._cache[self._key] = self._inner.license()
        return Memoized._cache[self._key]
