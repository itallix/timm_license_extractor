# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path


class Prompt:
    """A named system prompt, lazily loaded from the package's prompts directory."""

    _DIR = Path(__file__).parent / "prompts"

    def __init__(self, name: str):
        self._name = name

    def name(self) -> str:
        return self._name

    def text(self) -> str:
        return (self._DIR / f"{self._name}.txt").read_text(encoding="utf-8")
