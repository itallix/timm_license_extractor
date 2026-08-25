# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import timm


class TimmCatalog:
    """Maps timm model names to their implementing module / source file."""

    def __init__(self):
        self._module_of: dict[str, str] = {}
        for module in timm.list_modules():
            for name in timm.list_models(module=module, pretrained=True):
                self._module_of[name] = module

    def source_file(self, model_name: str) -> str | None:
        module = self._module_of.get(model_name)
        return f"timm/models/{module}.py" if module else None
