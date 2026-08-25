# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from huggingface_hub import HfApi, hf_hub_url, list_repo_files


class HubModel:
    """A thin wrapper around the Hugging Face Hub API used to resolve a
    pretrained config's weights file URL, with per-repo file-listing caching."""

    def __init__(self):
        self.api = HfApi()
        self._repo_files: dict[str, list[str]] = {}

    def _files_of(self, repo_id: str) -> list[str]:
        if repo_id not in self._repo_files:
            try:
                self._repo_files[repo_id] = list_repo_files(repo_id)
            except Exception:
                self._repo_files[repo_id] = []
        return self._repo_files[repo_id]

    def weights_url(self, model_cfg) -> str:
        direct_url = getattr(model_cfg, "url", None)
        if direct_url:
            return direct_url

        hf_hub_id = getattr(model_cfg, "hf_hub_id", None)
        if not hf_hub_id:
            return "N/A"

        weight_file = next(
            (f for f in self._files_of(hf_hub_id) if f.endswith((".safetensors", ".bin", ".pth", ".pt"))),
            None,
        )
        return hf_hub_url(hf_hub_id, weight_file) if weight_file else "No weight file found"
