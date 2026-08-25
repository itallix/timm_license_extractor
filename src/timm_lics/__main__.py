# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import csv
import os
import sys
import time
import timm
from dotenv import load_dotenv
from openai import OpenAI

from loguru import logger

from .catalog import TimmCatalog
from .hub import HubModel  # thin wrapper around HfApi/hf_hub_url/list_repo_files (weights_url logic)
from .licensing import (
    ArchitectureCodeLicense, ArchitectureWeightsLicense, FirstKnownLicense,
    HubCardLicense, HubReadmeLicense, License, LlmLicenseExtractor, Memoized, DefaultLicense,
)
from .prompt import Prompt
from .sources import SourceHeader

TIMM_REF = f"v{timm.__version__}" if hasattr(timm, "__version__") else "main"
RAW_BASE = f"https://raw.githubusercontent.com/huggingface/pytorch-image-models/{TIMM_REF}/"
BLOB_BASE = f"https://github.com/huggingface/pytorch-image-models/tree/{TIMM_REF}/"

load_dotenv() # load OPENAI_API_KEY from .env if present

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    colorize=True,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> "
        "<cyan>{name}</cyan> "
        "<level>{message}</level>"
    ),
)

_headers: dict[str, SourceHeader] = {}


def header_for(source_path: str) -> SourceHeader:
    if source_path not in _headers:
        _headers[source_path] = SourceHeader(RAW_BASE + source_path, BLOB_BASE + source_path)
    return _headers[source_path]


def arch_id(model_name: str) -> str:
    return model_name.split(".", 1)[0]


def main():
    client = OpenAI()
    code_extractor = LlmLicenseExtractor(client, Prompt("code_license"))
    weights_extractor = LlmLicenseExtractor(client, Prompt("weights_license"))
    readme_extractor = LlmLicenseExtractor(client, Prompt("readme_license"))

    catalog = TimmCatalog()
    hub = HubModel()

    output_filename = "timm_model_licenses.csv"
    fieldnames = ["model_id", "source_file", "code_license", "weights", "weights_license", "license_source"]
    records: dict[str, dict] = {}

    if os.path.exists(output_filename):
        with open(output_filename, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("weights_license") != "other":
                    records[row["model_id"]] = row

    models = timm.list_models(pretrained=True)
    missing = [m for m in models if m not in records]

    for i, model_name in enumerate(missing, 1):
        t0 = time.perf_counter()
        cfg = timm.get_pretrained_cfg(model_name)
        source_path = catalog.source_file(model_name)
        arch = arch_id(model_name)

        weights_url = hub.weights_url(cfg) if cfg else "N/A"
        weights_license = License("N/A", "N/A")
        code_license = License("N/A", "N/A")

        header = None
        if source_path:
            header = header_for(source_path)
            code_license = Memoized(
                ("code", source_path, arch),
                FirstKnownLicense(
                ArchitectureCodeLicense(header, arch, code_extractor),
                    DefaultLicense("Apache-2.0", BLOB_BASE + source_path)
                )
            ).license()

        if cfg:
            sources = []
            hf_hub_id = getattr(cfg, "hf_hub_id", None)
            if hf_hub_id:
                sources.append(Memoized(("hub", hf_hub_id), HubCardLicense(hub.api, hf_hub_id)))
                sources.append(Memoized(("hub-readme", hf_hub_id), HubReadmeLicense(hf_hub_id, readme_extractor)))
            if header is not None:
                sources.append(
                    Memoized(
                        ("weights", source_path, arch),
                        ArchitectureWeightsLicense(header, arch, weights_extractor)
                    )
                )
            if sources:
                weights_license = FirstKnownLicense(*sources).license()

        records[model_name] = {
            "model_id": model_name,
            "source_file": BLOB_BASE + source_path if source_path else "N/A",
            "code_license": code_license.identifier,
            "weights": weights_url,
            "weights_license": weights_license.identifier,
            "license_source": weights_license.source,
        }
        print(f"[{i}/{len(missing)}] {model_name} -> code: {code_license.identifier} "
              f"| weights: {weights_license.identifier} ({time.perf_counter() - t0:.2f}s)")

    with open(output_filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model_id in sorted(records):
            writer.writerow(records[model_id])

    print(f"\nDone! Exported to {output_filename}")


if __name__ == "__main__":
    main()
