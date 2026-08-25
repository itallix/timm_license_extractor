# timm-license-extractor

A tool that walks every pretrained model in [`timm`](https://github.com/huggingface/pytorch-image-models)
(PyTorch Image Models) and determines, for each model, the **license of its code** and the
**license of its pretrained weights** - using a combination of static analysis (source headers,
external LICENSE files, Hugging Face Hub card metadata) and an LLM fallback (OpenAI) for
free-text/prose cases. Results are exported to a CSV report.

## How it works

For every pretrained model name returned by `timm.list_models(..., pretrained=True)`, the tool:

1. Resolves the model's source file in the `timm` package (`TimmCatalog`, based on the installed
   `timm` version, pinned via `TIMM_REF`).
2. Determines the **code license** by trying, in order (`FirstKnownLicense`):
   1. `ArchitectureCodeLicense` — inspects the first ~40 lines of the source file header for the
      architecture. If it finds an explicit "licensed X" statement, it asks the LLM to normalize it
      to an SPDX id. If it instead references an external GitHub repo, it fetches that repo's
      `LICENSE`/`COPYING` file and asks the LLM to identify the license from its contents. If
      neither applies, it just feeds the raw header to the LLM.
   2. `DefaultLicense("Apache-2.0", ...)` — falls back to the `timm` repo's own license, since
      `pytorch-image-models` is Apache-2.0.
3. Determines the **weights license** by trying, in order (`FirstKnownLicense`):
   1. `HubCardLicense` — reads the `license` / `license_name` field from the Hugging Face Hub
      model card metadata (via `HfApi.model_info`), if the model has an `hf_hub_id`.
   2. `HubReadmeLicense` — if the card metadata doesn't have a usable license, fetches the model
      card's `README.md` prose (and any external repo/LICENSE it references) and asks the LLM to
      infer the license.
   3. `ArchitectureWeightsLicense` — as a last resort, asks the LLM to infer a weights license
      from the same source-file header used for the code license.
4. Resolves the weights download URL (`HubModel.weights_url`) — either a direct URL from the
   pretrained config, or a Hugging Face Hub URL to the first matching weight file
   (`.safetensors`, `.bin`, `.pth`, `.pt`).
5. Writes one row per model to the output CSV, with columns:
   `model_id, source_file, code_license, weights, weights_license, license_source`.

Repeated network/LLM lookups for the same source file, architecture, or Hub repo are cached via
`Memoized` to avoid duplicate calls when many model variants share the same architecture family.

## Requirements

- Python >= 3.9
- An OpenAI API key (for the LLM-based license extraction fallback)
- Dependencies (see `pyproject.toml`): `timm`, `openai`, `python-dotenv`

## Setup

```bash
uv sync
```

Create a .env file in the project root with your OpenAI key (loaded automatically via python-dotenv):

```bash
OPENAI_API_KEY=sk-...
```

## Running

```bash
uv run timm-lics
```

## Incremental runs

The tool is resumable: if `timm_model_licenses.csv` already exists, previously resolved rows are loaded and skipped on 
subsequent runs — except rows where weights_license == "other"**, which are retried. Only models missing from the 
existing CSV (or previously marked "other") are re-processed, and results are merged back into the same file, sorted by model_id`.