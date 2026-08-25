# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import time
import urllib.request

from loguru import logger


def fetch(url: str, *, max_bytes: int = 4000, timeout: int = 10) -> tuple[int, bytes]:
    """Single choke point for all raw HTTP GETs — logs URL, status, size, and latency
    so slow/duplicate network calls are visible."""
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read(max_bytes)
            logger.info("GET {:<90} -> {}  {:5d}B  {:.2f}s", url, resp.status, len(data), time.perf_counter() - start)
            return resp.status, data
    except Exception as e:
        logger.warning("GET {:<90} -> ERROR {}  {:.2f}s", url, e, time.perf_counter() - start)
        raise
