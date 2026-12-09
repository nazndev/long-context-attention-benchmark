"""Import probes. A failed import is an unresolved dependency, not a fallback."""

from __future__ import annotations

import importlib
import os
from typing import Any


MODULES = {
    "torch": "torch",
    "ring_flash_attn": "ring_flash_attn",
    "lightseq": "lightseq_async_attn",
    "deepspeed": "deepspeed",
    "yunchang": "yunchang",
    "flash_attn": "flash_attn",
}


LICENSE_APPROVAL_ENV = "SPBENCH_DISTFLASHATTN_LICENSE_APPROVED"
LICENSE_REFERENCE_ENV = "SPBENCH_DISTFLASHATTN_LICENSE_APPROVAL_REFERENCE"


def distflashattn_license_approval() -> tuple[bool, str]:
    if os.environ.get(LICENSE_APPROVAL_ENV) != "1":
        return False, (
            "DistFlashAttn is blocked: LightSeq has no project license file. "
            f"Do not install or import it without documented approval; set {LICENSE_APPROVAL_ENV}=1 "
            f"and {LICENSE_REFERENCE_ENV} only after approval."
        )
    reference = os.environ.get(LICENSE_REFERENCE_ENV, "").strip()
    if not reference:
        return False, (
            "DistFlashAttn is blocked: the explicit license approval flag is set but no approval "
            f"reference was provided in {LICENSE_REFERENCE_ENV}."
        )
    return True, f"Explicit DistFlashAttn license approval reference: {reference}"


def probe_dependencies() -> dict[str, Any]:
    found = {}
    license_approved, _approval_reason = distflashattn_license_approval()
    for name, module in MODULES.items():
        if name == "lightseq" and not license_approved:
            found[name] = False
            continue
        try:
            importlib.import_module(module)
        except Exception:
            found[name] = False
        else:
            found[name] = True
    found["distflashattn_license_approved"] = license_approved
    return found
