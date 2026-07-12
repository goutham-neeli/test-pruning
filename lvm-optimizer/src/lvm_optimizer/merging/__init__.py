"""Token-merging levers (category ``merging``): dynamic token-count reducers inside
the backbone. Importing the lever modules registers them (cheap, torch-free)."""

from .sdtm import SdtmHelper, SdtmMerge, apply_sdtm, disable_sdtm  # noqa: F401

__all__ = ["SdtmMerge", "apply_sdtm", "disable_sdtm", "SdtmHelper"]
