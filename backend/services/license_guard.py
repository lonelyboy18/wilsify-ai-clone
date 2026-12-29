"""
Commercial safe mode: refuses to load models that may not be used in a paid product.

    COMMERCIAL_SAFE_MODE=1   block them (what production must run)
    COMMERCIAL_SAFE_MODE=0   allow them (local development and research)
    not set                  blocked when APP_ENV / ENVIRONMENT is "production", else allowed
    PUBLIC_MODE on           always blocked, whatever the setting above says (services/public_mode.py)

An unreadable value counts as 1. Each loader calls `require(...)` before it imports or downloads anything, so the
check can't be skipped by a cached model or another caller. Reasons and sources: THIRD_PARTY_NOTICES.md.
"""
import logging
import os

from services import public_mode

logger = logging.getLogger(__name__)

# name -> (what it does in the app, why it is blocked)
BLOCKED = {
    "htdemucs": ("Stem separation", "the licence of the Demucs weights is unclear: they were trained on MUSDB18-HQ and Meta's internal data"),
    "btc-chord": ("The BTC chord model", "its weights were trained on research-only chord datasets"),
    "lv-chordia": ("The lv-chordia chord model", "its weights were trained on research-only chord datasets"),
    "allin1": ("The All-In-One rhythm model", "its weights were trained on research-only data and it needs madmom's non-commercial models"),
}
# Whisper sizes faster-whisper downloads itself. Any other name is a third-party repo with its own licence.
WHISPER_SIZES = {"tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en",
                 "large-v1", "large-v2", "large-v3", "large", "large-v3-turbo", "turbo"}


class CommercialUseBlocked(RuntimeError):
    """The message is safe to show to a user."""

    def __init__(self, model: str):
        what, why = BLOCKED[model]
        self.model = model
        super().__init__(f"{what} isn't available on this server (commercial safe mode).")
        self.reason = f"{model}: {why}"


def safe_mode() -> bool:
    if public_mode.on():
        return True
    value = os.environ.get("COMMERCIAL_SAFE_MODE", "").strip().lower()
    if value in ("0", "false", "no", "off"):
        return False
    if value:
        return True
    env = os.environ.get("APP_ENV") or os.environ.get("ENVIRONMENT") or ""
    return env.strip().lower() in ("production", "prod")


def is_blocked(model: str) -> bool:
    """`model` must be a key of BLOCKED; a typo raises instead of quietly allowing the model."""
    return bool(BLOCKED[model]) and safe_mode()


def require(model: str) -> None:
    """Raises CommercialUseBlocked when this model may not be used here."""
    if is_blocked(model):
        error = CommercialUseBlocked(model)
        logger.warning("Commercial safe mode refused %s", error.reason)
        raise error


def log_status() -> None:
    if safe_mode():
        logger.info("Commercial safe mode is ON; blocked: %s", ", ".join(BLOCKED))
    else:
        logger.warning("Commercial safe mode is OFF: models that may not be used commercially can load. Set COMMERCIAL_SAFE_MODE=1 in production.")
