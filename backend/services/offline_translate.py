"""
Lyrics translation without any online service: Meta's M2M100 (418M, MIT licence) on the CPU.

About 2 GB, downloaded once. A request never waits for that: until the files are here `translate` starts the download
in the background and raises NotReady. Konkani isn't one of its languages.
"""
import logging
import os
import threading

logger = logging.getLogger(__name__)

MODEL = "facebook/m2m100_418M"
REVISION = "55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636"
FILES = ["config.json", "generation_config.json", "pytorch_model.bin", "sentencepiece.bpe.model",
         "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]
LANGUAGES = {"en", "hi", "mr", "ta", "es", "fr", "pt", "de", "ko", "ja", "it", "ar"}
BATCH = 16

_lock = threading.Lock()  # one translation at a time: the tokenizer keeps the source language as state
_loaded = None
_download: threading.Thread | None = None


class NotReady(Exception):
    """The model can't be used yet. The message is safe to show to a user."""


def supports(source: str, target: str) -> bool:
    return source in LANGUAGES and target in LANGUAGES


def _local_folder() -> str | None:
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, local_files_only=True)
    except Exception:
        return None


def _fetch() -> None:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES)
        logger.info("Offline translation model downloaded")
    except Exception as e:  # the next request tries again
        logger.warning("Offline translation model download failed: %s", e)


def _load():
    global _loaded, _download
    if _loaded is None:
        try:
            import sentencepiece  # noqa: F401  (the tokenizer needs it)
            from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        except ImportError as e:
            logger.warning("Offline translation needs transformers and sentencepiece: %s", e)
            raise NotReady("Offline translation isn't installed on this server.") from e
        folder = _local_folder()
        if folder is None or not all(os.path.exists(os.path.join(folder, f)) for f in FILES):
            if _download is None or not _download.is_alive():
                _download = threading.Thread(target=_fetch, daemon=True, name="translation-download")
                _download.start()
            raise NotReady("Translation is being set up for the first time (a 2 GB download). Try again in a few minutes.")
        _loaded = M2M100Tokenizer.from_pretrained(folder), M2M100ForConditionalGeneration.from_pretrained(folder).eval()
    return _loaded


def translate(texts: list[str], source: str, target: str) -> list[str]:
    """One translation per text, in order; blank texts stay blank. Raises NotReady."""
    if os.environ.get("TESTING") == "1":
        raise NotReady("Offline translation is off in tests.")
    out = list(texts)
    todo = [i for i, t in enumerate(texts) if t.strip()]
    with _lock:
        tokenizer, model = _load()
        import torch

        tokenizer.src_lang = source
        for at in range(0, len(todo), BATCH):
            part = todo[at: at + BATCH]
            batch = tokenizer([texts[i] for i in part], return_tensors="pt", padding=True, truncation=True, max_length=200)
            with torch.inference_mode():
                ids = model.generate(**batch, forced_bos_token_id=tokenizer.get_lang_id(target), num_beams=4,
                                     max_new_tokens=120, no_repeat_ngram_size=3)
            for i, text in zip(part, tokenizer.batch_decode(ids, skip_special_tokens=True)):
                out[i] = text.strip()
    return out
