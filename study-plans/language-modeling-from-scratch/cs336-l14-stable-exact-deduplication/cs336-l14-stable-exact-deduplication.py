import hashlib
import unicodedata


def stable_exact_deduplication(
    documents: list,
    lowercase: bool = True,
    collapse_whitespace: bool = True,
    hash_bits: int = 64,
) -> dict:
    """
    Returns a dict: retained_ids (list of strings), removed_to_retained (dict of string IDs).
    """
    mask = (1 << hash_bits) - 1
    buckets: dict[int, dict[str, str]] = {}
    retained_ids: list[str] = []
    removed_to_retained: dict[str, str] = {}

    for doc in documents:
        doc_id = doc["id"]
        normalized = unicodedata.normalize("NFKC", doc["text"])

        if lowercase:
            normalized = normalized.casefold()

        if collapse_whitespace:
            normalized = " ".join(normalized.split())

        digest = hashlib.sha256(normalized.encode("utf-8")).digest()
        bucket_key = int.from_bytes(digest, "big") & mask

        bucket = buckets.setdefault(bucket_key, {})
        if normalized in bucket:
            removed_to_retained[doc_id] = bucket[normalized]
        else:
            bucket[normalized] = doc_id
            retained_ids.append(doc_id)

    return {
        "retained_ids": retained_ids,
        "removed_to_retained": removed_to_retained,
    }