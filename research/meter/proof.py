"""Authenticate the final reconstructed state and the number of payload bytes read."""

import hmac
import json
import uuid


def signature(key, job, src, dst, size, sha):
    if (
        len(key) != 32
        or str(uuid.UUID(job)) != job
        or src == dst
        or type(size) is not int
        or not 0 < size <= 64 << 30
        or len(sha) != 64
        or bytes.fromhex(sha).hex() != sha
    ):
        raise ValueError("Invalid receipt")
    payload = json.dumps(
        ["pcc-move-v1", job, src, dst, size, sha], separators=(",", ":")
    ).encode()
    return hmac.digest(key, payload, "sha256").hex()


def verified(key, job, src, dst, size, sha, proof):
    return (
        isinstance(proof, str)
        and proof.isascii()
        and hmac.compare_digest(signature(key, job, src, dst, size, sha), proof)
    )
