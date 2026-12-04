import numpy as np


def gate(evidence, method, threshold=None, fallback="F2", no_virtual="F2"):
    """Return the accept mask and evidence actually used, including each fallback."""
    available = evidence["available"]
    source = np.full(len(available), "unavailable", dtype="U16")
    if method == "G0":
        source[available] = "all"
        return available.copy(), source
    if threshold is None or not np.isfinite(threshold):
        raise ValueError("A finite registered threshold is required")
    if method == "G1":
        source[available] = "score"
        return available & (evidence["score"] >= threshold), source
    if method not in ("G2", "G3") or fallback not in ("F1", "F2", "F3") or no_virtual not in ("F1", "F2"):
        raise ValueError("Unknown bone rule or fallback")
    measure = "ext" if method == "G2" else "abs"
    limb = evidence["limb_" + measure]
    valid = available & np.isfinite(limb)
    source[valid] = "limb"
    accepted = valid & (limb > threshold)
    remaining = available & ~valid
    if fallback == "F3":
        head = evidence["head_" + measure]
        virtual = remaining & np.isfinite(head)
        source[virtual] = "head_shoulders"
        accepted |= virtual & (head > threshold)
        remaining &= ~virtual
        fallback = no_virtual
    source[remaining] = fallback
    if fallback == "F1":
        accepted |= remaining
    return accepted, source
