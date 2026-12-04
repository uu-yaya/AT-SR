def residual_state(observed, missing, recovered_indices):
    remaining = missing.copy()
    remaining[recovered_indices] = False
    return observed | (missing & ~remaining), remaining
