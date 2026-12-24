import math
SECONDS_PER_YEAR = 365.25 * 60 * 60 * 24

def training_compute(n_params, n_tokens, ops_per_second):
    """{"flops": total training operations, "log10_flops": its log10, "years": wall-clock years at ops_per_second}."""
    flops = 6 * n_params * n_tokens
    log10_flops = math.log10(flops)
    years = flops / ops_per_second / SECONDS_PER_YEAR
    return {
        "flops": float(f"{flops:.4g}"),
        "log10_flops": round(log10_flops, 3),
        "years": float(f"{years:.4g}"),
    }
     
def tokens_in_budget(n_params, ops_per_second, years):
    """How many training tokens fit in `years` of compute at ops_per_second."""
    total_flops = ops_per_second * years * SECONDS_PER_YEAR
    tokens = total_flops / (6 * n_params)
    return float(f"{tokens:.4g}")
