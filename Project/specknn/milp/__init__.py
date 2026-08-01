"""MILP-based automated differential search for SPECK32/64.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.
"""

from .speck_model import (
    build_speck_milp,
    search_fixed,
    search_free,
    extract_path,
    print_path,
    WORD_BITS,
)
from .ddt import (
    compute_addition_xdp_exact,
    compute_path_log2_probability,
)
from .verify import verify_differential, verify_path
