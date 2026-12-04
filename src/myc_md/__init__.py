"""Isolated compatibility implementation for the MYC LCP calculation."""

from .lcp import ca_indices_from_universe, calculate_lcp_frame, check_lcp_cache

__all__ = ["ca_indices_from_universe", "calculate_lcp_frame", "check_lcp_cache"]
