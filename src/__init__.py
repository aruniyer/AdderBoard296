"""
Take the 311 parameter rezabyt architecture and modify with
Chebyshev basis positional embedding + shift augmentation.

Replaces the 111-param low-rank positional embedding with a fixed Chebyshev
polynomial basis (precomputed) + learned coefficients (K * d_model params).
"""
