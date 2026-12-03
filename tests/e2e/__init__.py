"""General Causal LM 48.5M End-to-End (E2E) Test Suite.

4-Tier Test Hierarchy:
- Tier 1: Happy-path isolated feature coverage across Tokenizer, Architecture, Data Packing, and Hybrid Optimizer.
- Tier 2: Boundary and corner cases across all four domains.
- Tier 3: Pairwise cross-feature interactions and invariants.
- Tier 4: Real-world application workflows and training step simulations.
"""
