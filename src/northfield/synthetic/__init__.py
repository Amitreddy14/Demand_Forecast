"""Synthetic promotion and stock layers on top of real M5 sales (approved by mentor, 14 Dec 2026).

Rules for everything in this package:
- Real M5 values are never overwritten; synthetic values live in their own columns.
- Every run is seeded and reproducible.
- Noise and recording errors are added on purpose so the data is not cleaner than real retail data.
"""
