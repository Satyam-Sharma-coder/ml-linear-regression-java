# Design Notes – ML Java Library

This document records the architectural decisions, design rationale, and
low-level design considerations of the ML Java Library.

The notes will evolve as the library grows.

---

## Current Status

- Initial architecture finalized
- Core Linear Regression pipeline implemented
- Dataset immutability and validation completed
- Gradient Descent optimization implemented
- Metrics (MSE, RMSE, R²) implemented
- End-to-end demo verified

---

## Design Philosophy

- Separation of concerns
- Immutability where possible
- Optimizer-agnostic model design
- Testability and reproducibility

---

## TODO

- Document mathematical derivations
- Add multivariate regression discussion
- Extend optimizer strategies
