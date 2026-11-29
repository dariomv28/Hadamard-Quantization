# Workspace Instructions

- Before planning or writing any code, read `PROJECT_CONTEXT.md` at the repository root to understand the project scope, mathematical background, coding style, and directory structure.
- Write natural, straightforward Python and PyTorch code. Avoid over-engineering, obscure syntax, deep class hierarchies, or unnecessary boilerplate.
- Automatically use GPU (`cuda`) for PyTorch model training, test-set evaluation, and large/batched matrix rotations; fall back cleanly to CPU when no GPU is available.
- Keep lightweight numerical checks (such as 64-dim Hadamard sanity tests) simple and runnable on CPU.
- Save generated plots to `results/figures/` and numeric comparison tables to `results/tables/`.
