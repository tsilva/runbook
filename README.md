<p align="center">
  <img src="https://raw.githubusercontent.com/tsilva/runbook/main/logo.png" alt="Runbook logo" width="280" />
  <br />
  <!-- repo-tagline:start -->
  <strong>📓 Execute notebooks on remote Modal compute 📓</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/runbook/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/runbook/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://github.com/tsilva/runbook/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-%E2%89%A53.11-blue" alt="Python 3.11 or newer" /></a>
  <a href="https://github.com/tsilva/runbook/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

Runbook executes a Jupyter notebook on Modal and saves the result locally.
It accepts `.ipynb` files and Jupytext percent-format Python notebooks.
It streams outputs to `.running.ipynb` and writes `.finished.ipynb` when the
run ends.

## Quickstart

With Python 3.11 or newer and uv, install from the checkout:

```bash
uv tool install . --editable
runbook --help
```

Use `runbook-plan input.ipynb` to write a requirements plan without running
notebook code. Once Modal is configured and the companion requirements file
is ready, run:

```bash
runbook input.ipynb --output runs/output.ipynb
```

See the [notebook execution guide](https://github.com/tsilva/runbook/blob/main/docs/guide.md)
for requirements, GPU options, local outputs, and remote execution settings.

## License

[MIT License](https://github.com/tsilva/runbook/blob/main/LICENSE).
