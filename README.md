# Autocallable — Monte Carlo Lab (Python / Dash)

A Python/Dash port of the browser-based Athena/Phoenix autocallable simulator.

## Running

```bash
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:8050>.

## Project structure

Split into two files, keeping a clean separation of concerns:

- **`autocallable_engine.py`** — pure numpy, no Dash. The `mulberry32` RNG and
  Box–Muller normals are a vectorised exact replica of the JS original (verified
  bit-for-bit against a scalar reference), so a given seed reproduces the same
  paths. Exposes:
  - `simulate(P)` — paths + payoff + sample-path capture
  - `compute_greeks(P)` — bump-and-revalue with common random numbers across a spot grid
- **`app.py`** — the Dash UI in the dark / IBM Plex Mono aesthetic: control
  sidebar, summary cards, and tabs for sample paths, outcome distribution,
  terminal distribution, P&L, and Greeks, plus a CSV export.
- **`requirements.txt`** — `dash`, `plotly`, `numpy`.

## Faithfully ported

- SVI jump-wings → raw SVI → Dupire local-vol surface
- GBM and local-vol diffusion
- Step-down autocall and coupon barriers
- Coupon memory (Phoenix)
- Down-in put (European / American-continuous) and leveraged put
- Risk-neutral drift μ = r − q
- Flat-rate discounting
- Bump-and-revalue Greeks

Sanity-checked against the defaults: ~93% autocall, mean PV ≈ 100.6,
ATM delta ≈ 0, negative vega — all consistent.

## Deliberately trimmed

These can be added back on request:

- The canvas path **animation** and the interactive **vol-explorer / LCARS
  theme** are not ported (Dash uses Plotly figures rather than frame-by-frame
  canvas).
- The engine carries a **quanto** drift hook but it is off and unwired in the UI.
- The **funding-leg PV** and the **bisection IRR** are left out of the engine —
  the cards use an effective annualised yield instead.

## Performance

- ~1 s per 5,000 × 1,260 simulation run
- ~6 s for the Greeks grid

## Open item

Wiring the funding leg and a proper per-path (bisection) IRR back into the engine
would fully match the original's cashflow-PV treatment.
