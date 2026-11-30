# Credits and third-party material

| Source | License | Used for | How |
|---|---|---|---|
| [fja05680/sp500](https://github.com/fja05680/sp500), commit a2430f2 (2026-09-07) | MIT, © 2019-2020 Farrell J. Aultman | Historical S&P 500 membership | `qm/vendor/sp500_ticker_start_end.csv`, copied unmodified |
| [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) | MIT, © 2025 ShiYu | Candlestick forecasting model, used as a benchmark | Vendored at `qm/vendor/kronos/` (`model/kronos.py`, `model/module.py`, `LICENSE`) from commit `67b630e` (2026-04-13). Verbatim except one patch: `sys.path.append("../")` plus `from model.module import *` became `from .module import *`, so the package imports relatively. Pretrained weights are still fetched from Hugging Face at runtime. |
| [microsoft/RD-Agent](https://github.com/microsoft/RD-Agent) | MIT | Idea of an automated propose/test research loop | Concept only; no code copied |
| [OpenBB](https://github.com/OpenBB-finance/OpenBB) | Apache-2.0 | Optional data source | Optional dependency |
| [yfinance](https://github.com/ranaroussi/yfinance) | Apache-2.0 | Fallback data source | Optional dependency |
| TradingAgents, ai-hedge-fund (MIT / Apache-2.0) | — | Ideas for future paper-trading approval step and LLM veto | Concept only |

Not used for code, to keep this repo free of copyleft obligations: freqtrade (GPL-3.0)
and nautilus_trader (LGPL-3.0; may be used later as an installed library only).

The vendored Kronos copy is left byte-identical to upstream apart from that one import patch, including a `Series.dt.weekday` call that pandas 4 will remove; when that lands, re-vendor a newer upstream commit rather than editing the copy.

Our own forecaster (`qm/forecaster.py`) contains no third-party code and is trained here on our own data; it needs no downloaded weights.

Academic references for each factor are listed next to its definition in `qm/factor_lab.py`.
