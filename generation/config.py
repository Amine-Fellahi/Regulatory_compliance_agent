"""Single source of configuration for the generation layer (stage 1).

Nothing here touches the network. Prices are a CACHED snapshot, re-check live before trusting cost numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = Path(__file__).resolve().parent

# (input $/1M, output $/1M, cache-read input $/1M).  cached 2026-11-03, re-check live.
PRICE_TABLE_SOURCE = "cached 2026-11-03, re-check live"
PRICES_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),   # cache-read value is an assumption (10% of input)
}


@dataclass
class GenConfig:
    # --- model ---
    model: str = "claude-sonnet-5-5"          # Haiku comparison is stage 4
    effort: str = "medium"                    # output_config.effort
    max_tokens: int = 4000
    server_side_fallbacks: bool = False       # OFF; response.model is logged per call

    # --- retrieval ---
    mode: str = "hybrid"
    include_amending: bool = False
    top_k: int = 5
    date_pass_top_k: int = 2                  # EmpCo date second pass (include_amending=True)
    date_pass_label: str = "EmpCo, amending"

    # --- context ---
    context_token_budget: int = 8000          # chars/4 estimate
    chars_per_token: int = 4

    # --- gate: UNCALIBRATED placeholders on top1_dense_cosine (see README). Below floor -> refuse, no LLM call.
    gate_floor: dict = field(default_factory=lambda: {"EN": 0.45, "FR": 0.45})  # UNCALIBRATED
    gate_floor_calibrated: bool = False

    # --- spending: no default budget on purpose. Live runs must pass one explicitly. ---
    budget_usd: float | None = None
    typical_output_tokens: int = 800          # only for dry-run cost estimate

    # --- paths ---
    system_prompt_path: Path = GEN_DIR / "prompts" / "system_v1.md"
    chunks_dir: Path = ROOT / "data" / "chunks"
    cache_dir: Path = GEN_DIR / "cache"       # git-ignore (see README)
    runs_dir: Path = ROOT / "evaluation" / "runs"   # answer runs: answers_<UTC>_*.jsonl; summaries committed later
    use_cache: bool = True

    # --- local-model profile (small context window); see apply_local_profile ---
    local_profile: bool = False
    LOCAL_TOP_K = 3
    LOCAL_CONTEXT_TOKEN_BUDGET = 3500

    def apply_local_profile(self) -> None:
        """For small local models: top_k 3 and a ~3500-token context budget. Reports must say when this was used."""
        self.local_profile = True
        self.top_k = self.LOCAL_TOP_K
        self.context_token_budget = self.LOCAL_CONTEXT_TOKEN_BUDGET

    def prices(self) -> tuple[float, float, float]:
        if self.model not in PRICES_PER_MTOK:
            raise KeyError(f"no price for model {self.model!r}; add it to PRICES_PER_MTOK")
        return PRICES_PER_MTOK[self.model]

    def cost_usd(self, usage: dict | None) -> float:
        """usage: input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens."""
        if not usage:
            return 0.0
        pin, pout, pcache = self.prices()
        inp = usage.get("input_tokens", 0) or 0
        out = usage.get("output_tokens", 0) or 0
        cr = usage.get("cache_read_input_tokens", 0) or 0
        cw = usage.get("cache_creation_input_tokens", 0) or 0
        return (inp * pin + cw * pin * 1.25 + cr * pcache + out * pout) / 1e6

    def estimate(self, system_chars: int, user_chars: int) -> dict:
        """Dry-run estimate: chars/4 input tokens; output given as typical and as max_tokens upper bound."""
        pin, pout, _ = self.prices()
        tin = (system_chars + user_chars) // self.chars_per_token
        return {
            "input_tokens_est": tin,
            "cost_input_usd": tin * pin / 1e6,
            "cost_total_typical_usd": (tin * pin + self.typical_output_tokens * pout) / 1e6,
            "cost_total_upper_usd": (tin * pin + self.max_tokens * pout) / 1e6,
            "price_source": PRICE_TABLE_SOURCE,
        }
