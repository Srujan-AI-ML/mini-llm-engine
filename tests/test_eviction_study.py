# Cell 2: Deterministic unit tests verifying both positive (LFU wins) and negative (LRU wins) regimes
from mini_engine.eviction_study import run_trace_eviction_experiment


def test_lfu_beats_lru_on_hot_prefix_with_noise_scans():
    lru = run_trace_eviction_experiment("hot_plus_noise", "lru")
    lfu = run_trace_eviction_experiment("hot_plus_noise", "lfu")

    assert lfu.hit_rate_pct > lru.hit_rate_pct + 20.0, (
        f"Expected LFU to outperform LRU on hot+noise! LFU={lfu.hit_rate_pct}% vs LRU={lru.hit_rate_pct}%"
    )
    assert lfu.evictions > 0 and lru.evictions > 0


def test_lru_beats_lfu_on_workload_phase_shift_pollution():
    """Negative result for naive LFU: stale Phase-1 blocks with high counts pollute the cache."""
    lru = run_trace_eviction_experiment("phase_shift", "lru")
    lfu = run_trace_eviction_experiment("phase_shift", "lfu")

    assert lru.hit_rate_pct > lfu.hit_rate_pct + 25.0, (
        f"Expected LRU to outperform naive LFU on phase_shift! LRU={lru.hit_rate_pct}% vs LFU={lfu.hit_rate_pct}%"
    )
    assert lru.evictions < lfu.evictions
