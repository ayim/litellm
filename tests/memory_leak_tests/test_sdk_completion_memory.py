"""
Memray-based memory leak test for LiteLLM SDK completion functionality.

This module tests the core completion API to detect memory leaks using a fake LLM endpoint.
Uses Memray's Python API for programmatic memory tracking and analysis.
"""

import sys
import os
import tracemalloc

import pytest

# Add parent directory to path
sys.path.insert(0, os.path.abspath("../.."))

import litellm

from .constants import FAKE_LLM_ENDPOINT
from .memory_test_helpers import (
    run_warmup_phase,
    run_measurement_phase,
    calculate_rolling_average,
    analyze_memory_growth,
    detect_memory_leak,
    print_test_header,
    print_analysis_header,
    print_growth_metrics,
    print_memory_samples,
    _clean_litellm_state,
    verify_module_id_consistency,
    get_completion_kwargs,
    get_memory_test_config
)


@pytest.fixture
def clean_litellm():
    """
    Fixture that provides a clean litellm instance for testing.
    
    This fixture ensures that the same litellm module instance is used throughout
    the test by explicitly cleaning and returning it. This makes dependencies clear
    and prevents potential issues with multiple module instances.
    
    Returns:
        The litellm module with cleaned state
    """
    print("\n[FIXTURE RUNNING] clean_litellm starting...", flush=True)
    
    # Store the module ID for verification
    litellm_id = id(litellm)
    print(f"[FIXTURE] litellm module ID: {litellm_id}", flush=True)
    
    # Clean the litellm instance before test
    _clean_litellm_state(litellm)
    
    # Verify ID hasn't changed after cleaning
    assert id(litellm) == litellm_id, "litellm module ID changed after cleaning!"
    
    print("[FIXTURE] Setup complete, running test...", flush=True)
    yield litellm
    print("[FIXTURE] Test done, running teardown...", flush=True)
    
    # Verify ID is still the same at teardown
    assert id(litellm) == litellm_id, "litellm module ID changed during test execution!"
    
    # Cleanup after test
    _clean_litellm_state(litellm)


def test_completion_memory_leak_with_growth_detection(clean_litellm):
    """
    Ultra-stable memory leak test using tracemalloc.
    
    Goals:
    - Detect unbounded memory growth across repeated requests.
    - Filter out normal allocator noise and cache warm-up.
    - Fail only when memory truly grows over time.
    
    Technique:
    - Uses tracemalloc for deterministic Python-level memory tracking.
    - Double garbage collection ensures freed objects are fully released.
    - Warm-up phase excluded from growth analysis.
    - Rolling average smoothing suppresses transient allocator noise.
    
    Args:
        clean_litellm: The litellm module instance with cleaned state (from fixture)
    """
    # Verify we're using the same litellm instance from the fixture
    initial_id = id(clean_litellm)
    print(f"\n[TEST] Received clean_litellm with ID: {initial_id}", flush=True)
    verify_module_id_consistency(litellm, initial_id, "at test start")
    
    # Get standardized test configuration (all values from constants.py)
    config = get_memory_test_config()

    print_test_header()
    
    tracemalloc.start()

    try:
        # --- Warm-up Phase ---
        run_warmup_phase(
            batch_size=config['batch_size'],
            warmup_batches=config['warmup_batches'],
            completion_func=clean_litellm.completion,
            completion_kwargs=get_completion_kwargs(api_base=FAKE_LLM_ENDPOINT)
        )
        
        # Verify ID hasn't changed after warmup
        verify_module_id_consistency(clean_litellm, initial_id, "after warmup")

        # --- Measurement Phase ---
        memory_samples = run_measurement_phase(
            batch_size=config['batch_size'],
            num_batches=config['num_batches'],
            completion_func=clean_litellm.completion,
            completion_kwargs=get_completion_kwargs(api_base=FAKE_LLM_ENDPOINT),
            tracemalloc_module=tracemalloc,
            litellm_module=clean_litellm
        )
        
        # Verify ID hasn't changed after measurement
        verify_module_id_consistency(clean_litellm, initial_id, "after measurement")

    finally:
        tracemalloc.stop()

    # --- Analysis Phase ---
    print_analysis_header()

    if len(memory_samples) < config['sample_window'] * 2:
        pytest.skip("Not enough samples for reliable growth analysis")

    # Calculate dynamic parameters based on sample_window
    rolling_avg = calculate_rolling_average(memory_samples, config['sample_window'])
    # Use 2x the sample_window for averaging (ensures we smooth over enough data)
    num_samples_for_avg = min(config['sample_window'] * 2, len(rolling_avg) // 3)
    # Use 3x the sample_window for tail analysis (detect continuous growth)
    tail_samples = min(config['sample_window'] * 3, len(memory_samples) // 2)
    
    growth_metrics = analyze_memory_growth(rolling_avg, num_samples_for_avg=num_samples_for_avg)
    
    print_growth_metrics(growth_metrics)

    # Detect memory leaks
    leak_detected, message = detect_memory_leak(
        growth_metrics=growth_metrics,
        memory_samples=memory_samples,
        max_growth_percent=config['max_growth_percent'],
        stabilization_tolerance_mb=config['stabilization_tolerance_mb'],
        tail_samples=tail_samples
    )

    if leak_detected:
        pytest.fail(message)
    
    print(message)
    print_memory_samples(memory_samples, num_samples=10)
    
    # Final verification that ID remained consistent throughout
    verify_module_id_consistency(clean_litellm, initial_id, "at test end")
    print(f"\n[TEST] ✓ Module ID remained consistent throughout: {initial_id}", flush=True)
