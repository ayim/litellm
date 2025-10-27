"""
Memray-based memory leak test for LiteLLM Router completion functionality.

This module tests the Router API to detect memory leaks using a fake LLM endpoint.
Uses Memray's Python API for programmatic memory tracking and analysis.
"""

import sys
import os
import tracemalloc

import pytest

# Add parent directory to path
sys.path.insert(0, os.path.abspath("../.."))

from litellm import Router

from .constants import FAKE_LLM_ENDPOINT, DEFAULT_ROUTER_TIMEOUT, DEFAULT_ROUTER_NUM_RETRIES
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
    verify_module_id_consistency,
    get_router_completion_kwargs,
    get_memory_test_config
)


def _clean_router_state(router):
    """
    Helper to clean router state between requests.
    
    Args:
        router: Router instance to clean
    """
   
@pytest.fixture
def clean_router():
    """
    Fixture that provides a clean Router instance for testing.
    
    This fixture creates a Router with a model pointing to a fake LLM endpoint,
    ensuring clean state before and after the test.
    
    Returns:
        A Router instance with cleaned state
    """
    print("\n[FIXTURE RUNNING] clean_router starting...", flush=True)
    
    # Import constants for router configuration
    from .constants import TEST_API_KEY, DEFAULT_SDK_MODEL
    
    # Create router with model pointing to fake endpoint
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": DEFAULT_SDK_MODEL,
                    "api_base": FAKE_LLM_ENDPOINT,
                    "api_key": TEST_API_KEY,
                },
            }
        ],
        num_retries=DEFAULT_ROUTER_NUM_RETRIES,  # Disable retries for cleaner testing
        timeout=DEFAULT_ROUTER_TIMEOUT,
    )
    
    # Store the instance ID for verification
    router_id = id(router)
    print(f"[FIXTURE] Router instance ID: {router_id}", flush=True)
    
    # Clean the router instance before test
    _clean_router_state(router)
    
    # Verify ID hasn't changed after cleaning
    assert id(router) == router_id, "Router instance ID changed after cleaning!"
    
    print("[FIXTURE] Setup complete, running test...", flush=True)
    yield router
    print("[FIXTURE] Test done, running teardown...", flush=True)
    
    # Verify ID is still the same at teardown
    assert id(router) == router_id, "Router instance ID changed during test execution!"
    
    # Cleanup after test
    _clean_router_state(router)


def test_router_completion_memory_leak_with_growth_detection(clean_router):
    """
    Ultra-stable memory leak test for Router using tracemalloc.
    
    Goals:
    - Detect unbounded memory growth across repeated Router requests.
    - Filter out normal allocator noise and cache warm-up.
    - Fail only when memory truly grows over time.
    
    Technique:
    - Uses tracemalloc for deterministic Python-level memory tracking.
    - Double garbage collection ensures freed objects are fully released.
    - Warm-up phase excluded from growth analysis.
    - Rolling average smoothing suppresses transient allocator noise.
    
    Args:
        clean_router: The Router instance with cleaned state (from fixture)
    """
    # Verify we're using the same router instance from the fixture
    initial_id = id(clean_router)
    print(f"\n[TEST] Received clean_router with ID: {initial_id}", flush=True)
    
    # Get standardized test configuration (all values from constants.py)
    config = get_memory_test_config()

    print_test_header(title="Router Memory Leak Detection Test (Stable Mode)")
    
    tracemalloc.start()

    try:
        # --- Warm-up Phase ---
        run_warmup_phase(
            batch_size=config['batch_size'],
            warmup_batches=config['warmup_batches'],
            completion_func=clean_router.completion,
            completion_kwargs=get_router_completion_kwargs()
        )
        
        # Verify ID hasn't changed after warmup
        verify_module_id_consistency(clean_router, initial_id, "after warmup")

        # --- Measurement Phase ---
        # Note: We don't pass litellm_module since we're using Router, not SDK
        # Instead, we'll clean router state in the measurement phase callback if needed
        memory_samples = run_measurement_phase(
            batch_size=config['batch_size'],
            num_batches=config['num_batches'],
            completion_func=clean_router.completion,
            completion_kwargs=get_router_completion_kwargs(),
            tracemalloc_module=tracemalloc,
            litellm_module=None  # Router handles its own state
        )
        
        # Verify ID hasn't changed after measurement
        verify_module_id_consistency(clean_router, initial_id, "after measurement")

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
    verify_module_id_consistency(clean_router, initial_id, "at test end")
    print(f"\n[TEST] ✓ Router instance ID remained consistent throughout: {initial_id}", flush=True)

