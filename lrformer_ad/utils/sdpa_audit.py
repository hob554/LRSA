from __future__ import annotations

import torch
from torch.profiler import ProfilerActivity, profile


FUSED_KERNEL_PATTERNS = {
    "flash": "flash_attention",
    "efficient": "efficient_attention",
    "cudnn": "cudnn_attention",
}
MATH_KERNEL_PATTERNS = ("attention_math", "_safe_softmax")


def audit_sdpa_cuda_kernel(
    forward,
    image: torch.Tensor,
    *,
    expected_attention_calls: int,
    expected_backend: str | None = None,
) -> dict:
    if image.device.type != "cuda":
        raise ValueError("SDPA kernel audit requires a CUDA input.")
    if expected_attention_calls <= 0:
        raise ValueError("expected_attention_calls must be positive.")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        with torch.inference_mode():
            output = forward(image)
    torch.cuda.synchronize(image.device)
    output_shape = list(output.shape)
    del output

    events = [
        {"key": event.key, "count": int(event.count)}
        for event in profiler.key_averages()
        if "scaled_dot_product" in event.key.lower() or "safe_softmax" in event.key.lower()
    ]
    fused_counts = {
        backend: sum(
            event["count"]
            for event in events
            if pattern in event["key"].lower()
        )
        for backend, pattern in FUSED_KERNEL_PATTERNS.items()
    }
    math_count = sum(
        event["count"]
        for event in events
        if any(pattern in event["key"].lower() for pattern in MATH_KERNEL_PATTERNS)
    )
    active_fused = [backend for backend, count in fused_counts.items() if count > 0]
    resolved_backend = active_fused[0] if len(active_fused) == 1 else None
    checks = {
        "exactly_one_fused_backend": len(active_fused) == 1,
        "fused_call_count_matches": (
            resolved_backend is not None
            and fused_counts[resolved_backend] == expected_attention_calls
        ),
        "no_math_fallback": math_count == 0,
        "expected_backend_matches": (
            expected_backend is None or resolved_backend == expected_backend
        ),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "expected_attention_calls": expected_attention_calls,
        "expected_backend": expected_backend,
        "resolved_backend": resolved_backend,
        "fused_call_counts": fused_counts,
        "math_fallback_count": math_count,
        "operator_events": events,
        "output_shape": output_shape,
        "checks": checks,
    }
