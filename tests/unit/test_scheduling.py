from mindtrace.experiments.scheduling import choose_capacity

GIB = 1024**3


def test_capacity_respects_model_memory_context_cpu_and_hard_cap() -> None:
    assert choose_capacity(2 * GIB, 2048, memory=32 * GIB, cpu_count=16, maximum=20).slots == 5
    assert choose_capacity(2 * GIB, 2048, memory=32 * GIB, cpu_count=4).slots == 2
    assert choose_capacity(8 * GIB, 2048, memory=8 * GIB, cpu_count=16).slots == 1
    assert choose_capacity(2 * GIB, 65536, memory=16 * GIB, cpu_count=16).slots == 1
    assert choose_capacity(2 * GIB, 2048, memory=None, cpu_count=16).slots == 1
    assert choose_capacity(2 * GIB, 2048, memory=32 * GIB, cpu_count=16, load=40).slots == 1
    assert (
        choose_capacity(
            6 * GIB, 2048, memory=32 * GIB, gpu_requested=True, gpu_memory=8 * GIB, cpu_count=16
        ).slots
        == 1
    )
