from concurrent.futures import ThreadPoolExecutor

import pytest

from fall_detection_ai.core.errors import AppError
from fall_detection_ai.services.stream_state_service import StreamStateRegistry


class FakeTracker:
    def update(self, detections, _frame):
        return [(1, detection) for detection in detections]

    def advance_empty(self, _frames: int) -> None:
        pass

    def reset(self) -> None:
        pass


class Clock:
    value = 0.0

    def __call__(self) -> float:
        return self.value


def _registry(clock: Clock | None = None) -> StreamStateRegistry:
    return StreamStateRegistry(
        FakeTracker,
        state_ttl_seconds=10.0,
        gap_reset_seconds=3.0,
        timestamp_tolerance_seconds=0.05,
        max_active_states=4,
        clock=clock or Clock(),
    )


def _commit(registry: StreamStateRegistry, lease, sequence: int, end: float) -> None:
    registry.commit(lease, sequence_number=sequence, segment_end_seconds=end)


def test_consecutive_segments_reuse_stream_state() -> None:
    registry = _registry()
    first = registry.acquire(
        camera_id="cam-1", stream_id="stream-a", sequence_number=10, segment_start_seconds=0
    )
    _commit(registry, first, 10, 2.0)
    second = registry.acquire(
        camera_id="cam-1", stream_id="stream-a", sequence_number=11, segment_start_seconds=2.0
    )

    assert first.state is second.state
    assert second.reset_reason is None


@pytest.mark.parametrize(
    ("sequence", "start", "code"),
    [
        (4, 2.0, "DUPLICATE_OR_OLD_SEGMENT"),
        (7, 2.0, "OUT_OF_ORDER_SEGMENT"),
        (6, 1.0, "SEGMENT_TIMESTAMP_REWIND"),
    ],
)
def test_invalid_segment_order_is_rejected(sequence: int, start: float, code: str) -> None:
    registry = _registry()
    first = registry.acquire(
        camera_id="cam-1", stream_id="stream-a", sequence_number=5, segment_start_seconds=0
    )
    _commit(registry, first, 5, 2.0)

    with pytest.raises(AppError) as error:
        registry.acquire(
            camera_id="cam-1",
            stream_id="stream-a",
            sequence_number=sequence,
            segment_start_seconds=start,
        )

    assert error.value.code == code


def test_large_gap_and_new_stream_reset_state() -> None:
    registry = _registry()
    first = registry.acquire(
        camera_id="cam-1", stream_id="stream-a", sequence_number=0, segment_start_seconds=0
    )
    _commit(registry, first, 0, 2.0)
    after_gap = registry.acquire(
        camera_id="cam-1", stream_id="stream-a", sequence_number=8, segment_start_seconds=6.0
    )
    assert after_gap.state is not first.state
    assert after_gap.reset_reason == "gap_exceeded"
    _commit(registry, after_gap, 8, 8.0)

    restarted = registry.acquire(
        camera_id="cam-1", stream_id="stream-b", sequence_number=0, segment_start_seconds=0
    )
    assert restarted.state is not after_gap.state
    assert restarted.reset_reason == "stream_changed"


def test_busy_camera_fails_fast_while_other_camera_is_independent() -> None:
    registry = _registry()

    def acquire(camera_id: str):
        try:
            return registry.acquire(
                camera_id=camera_id,
                stream_id="stream",
                sequence_number=0,
                segment_start_seconds=0,
            )
        except AppError as error:
            return error.code

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(acquire, ["cam-1", "cam-1", "cam-2"]))

    assert sum(result == "STREAM_BUSY" for result in results if isinstance(result, str)) == 1
    leases = [result for result in results if not isinstance(result, str)]
    assert {lease.state.camera_id for lease in leases} == {"cam-1", "cam-2"}


def test_ttl_cleanup_removes_only_inactive_state() -> None:
    clock = Clock()
    registry = _registry(clock)
    lease = registry.acquire(
        camera_id="cam-1", stream_id="stream", sequence_number=0, segment_start_seconds=0
    )
    _commit(registry, lease, 0, 2.0)
    clock.value = 11.0

    assert registry.cleanup_expired() == 1
    assert registry.active_state_count == 0
