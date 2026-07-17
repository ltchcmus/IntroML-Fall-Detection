from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Callable

import numpy as np

from fall_detection_ai.core.errors import AppError
from fall_detection_ai.domain.models import PoseTrack, SkeletonObservation
from fall_detection_ai.schemas import StreamResetReason
from fall_detection_ai.tracking.bytetrack_adapter import PersonTracker, TrackerFactory


@dataclass
class RollingSkeletonTrack:
    track_id: int
    observations: deque[SkeletonObservation] = field(default_factory=deque)
    last_observed_seconds: float = 0.0

    def append(self, observation: SkeletonObservation) -> None:
        self.observations.append(observation)
        if observation.observed:
            self.last_observed_seconds = observation.timestamp_seconds

    def prune(self, cutoff_seconds: float, max_frames: int) -> None:
        while self.observations and self.observations[0].timestamp_seconds < cutoff_seconds:
            self.observations.popleft()
        while len(self.observations) > max_frames:
            self.observations.popleft()

    def to_pose_track(self) -> PoseTrack | None:
        if not self.observations or not any(item.observed for item in self.observations):
            return None
        values = list(self.observations)
        return PoseTrack(
            track_id=self.track_id,
            source_frame_indices=np.asarray([item.frame_index for item in values], dtype=np.int32),
            timestamps_seconds=np.asarray(
                [item.timestamp_seconds for item in values], dtype=np.float32
            ),
            xy=np.stack([item.xy for item in values]).astype(np.float32),
            confidence=np.stack([item.confidence for item in values]).astype(np.float32),
            observed=np.asarray([item.observed for item in values], dtype=bool),
        )


@dataclass
class StreamState:
    camera_id: str
    stream_id: str
    tracker: PersonTracker
    last_activity_monotonic: float
    tracks: dict[int, RollingSkeletonTrack] = field(default_factory=dict)
    last_sequence_number: int | None = None
    last_segment_end_seconds: float | None = None
    next_sample_timestamp: float | None = None
    next_frame_index: int = 0
    busy: bool = False


@dataclass(frozen=True)
class StreamLease:
    state: StreamState
    reset_reason: StreamResetReason | None


class StreamStateRegistry:
    """Own bounded stream states and provide fail-fast, per-camera leases."""

    def __init__(
        self,
        tracker_factory: TrackerFactory,
        *,
        state_ttl_seconds: float,
        gap_reset_seconds: float,
        timestamp_tolerance_seconds: float,
        max_active_states: int,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._tracker_factory = tracker_factory
        self._state_ttl_seconds = state_ttl_seconds
        self._gap_reset_seconds = gap_reset_seconds
        self._timestamp_tolerance_seconds = timestamp_tolerance_seconds
        self._max_active_states = max_active_states
        self._clock = clock
        self._states: dict[str, StreamState] = {}
        self._lock = Lock()

    def acquire(
        self,
        *,
        camera_id: str,
        stream_id: str,
        sequence_number: int,
        segment_start_seconds: float,
    ) -> StreamLease:
        now = self._clock()
        with self._lock:
            self._cleanup_locked(now)
            current = self._states.get(camera_id)
            if current is not None and current.busy:
                raise AppError(
                    "STREAM_BUSY",
                    f"Camera {camera_id} is already processing another segment.",
                    409,
                )

            reset_reason: StreamResetReason | None = None
            if current is None:
                self._ensure_capacity()
                current = self._new_state(camera_id, stream_id, now)
                self._states[camera_id] = current
                reset_reason = "new_stream"
            elif current.stream_id != stream_id:
                current = self._new_state(camera_id, stream_id, now)
                self._states[camera_id] = current
                reset_reason = "stream_changed"
            else:
                reset_reason, current = self._validate_existing(
                    current,
                    sequence_number=sequence_number,
                    segment_start_seconds=segment_start_seconds,
                    now=now,
                )

            current.busy = True
            current.last_activity_monotonic = now
            return StreamLease(current, reset_reason)

    def commit(
        self,
        lease: StreamLease,
        *,
        sequence_number: int,
        segment_end_seconds: float,
    ) -> None:
        with self._lock:
            if self._states.get(lease.state.camera_id) is not lease.state:
                return
            lease.state.last_sequence_number = sequence_number
            lease.state.last_segment_end_seconds = segment_end_seconds
            lease.state.last_activity_monotonic = self._clock()
            lease.state.busy = False

    def abort(self, lease: StreamLease) -> None:
        with self._lock:
            if self._states.get(lease.state.camera_id) is lease.state:
                del self._states[lease.state.camera_id]

    def cleanup_expired(self) -> int:
        with self._lock:
            return self._cleanup_locked(self._clock())

    @property
    def active_state_count(self) -> int:
        with self._lock:
            return len(self._states)

    def _validate_existing(
        self,
        state: StreamState,
        *,
        sequence_number: int,
        segment_start_seconds: float,
        now: float,
    ) -> tuple[StreamResetReason | None, StreamState]:
        last_sequence = state.last_sequence_number
        last_end = state.last_segment_end_seconds
        if last_sequence is None or last_end is None:
            return None, state

        if sequence_number <= last_sequence:
            raise AppError(
                "DUPLICATE_OR_OLD_SEGMENT",
                f"Sequence {sequence_number} was already processed or is older than {last_sequence}.",
                409,
            )
        if segment_start_seconds < last_end - self._timestamp_tolerance_seconds:
            raise AppError(
                "SEGMENT_TIMESTAMP_REWIND",
                "Segment timestamp overlaps or moves behind the committed stream timeline.",
                409,
            )

        gap_seconds = max(0.0, segment_start_seconds - last_end)
        if gap_seconds > self._gap_reset_seconds:
            replacement = self._new_state(state.camera_id, state.stream_id, now)
            self._states[state.camera_id] = replacement
            return "gap_exceeded", replacement

        expected = last_sequence + 1
        if sequence_number != expected:
            raise AppError(
                "OUT_OF_ORDER_SEGMENT",
                f"Expected sequence {expected}, received {sequence_number}.",
                409,
            )
        return None, state

    def _new_state(self, camera_id: str, stream_id: str, now: float) -> StreamState:
        return StreamState(
            camera_id=camera_id,
            stream_id=stream_id,
            tracker=self._tracker_factory(),
            last_activity_monotonic=now,
        )

    def _ensure_capacity(self) -> None:
        if len(self._states) >= self._max_active_states:
            raise AppError(
                "STREAM_CAPACITY_EXCEEDED",
                "The stream-state capacity is full; retry after inactive states expire.",
                503,
            )

    def _cleanup_locked(self, now: float) -> int:
        expired = [
            camera_id
            for camera_id, state in self._states.items()
            if not state.busy and now - state.last_activity_monotonic > self._state_ttl_seconds
        ]
        for camera_id in expired:
            del self._states[camera_id]
        return len(expired)
