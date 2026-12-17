# SPDX-License-Identifier: MIT
"""Coordinator -- state ownership and push/poll reconciliation.

Vacuum-state derivation lives in state.py; pure map post-processing in
map_render.py. This module owns the live state and the timing/race rules
around it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryError, ServiceValidationError
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.issue_registry import IssueSeverity
from homeassistant.helpers.update_coordinator import TimestampDataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from ._levels import levels_for
from ._model_profile import profile_for, repair_key_for_tier
from ._novel_values import NovelValueTracker
from ._outage import OutageTracker
from ._path import PathProjection, history_points
from ._repairs import RepairAction
from ._room_names import RoomNameWatcher
from ._types import DeviceProperties, RoomPreference
from .adapter import KarcherAdapter
from .const import (
    CLEANING_MODE_MOP,
    CLEANING_MODE_VACUUM,
    CLEANING_MODE_VACUUM_AND_MOP,
    DIRECTION_BACKWARD,
    DIRECTION_FORWARD,
    DIRECTION_LEFT,
    DIRECTION_RIGHT,
    POWER_MEDIUM,
    POWER_SILENT,
    POWER_STANDARD,
    POWER_TO_WIND,
    POWER_TURBO,
    WATER_LEVEL_VALUES,
)
from .exceptions import AuthError, PermanentError, ProtocolError, TransientError, ValidationError
from .state import VacuumState, derive_vacuum_state

if TYPE_CHECKING:
    from ._account_registry import Device

_LOGGER = logging.getLogger(__name__)

# Minimum ticks (polls) a room name must be stable before we accept it.
_ROOM_NAMES_CONFIRM_TICKS = 3
# Maximum seconds between map refreshes during a clean.
_MAP_REFRESH_TIMER_PERIOD = 10.0
# After how many consecutive poll failures we surface the outage.
_FAILURE_THRESHOLD = 2


class KarcherCoordinator(TimestampDataUpdateCoordinator[DeviceProperties]):
    """Coordinates push/poll data for one robot.

    Push: MQTT property/post and cur_path/post (real-time, event-driven).
    Poll: periodic prop.get round-trip (corrects push drift, handles restarts).

    The coordinator is the single source of truth for the integration's state.
    Entities read from coordinator.data; push updates call _handle_push which
    updates coordinator.data directly. Poll results are reconciled against
    the latest push.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        adapter: KarcherAdapter,
        device: Device,
        entry: ConfigEntry,
    ) -> None:
        super().__init__(
            hass,
            _LOGGER,
            name=f"karcher_{device.sn}",
            update_interval=timedelta(seconds=30),
            config_entry=entry,
        )
        self._adapter = adapter
        self._device = device
        self._entry = entry
        self._forces_map_upload = profile_for(device.product_id) is not None and profile_for(device.product_id).forces_map_upload
        self._merges_history_by_pose_id = profile_for(device.product_id) is not None and profile_for(device.product_id).merges_history_by_pose_id
        self.levels = levels_for(device.product_id)
        self._outage = OutageTracker(hass, entry, device.sn)
        self._push_tasks: set[asyncio.Task[None]] = set()
        self._map_refresh_lock = asyncio.Lock()
        self._map_refresh_interval = 10.0
        self._last_map_refresh_ts = 0.0
        self._room_retry_task: asyncio.Task[None] | None = None
        self._consecutive_failures = 0
        self._last_push_receipt_ts = 0.0
        self._current_map_id: str | None = None
        # Snapshot-derived like charger_px (not accumulated); the card draws the
        # icons on its canvas overlay. Carpet detections (OBJECT_TYPE_CARPET) are
        # excluded -- they duplicate the carpet area already drawn from grid bytes.
        self.object_px: list[dict[str, float]] | None = None
        # Per-room cleaned-cell area in m², keyed by room_id; recomputed only on
        # map refresh (depends solely on _room_id_grid), not on every path push.
        self.room_areas_m2: dict[int, float] = {}
        # Detects room renames from the map snapshot (see _check_room_names).
        # Reset on a map switch -- new segmentation is not a rename.
        self._room_names = RoomNameWatcher(_ROOM_NAMES_CONFIRM_TICKS)
        # UTC wall-clock time when the robot last transitioned to DOCKED.
        # None until the first observed dock transition in this session.
        self.last_clean_finished_at: datetime | None = None

    async def async_setup(self) -> None:
        self._apply_model_support_repair()
        # Subscribe before first poll so no push is missed between the two.
        await self._adapter.subscribe(self._device, self._handle_push, self._handle_path_push)
        try:
            self.rooms = await self._adapter.get_rooms(self._device)
        except Exception as exc:
            _LOGGER.warning("Initial room fetch failed (will retry on map change): %s", exc)
        try:
            await self.async_config_entry_first_refresh()
        except UpdateFailed as exc:
            if "prop.get reply not received within" in str(exc):
                _LOGGER.warning(
                    "Initial prop.get poll timed out (China MQTT broker); continuing -- push updates will populate data"
                )
            else:
                raise
        if self.data is not None:
            self._current_map_id = self.data.current_map_id
        await self._refresh_map()
        await self._fetch_preference(force=True)
        if not self._forces_map_upload:
            return
        self._map_timer_unsub = async_track_time_interval(
            self.hass,
            self._async_periodic_map_refresh,
            timedelta(seconds=_MAP_REFRESH_TIMER_PERIOD),
            name="karcher_map_refresh",
        )

    async def _async_periodic_map_refresh(self, _now: datetime) -> None:
        """Refresh the map during a clean when no push has done so within the pace."""
        if not self.last_update_success or self.vacuum_state not in (
            VacuumState.CLEANING,
            VacuumState.RETURNING,
        ):
            return
        if self._map_refresh_lock.locked():
            return
        now = self.hass.loop.time()
        if now - self._last_map_refresh_ts < self._map_refresh_interval:
            return
        self._last_map_refresh_ts = now
        await self._refresh_map()

    async def async_shutdown(self) -> None:
        if self._map_timer_unsub is not None:
            self._map_timer_unsub()
            self._map_timer_unsub = None
        for task in list(self._push_tasks):
            task.cancel()
        if self._push_tasks:
            await asyncio.gather(*self._push_tasks, return_exceptions=True)
        if self._room_retry_task is not None:
            self._room_retry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._room_retry_task
        await self._adapter.unsubscribe(self._device)
        # adapter.close() is NOT called here -- the adapter may be shared with
        # other coordinators; __init__.py manages its lifetime via refcounting.
        await super().async_shutdown()

    @staticmethod
    def _log_task_exception(task: asyncio.Task[None]) -> None:
        """Surface a detached task's failure at the moment it happens.

        Home Assistant's async_create_task attaches only a handle-dropping callback,
        so without this an exception in a detached task is never actively logged: it
        reaches asyncio's default handler as "Task exception was never retrieved"
        whenever the object is garbage-collected, decoupled from the event that
        caused it and stripped of any integration context. A cancelled task is not a
        failure -- async_shutdown cancels these deliberately.
        """
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            _LOGGER.error("Background task %s failed: %s", task.get_name(), exc, exc_info=exc)

    def _track_push_task(self, task: asyncio.Task[None]) -> None:
        """Track a detached task so unload can cancel it, and log if it fails.

        The set is what async_shutdown iterates; without it a task outlives the
        coordinator that spawned it. Both callbacks are needed -- discarding the
        handle is not the same as noticing it failed.
        """
        self._push_tasks.add(task)
        task.add_done_callback(self._push_tasks.discard)
        task.add_done_callback(self._log_task_exception)

    def _note_novel_properties(self, props: DeviceProperties) -> None:
        """Feed the poll/push telemetry to the novel-value tracker.

        Called from both paths because a value can arrive on either, and the
        tracker needs a unified stream to detect novel values correctly.
        """
        self._novel_values.feed(props)

    def _handle_push(self, props: DeviceProperties) -> None:
        """Handle incoming MQTT push: update state immediately.

        Called from adapter's dispatcher on the event loop. This is the fast
        path -- no I/O, just state reconciliation.
        """
        self._last_push_receipt_ts = self.hass.loop.time()
        props = self.levels.props_to_canonical(props)
        self._note_novel_properties(props)
        self.async_set_updated_data(self._reconcile_push_result(props))

    def _reconcile_push_result(self, props: DeviceProperties) -> DeviceProperties:
        # Pushes are authoritative for instantaneous state. Only map_id and
        # preference_type are polled separately because they change rarely
        # and pushes don't reliably carry them.
        if self.data is not None:
            # Preserve current_map_id from poll until a push with a real map_id arrives.
            if props.current_map_id is None and self.data.current_map_id is not None:
                props = props._replace(current_map_id=self.data.current_map_id)
            # Preserve custom_type from poll until a push with a real value arrives.
            if props.custom_type is None and self.data.custom_type is not None:
                props = props._replace(custom_type=self.data.custom_type)
        return props

    def _handle_path_push(self, points: list[tuple[float, float, float, int]], start_pose_id: int | None) -> None:
        """Handle incoming cur_path push: update path projection."""
        self._path_projection.add_points(points, start_pose_id)
        self.async_update_listeners()

    async def _fetch_with_reauth(self) -> DeviceProperties:
        """Fetch properties, handling token rejection with silent reauth."""
        try:
            return await self._adapter.fetch_properties(self._device)
        except TokenRejected:
            try:
                await self._adapter.silent_reauth()
            except AuthError as reauth_exc:
                raise ConfigEntryAuthFailed(str(reauth_exc)) from reauth_exc
            except TransientError as reauth_exc:
                raise UpdateFailed(str(reauth_exc)) from reauth_exc
        # Reauth succeeded -- retry the fetch once.
        try:
            return await self._adapter.fetch_properties(self._device)
        except AuthError as exc:
            raise ConfigEntryAuthFailed(str(exc)) from exc
        except (TransientError, ValidationError, ProtocolError) as exc:
            raise UpdateFailed(str(exc)) from exc

    async def _async_update_data(self) -> DeviceProperties:
        """DataUpdateCoordinator hook -- fetch from device or return cached data."""
        poll_started = self.hass.loop.time()
        try:
            props = await self._fetch_with_reauth()
        except AuthError as exc:
            raise ConfigEntryAuthFailed(str(exc)) from exc
        except PermanentError as exc:
            raise ConfigEntryError(str(exc)) from exc
        except ValidationError as exc:
            _LOGGER.debug("Missed poll update: %s", exc)
            if self.data is not None:
                return self.data
            raise UpdateFailed(str(exc)) from exc
        except ProtocolError as exc:
            # WARNING per the error taxonomy (ARCHITECTURE.md): structurally
            # valid but semantically unsupported payloads point at a firmware
            # or protocol change and should be visible without debug logging.
            _LOGGER.warning("Missed poll update (unsupported payload): %s", exc)
            if self.data is not None:
                return self.data
            raise UpdateFailed(str(exc)) from exc
        except TransientError as exc:
            self._consecutive_failures += 1
            if self._consecutive_failures < _FAILURE_THRESHOLD:
                _LOGGER.debug(
                    "Poll failure %d/%d (not yet surfaced): %s",
                    self._consecutive_failures,
                    _FAILURE_THRESHOLD,
                    exc,
                )
                if self.data is not None:
                    return self.data
            self._handle_outage_start(exc)
            raise UpdateFailed(str(exc)) from exc

        self._consecutive_failures = 0
        self._handle_outage_end()
        self._note_novel_properties(props)
        props = self.levels.props_to_canonical(props)
        return await self._reconcile_poll_result(props, poll_started)

    async def _reconcile_poll_result(
        self, props: DeviceProperties, poll_started: float
    ) -> DeviceProperties:
        # Push/poll reconciliation: pushes are delivered on the event loop and
        # are inherently ordered; only a poll can race them. If a push landed
        # while this poll's round-trip was in flight, the poll snapshot is
        # older than coordinator.data -- keep the push data instead.
        if self._last_push_receipt_ts > poll_started and self.data is not None:
            _LOGGER.debug("Poll result superseded by push received mid-flight; discarding")
            props = self.data

        # Map-id changes are normally detected from a push. MQTT is QoS 0, so a
        # lost push would otherwise strand _current_map_id (and the rooms and map
        # that hang off it) permanently -- the poll is the backstop.
        await self._maybe_refresh_rooms(props)

        if (
            not self.rooms
            and _is_real_map_id(props.current_map_id)
            and (self._room_retry_task is None or self._room_retry_task.done())
        ):
            self._room_retry_task = self.hass.async_create_task(
                self._retry_room_fetch(), name="karcher_room_retry"
            )
            self._room_retry_task.add_done_callback(self._log_task_exception)

        if derive_vacuum_state(props) in (VacuumState.CLEANING, VacuumState.PAUSED):
            self._last_map_refresh_ts = self.hass.loop.time()
            await self._refresh_map()
        else:
            await self._maybe_recover_map()

        await self._fetch_preference()

        return props

    def _map_missing_room_geometry(self) -> bool:
        """True when the robot reports rooms the cached snapshot cannot draw.

        After a relocalization the robot republishes its real map id before the
        map data itself has settled, so the refresh that id change triggers can
        store a room-less snapshot. get_rooms still returns the room list, so the
        two disagree: rooms exist, none of them has any cell. Nothing else
        contradicts this, so this is a reliable indicator.
        """
        if self.rooms is None:
            return False
        for room in self.rooms:
            if room.room_id not in self._room_id_grid:
                return True
        return False

    async def _maybe_refresh_rooms(self, props: DeviceProperties) -> None:
        """Refresh rooms if map_id changed or rooms unknown."""
        current_map_id = props.current_map_id
        if current_map_id is None or not _is_real_map_id(current_map_id):
            return
        if self._current_map_id != current_map_id:
            self._current_map_id = current_map_id
            self._room_names.reset()
            try:
                self.rooms = await self._adapter.get_rooms(self._device)
            except Exception as exc:
                _LOGGER.warning("Room fetch failed after map change: %s", exc)
                return
            _LOGGER.debug("Rooms refreshed for map_id %s: %d rooms", current_map_id, len(self.rooms))

    async def _retry_room_fetch(self) -> None:
        """Retry room fetch with backoff until successful."""
        for attempt in range(3):
            try:
                self.rooms = await self._adapter.get_rooms(self._device)
                if self.rooms:
                    _LOGGER.debug("Room fetch retry %d succeeded: %d rooms", attempt + 1, len(self.rooms))
                    return
            except Exception as exc:
                _LOGGER.debug("Room fetch retry %d failed: %s", attempt + 1, exc)
            await asyncio.sleep(2 ** attempt)
        _LOGGER.warning("Room fetch retries exhausted; rooms will be retried on next map change")

    async def _refresh_map(self) -> None:
        """Fetch and render the map; called on map_id change and periodically during clean."""
        async with self._map_refresh_lock:
            snap = await self._adapter.get_map_snapshot(self._device)
            if snap is None:
                return
            if self._map_missing_room_geometry():
                _LOGGER.debug("Map snapshot missing room geometry; deferring render")
                return
            if self.rooms is not None:
                # Merge room geometry into snapshot.
                room_id_grid = {}
                for room in self.rooms:
                    room_id_grid[room.room_id] = room.name
                snap = snap._replace(
                    room_id_grid=room_id_grid,
                    room_names={r.room_id: r.name for r in self.rooms},
                )
            if self._room_id_grid == snap.room_id_grid:
                _LOGGER.debug("Map unchanged; skipping render")
                return
            self._room_id_grid = snap.room_id_grid
            # Offload CPU-bound render to executor.
            rendered = await self.hass.async_add_executor_job(
                render_map, snap, self.levels, self._room_names, self._current_map_id
            )
            self._map_snapshot = rendered
            self._map_image_size = (snap.grid.width, snap.grid.height)
            self._map_legend = rendered.legend
            self.object_px = rendered.object_px
            self.room_areas_m2 = rendered.room_areas_m2
            self.async_update_listeners()
            _LOGGER.debug("Map rendered: %dx%d, %d rooms", snap.grid.width, snap.grid.height, len(self.rooms))

    async def _maybe_recover_map(self) -> None:
        """Attempt map recovery when robot is docked and map is stale."""
        if self._map_snapshot is None:
            return
        if derive_vacuum_state(self.data) != VacuumState.DOCKED:
            return
        # If we haven't refreshed the map in a while, force a refresh.
        if self.hass.loop.time() - self._last_map_refresh_ts > 3600:
            _LOGGER.debug("Map stale; forcing refresh")
            await self._refresh_map()

    async def _fetch_preference(self, force: bool = False) -> None:
        """Fetch room preferences from the robot."""
        if not force and self._current_map_id is None:
            return
        map_id = self._current_map_id
        if not _is_real_map_id(map_id):
            return
        try:
            pref = await self._adapter.get_preference(self._device, map_id)
        except Exception as exc:
            _LOGGER.debug("Preference fetch failed: %s", exc)
            return
        self._preference_on = bool(pref["prefer_on"])
        self._room_preferences = pref["rooms"]
        self.async_update_listeners()

    @property
    def vacuum_state(self) -> VacuumState:
        """Current vacuum state derived from latest properties."""
        if self.data is None:
            return VacuumState.UNKNOWN
        return derive_vacuum_state(self.data)

    @property
    def battery_level(self) -> int | None:
        """Battery percentage from latest properties."""
        if self.data is None:
            return None
        return self.data.battery

    @property
    def charging(self) -> bool:
        """Whether the robot is currently charging."""
        if self.data is None:
            return False
        return self.data.charge_state == 1

    @property
    def cleaning_area(self) -> int | None:
        """Cleaning area in m² from latest properties."""
        if self.data is None:
            return None
        return self.data.cleaning_area

    @property
    def cleaning_time(self) -> int | None:
        """Cleaning time in seconds from latest properties."""
        if self.data is None:
            return None
        return self.data.cleaning_time

    @property
    def current_room(self) -> str | None:
        """Current room name from latest properties."""
        if self.data is None or self.data.current_map_id is None:
            return None
        if self.rooms is None:
            return None
        room_id = self._room_id_grid.get(self.data.current_room)
        if room_id is None:
            return None
        for room in self.rooms:
            if room.room_id == room_id:
                return room.name
        return None

    @property
    def room_names(self) -> list[str]:
        """List of known room names."""
        if self.rooms is None:
            return []
        return [room.name for room in self.rooms]

    @property
    def map_id(self) -> str | None:
        """Current map ID."""
        return self._current_map_id

    @property
    def preference_on(self) -> bool:
        """Whether custom room preferences are active."""
        return self._preference_on

    @property
    def room_preferences(self) -> list[list[Any]]:
        """Raw room preference arrays in cleaning order."""
        return self._room_preferences

    @property
    def map_image_size(self) -> tuple[int, int] | None:
        """Rendered map dimensions (width, height)."""
        return self._map_image_size

    @property
    def map_legend(self) -> dict[str, Any] | None:
        """Map legend data for the card."""
        return self._map_legend

    @property
    def outage_tracker(self) -> OutageTracker:
        """Outage tracker for this coordinator."""
        return self._outage

    @property
    def path_projection(self) -> PathProjection:
        """Path projection for the card."""
        return self._path_projection

    def _apply_model_support_repair(self) -> None:
        """Raise a repair issue if model support is unlisted or uncertain."""
        tier = profile_for(self._device.product_id)
        if tier is not None:
            key = repair_key_for_tier(tier.tier)
            if key is not None:
                self.hass.async_create_task(
                    ir.async_create_issue(
                        self.hass,
                        DOMAIN,
                        key,
                        is_fixable=False,
                        issue_domain=DOMAIN,
                        severity=IssueSeverity.WARNING,
                        translation_key=key,
                        translation_placeholders={"product_id": self._device.product_id},
                    )
                )

    def _handle_outage_start(self, exc: TransientError) -> None:
        """Mark outage start and raise repair issue."""
        self._outage.start(exc)
        self.hass.async_create_task(
            ir.async_create_issue(
                self.hass,
                DOMAIN,
                "outage",
                is_fixable=False,
                issue_domain=DOMAIN,
                severity=IssueSeverity.WARNING,
                translation_key="outage",
                translation_placeholders={
                    "duration": self._outage.format_duration()
                },
            )
        )

    def _handle_outage_end(self) -> None:
        """Mark outage end and resolve repair issue."""
        self._outage.end()
        self.hass.async_create_task(
            ir.async_delete_issue(self.hass, DOMAIN, "outage")
        )


# Helpers

def _is_real_map_id(map_id: str | None) -> bool:
    """True if map_id looks like a real map (not a placeholder)."""
    if map_id is None or map_id == "0":
        return False
    try:
        return int(map_id) > 0
    except ValueError:
        return False


from .map_render import render_map


__all__ = ["KarcherCoordinator"]