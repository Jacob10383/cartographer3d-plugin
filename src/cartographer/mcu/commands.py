from __future__ import annotations

import logging
from enum import IntEnum
from typing import TYPE_CHECKING, NamedTuple, TypedDict, final

if TYPE_CHECKING:
    from mcu import CommandQueryWrapper, CommandWrapper

    from cartographer.interfaces.mcu_platform import McuPlatform

logger = logging.getLogger(__name__)


class TriggerMethod(IntEnum):
    SCAN = 0
    TOUCH = 1


class HomeCommand(NamedTuple):
    trsync_oid: int
    trigger_reason: int
    trigger_invert: int
    threshold: int
    trigger_method: TriggerMethod


class ThresholdCommand(NamedTuple):
    trigger: int
    untrigger: int


class TouchResult(TypedDict):
    triggered: int
    fault: int
    fire_clock: int
    onset_ofs16: int
    noise: int
    slope: int


@final
class CartographerCommands:
    def __init__(self, platform: McuPlatform, *, home_queue: object | None = None):
        self._platform = platform
        self._command_queue = platform.alloc_command_queue()
        self._home_queue = home_queue if home_queue is not None else self._command_queue
        self._stream_command: CommandWrapper | None = None
        self._set_threshold_command: CommandWrapper | None = None
        self._start_home_command: CommandWrapper | None = None
        self._stop_home_command: CommandWrapper | None = None
        self._query_touch_result_command: CommandQueryWrapper[TouchResult] | None = None

    def initialize(self, *, supports_touch_result: bool = False) -> None:
        cq = self._command_queue
        home_cq = self._home_queue
        self._stream_command = self._platform.lookup_command("cartographer_stream en=%u", cq=cq)
        self._set_threshold_command = self._platform.lookup_command(
            "cartographer_set_threshold trigger=%u untrigger=%u", cq=home_cq
        )
        self._start_home_command = self._platform.lookup_command(
            "cartographer_home trsync_oid=%c trigger_reason=%c trigger_invert=%c threshold=%u trigger_method=%u",
            cq=home_cq,
        )
        self._stop_home_command = self._platform.lookup_command("cartographer_stop_home", cq=home_cq)
        if supports_touch_result:
            self._query_touch_result_command = self._platform.lookup_query_command(
                "cartographer_query_touch_result",
                "cartographer_touch_result triggered=%c fault=%c fire_clock=%u onset_ofs16=%hu noise=%u slope=%i",
                cq=home_cq,
            )
        else:
            self._query_touch_result_command = None

    def _ensure_initialized(self, command: CommandWrapper | None, name: str) -> CommandWrapper:
        if command is None:
            msg = f"Command {name} has not been initialized"
            raise RuntimeError(msg)
        return command

    def send_stream_state(self, *, enable: bool) -> None:
        command = self._ensure_initialized(self._stream_command, "stream command")
        logger.debug("%s stream", "Starting" if enable else "Stopping")
        command.send([1 if enable else 0])

    def send_threshold(self, command: ThresholdCommand) -> None:
        cmd = self._ensure_initialized(self._set_threshold_command, "set threshold command")
        logger.debug("Sending trigger frequency threshold command %s", list(command))
        cmd.send(list(command))

    def send_home(self, command: HomeCommand) -> None:
        cmd = self._ensure_initialized(self._start_home_command, "start home command")
        logger.debug("Sending home command %s", list(command))
        cmd.send(list(command))

    def send_stop_home(self) -> None:
        cmd = self._ensure_initialized(self._stop_home_command, "stop home command")
        logger.debug("Sending stop home command")
        cmd.send()

    def query_touch_result(self) -> TouchResult | None:
        if self._query_touch_result_command is None:
            return None
        return self._query_touch_result_command.send()
