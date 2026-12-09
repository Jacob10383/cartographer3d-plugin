from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

import pytest

from cartographer.mcu.mcu import CartographerMcu

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from pytest_mock import MockerFixture


def _make_mcu(
    mocker: MockerFixture,
    *,
    touch_version: int = 2,
    conv_ticks: int | None = 280096,
    clock_freq: float = 170_000_000.0,
    is_fileoutput: bool = False,
) -> tuple[CartographerMcu, MagicMock, MagicMock, MagicMock]:
    platform = mocker.MagicMock()
    platform.is_disconnected.return_value = False
    platform.is_fileoutput.return_value = is_fileoutput
    platform.get_mcu_version.return_value = "CARTOGRAPHER v4 6.5.0"

    constants: dict[str, float | int] = {
        "CLOCK_FREQ": clock_freq,
        "ADC_MAX": 4095,
        "CARTOGRAPHER_ADC_SMOOTH_COUNT": 16,
        "CARTOGRAPHER_SENSOR_FREQ_DIVISOR": 8,
    }
    if touch_version >= 2:
        constants["CARTOGRAPHER_TOUCH_VERSION"] = touch_version
    if conv_ticks is not None:
        constants["CARTOGRAPHER_TOUCH_CONV_TICKS"] = conv_ticks
    platform.get_constants.return_value = constants

    base_query = mocker.MagicMock()
    base_query.send.return_value = {"bytes": struct.pack("<IH", 31600800, 55927)}
    touch_query = mocker.MagicMock()

    def lookup_query(cmd: str, _resp: str, *, cq: object) -> MagicMock:
        _ = cq
        if cmd.startswith("cartographer_base_read"):
            return base_query
        if cmd == "cartographer_query_touch_result":
            return touch_query
        msg = f"Unexpected query command: {cmd}"
        raise AssertionError(msg)

    def clock32_to_clock64(clock: int) -> int:
        return int(clock)

    def clock_to_print_time(clock: int) -> float:
        return float(clock) / clock_freq

    platform.lookup_query_command.side_effect = lookup_query
    platform.clock32_to_clock64.side_effect = clock32_to_clock64
    platform.clock_to_print_time.side_effect = clock_to_print_time

    dispatch = mocker.MagicMock()
    dispatch.get_oid.return_value = 7
    dispatch.get_command_queue.return_value = "dispatch_cq"
    platform.create_trigger_dispatch.return_value = dispatch

    scheduler = mocker.MagicMock()
    mcu = CartographerMcu(platform, scheduler)
    # Trigger config callback and deliver one valid sample so _ensure_sensor_ready passes
    config_cb = platform.register_config_callback.call_args.args[0]
    config_cb()
    data_cb = platform.register_data_response.call_args.args[0]
    data_cb({"clock": 170_000_000, "data": 32_000_000, "temp": 16000})
    # Flush async processor item via its registered reactor callback
    reactor = platform.get_reactor.return_value
    async_cb = reactor.register_async_callback.call_args.args[0]
    async_cb(0.0)
    return mcu, platform, dispatch, touch_query


class TestTouchV2Mcu:
    def test_v2_onset_backdating_and_telemetry(self, mocker: MockerFixture) -> None:
        mcu, _platform, dispatch, touch_query = _make_mcu(mocker, touch_version=2, conv_ticks=280096)
        assert mcu.get_touch_version() == 2

        # fire_clock corresponds to t = 10.500s; onset_ofs16 = 112 -> (112 + 16)/16 = 8.0 samples
        fire_clock = int(10.500 * 170_000_000)
        dispatch.stop.return_value = 1  # REASON_ENDSTOP_HIT
        touch_query.send.return_value = {
            "triggered": 1,
            "fault": 0,
            "fire_clock": fire_clock,
            "onset_ofs16": 112,
            "noise": 400,
            "slope": 3200,
        }

        _ = mcu.start_homing_touch(10.0, 500)
        trig_time = mcu.stop_homing(10.520)

        expected_backdate = 8.0 * (280096 / 170_000_000.0)
        assert math.isclose(trig_time, 10.500 - expected_backdate, abs_tol=1e-7)
        info = mcu.get_last_touch_info()
        assert info is not None
        assert info.triggered is True
        assert info.fault is False
        assert info.slope == 3200
        assert info.noise == 400

    def test_fault_flag_raises_runtime_error_on_non_endstop_stop(self, mocker: MockerFixture) -> None:
        mcu, _platform, dispatch, touch_query = _make_mcu(mocker, touch_version=2)
        dispatch.stop.return_value = 3  # CARTO_TOUCH_FAULT_REASON
        touch_query.send.return_value = {
            "triggered": 0,
            "fault": 1,
            "fire_clock": 0,
            "onset_ofs16": 0,
            "noise": 0,
            "slope": 0,
        }

        _ = mcu.start_homing_touch(10.0, 500)
        with pytest.raises(RuntimeError, match="Touch sensor fault"):
            _ = mcu.stop_homing(10.520)

    def test_non_endstop_without_fault_returns_zero_even_if_late_triggered(self, mocker: MockerFixture) -> None:
        mcu, _platform, dispatch, touch_query = _make_mcu(mocker, touch_version=2)
        dispatch.stop.return_value = 3  # PAST_END_TIME
        touch_query.send.return_value = {
            "triggered": 1,
            "fault": 0,
            "fire_clock": int(10.521 * 170_000_000),
            "onset_ofs16": 16,
            "noise": 400,
            "slope": 3200,
        }

        _ = mcu.start_homing_touch(10.0, 500)
        assert mcu.stop_homing(10.520) == 0.0

    def test_legacy_firmware_skips_touch_query(self, mocker: MockerFixture) -> None:
        mcu, _platform, dispatch, touch_query = _make_mcu(mocker, touch_version=1, conv_ticks=None)
        assert mcu.get_touch_version() == 1
        dispatch.stop.return_value = 1

        _ = mcu.start_homing_touch(10.0, 500)
        assert mcu.stop_homing(10.520) == 10.520
        touch_query.send.assert_not_called()

    def test_fileoutput_mode_skips_touch_query(self, mocker: MockerFixture) -> None:
        mcu, _platform, dispatch, touch_query = _make_mcu(mocker, touch_version=2, is_fileoutput=True)
        dispatch.stop.return_value = 1

        _ = mcu.start_homing_touch(10.0, 500)
        assert mcu.stop_homing(10.520) == 10.520
        touch_query.send.assert_not_called()

    def test_scan_homing_never_queries_touch_result(self, mocker: MockerFixture) -> None:
        mcu, _platform, dispatch, touch_query = _make_mcu(mocker, touch_version=2)
        dispatch.stop.return_value = 1

        _ = mcu.start_homing_scan(10.0, 3_000_000.0)
        assert mcu.stop_homing(10.520) == 10.520
        touch_query.send.assert_not_called()

    def test_home_commands_use_dispatch_command_queue(self, mocker: MockerFixture) -> None:
        _mcu, platform, _dispatch, _touch_query = _make_mcu(mocker, touch_version=2)
        home_calls = [
            call
            for call in platform.lookup_command.call_args_list
            if call.args[0].startswith(("cartographer_set_threshold", "cartographer_home", "cartographer_stop_home"))
        ]
        assert len(home_calls) == 3
        assert all(call.kwargs["cq"] == "dispatch_cq" for call in home_calls)
