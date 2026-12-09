import sys
from unittest.mock import Mock

# Stub Klipper modules not present in the test environment.
_mcu_mock = Mock()
_mcu_mock.MCU_endstop = object  # Real base class so inheritance works
_mcu_mock.MCU_trsync.REASON_ENDSTOP_HIT = 1
_mcu_mock.MCU_trsync.REASON_HOST_REQUEST = 2
_mcu_mock.MCU_trsync.REASON_PAST_END_TIME = 3
_mcu_mock.MCU_trsync.REASON_COMMS_TIMEOUT = 4
_extras_mock = Mock()
_extras_mock.manual_probe = Mock(spec=[])  # Empty spec so hasattr(manual_probe, "ProbeResult") is False
for _name, _mock in (
    ("mcu", _mcu_mock),
    ("gcode", Mock()),
    ("pins", Mock()),
    ("extras", _extras_mock),
    ("extras.manual_probe", _extras_mock.manual_probe),
    ("extras.thermistor", Mock()),
):
    sys.modules[_name] = _mock
