"""Water-reset PID with worst-zone control and zone setpoint sensors enabled."""

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class TransferPolicy(PIDWaterResetPolicy):
    """Inherit economizer, proportional reheat, and hot-water demand reset."""

    USE_WORST_ZONE = True
    USE_SENSOR_BAND = True
    RESET_INTEGRAL_GAIN = 0

    @property
    def name(self) -> str:
        return "transfer"
