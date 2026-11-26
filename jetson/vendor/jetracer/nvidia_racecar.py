from .racecar import Racecar
import traitlets
import board
import busio
from adafruit_servokit import ServoKit


def _i2c_present(address):
    i2c = busio.I2C(board.SCL, board.SDA)
    while not i2c.try_lock():
        pass
    try:
        return address in i2c.scan()
    finally:
        i2c.unlock()
        i2c.deinit()


class NvidiaRacecar(Racecar):

    i2c_address1 = traitlets.Integer(default_value=0x40)
    i2c_address2 = traitlets.Integer(default_value=0x60)
    steering_gain = traitlets.Float(default_value=-0.65)
    steering_offset = traitlets.Float(default_value=0)
    steering_channel = traitlets.Integer(default_value=0)
    throttle_gain = traitlets.Float(default_value=0.8)

    # JetBot (bez serva na 0x40): levý motor = kanály 1/0, pravý = 2/3
    differential = traitlets.Bool(default_value=False)
    left_channels = traitlets.Tuple(default_value=(1, 0))
    right_channels = traitlets.Tuple(default_value=(2, 3))

    def __init__(self, *args, **kwargs):
        super(NvidiaRacecar, self).__init__(*args, **kwargs)
        self.motor = ServoKit(channels=16, address=self.i2c_address2)
        self.motor._pca.frequency = 1600
        if _i2c_present(self.i2c_address1):
            self.kit = ServoKit(channels=16, address=self.i2c_address1)
            self.steering_motor = self.kit.continuous_servo[self.steering_channel]
        else:
            # JetBot hardware: zatáčí se rozdílnou rychlostí kol
            self.differential = True
            self._update_differential()

    def _set_motor(self, channels, value):
        value = max(-1.0, min(1.0, value))
        duty = int(0xFFFF * abs(value))
        ina, inb = channels
        if value >= 0:
            self.motor._pca.channels[ina].duty_cycle = duty
            self.motor._pca.channels[inb].duty_cycle = 0
        else:
            self.motor._pca.channels[ina].duty_cycle = 0
            self.motor._pca.channels[inb].duty_cycle = duty

    def _update_differential(self):
        throttle = self.throttle * self.throttle_gain
        turn = self.steering * self.steering_gain
        left = throttle + turn
        right = throttle - turn
        m = max(1.0, abs(left), abs(right))
        self._set_motor(self.left_channels, left / m)
        self._set_motor(self.right_channels, right / m)

    @traitlets.observe('steering')
    def _on_steering(self, change):
        if self.differential:
            self._update_differential()
            return
        self.steering_motor.throttle = change['new'] * self.steering_gain + self.steering_offset

    @traitlets.observe('throttle')
    def _on_throttle(self, change):
        if self.differential:
            self._update_differential()
            return
        if change['new'] > 0:
            self.motor._pca.channels[0].duty_cycle = int(0xFFFF * (change['new'] * self.throttle_gain))
            self.motor._pca.channels[1].duty_cycle = 0xFFFF
            self.motor._pca.channels[2].duty_cycle = 0
            self.motor._pca.channels[3].duty_cycle = 0
            self.motor._pca.channels[4].duty_cycle = int(0xFFFF * (change['new'] * self.throttle_gain))
            self.motor._pca.channels[7].duty_cycle = int(0xFFFF * (change['new'] * self.throttle_gain))
            self.motor._pca.channels[6].duty_cycle = 0xFFFF
            self.motor._pca.channels[5].duty_cycle = 0
        else:
            self.motor._pca.channels[0].duty_cycle = int(-0xFFFF * (change['new'] * self.throttle_gain))
            self.motor._pca.channels[1].duty_cycle = 0
            self.motor._pca.channels[2].duty_cycle = 0xFFFF
            self.motor._pca.channels[3].duty_cycle = int(-0xFFFF * (change['new'] * self.throttle_gain))
            self.motor._pca.channels[4].duty_cycle = 0
            self.motor._pca.channels[7].duty_cycle = int(-0xFFFF * (change['new'] * self.throttle_gain))
            self.motor._pca.channels[6].duty_cycle = 0
            self.motor._pca.channels[5].duty_cycle = 0xFFFF
