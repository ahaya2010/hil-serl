"""AG wrist RS485 operations on the owning robot handle, outside the RT callback."""
import time


class WristGripper:
    def __init__(self, sdk, robot, config):
        self.sdk, self.robot, self.config = sdk, robot, config
        self.unit = config.get('unit',1)
        if type(self.unit) is not int or not 1 <= self.unit <= 247:
            raise ValueError('Invalid Modbus unit')

    def exchange(self, function, address, values):
        data = self.sdk.PyTypeVectorInt(values)
        ec = {}
        self.robot.XPRWModbusRTUReg(self.unit,function,address,'uint16',len(values),data,False,ec)
        if ec.get('ec') != 0:
            raise RuntimeError('Gripper SDK transaction: '+str(ec))
        return list(data.content())

    def read_state(self):
        began = time.monotonic_ns()
        values = self.exchange(0x04,0x0200,[65535]*3)
        if len(values)!=3:
            raise ValueError('Missing gripper feedback')
        initialized,grip,position = values
        if initialized not in (0,1,2) or grip not in (0,1,2,3) or not 0<=position<=1000:
            raise ValueError('Invalid gripper feedback')
        return dict(initialized=initialized,grip=grip,position=position,
                    requested_monotonic_ns=began,received_monotonic_ns=time.monotonic_ns())

    def set_target(self, position):
        force = self.config.get('force_percent')
        if (type(position) is not int or not 0<=position<=1000
                or (force is not None and (type(force) is not int or not 20<=force<=100))):
            raise ValueError('AG register values outside protocol range')
        state = self.read_state()
        if state['initialized'] != 1:
            raise ValueError('Use the delivered gripper initialization procedure first')
        mode = self.exchange(0x03,0x0402,[65535])
        if mode != [0]:
            raise ValueError('AG is not in register position mode')
        if force is not None:
            self.exchange(0x06,0x0101,[force])
        self.exchange(0x06,0x0103,[position])
        return dict(target=position,force_percent=force,sent_monotonic_ns=time.monotonic_ns())
