"""PyBullet 안의 Franka Panda를 제스처 명령으로 움직인다."""
from __future__ import annotations

import math

import pybullet as p
import pybullet_data

STEP_S = 1 / 240
MAX_SPEED = 0.15  # m/s
FLOOR_Z = 0.02  # 테이블 윗면은 z=0
CEILING_Z = 0.55
LIMITS = ((0.35, 0.60), (-0.30, 0.30), (FLOOR_Z, CEILING_Z))
START = (0.50, 0.0, 0.30)
CUBE_START = (0.50, 0.0, 0.025)

_HAND_LINK = 11  # 두 손가락 사이의 잡는 지점
_FINGERS = (9, 10)
_FINGER_OPEN = 0.04
_REST = (0.0, 0.3, 0.0, -2.0, 0.0, 2.3, 0.785)
_FORCES = (87, 87, 87, 87, 12, 12, 12)
_DOWN = (1.0, 0.0, 0.0, 0.0)  # 그리퍼가 아래를 보는 자세

_VERTICAL = {"pointing_up": 1.0, "thumbs_down": -1.0}
_GRIPPER = {"open_palm": _FINGER_OPEN, "fist": 0.0}


class ArmSim:
    def __init__(self, gui: bool = True) -> None:
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("PyBullet could not open its window")
        c = self.client
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=c)
        p.setGravity(0, 0, -9.81, physicsClientId=c)
        p.setTimeStep(STEP_S, physicsClientId=c)
        p.loadURDF("plane.urdf", [0, 0, -0.626], physicsClientId=c)
        p.loadURDF("table/table.urdf", [0.5, 0, -0.626], useFixedBase=True, physicsClientId=c)
        self._cube = p.loadURDF("cube_small.urdf", CUBE_START, physicsClientId=c)
        self._arm = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, physicsClientId=c)
        for finger in _FINGERS:
            p.changeDynamics(self._arm, finger, lateralFriction=1.5, physicsClientId=c)

        self.speed = MAX_SPEED
        self._target = list(START)
        self._velocity = (0.0, 0.0, 0.0)
        self._finger = _FINGER_OPEN
        joints = _REST
        for _ in range(20):  # 시작 자세를 반복 계산해 정확히 맞춤
            for i, angle in enumerate(joints):
                p.resetJointState(self._arm, i, angle, physicsClientId=c)
            joints = self._solve()
        for finger in _FINGERS:
            p.resetJointState(self._arm, finger, _FINGER_OPEN, physicsClientId=c)

    def command(self, gesture: str) -> None:
        """제스처 하나를 적용. 모르는 제스처와 "none"은 팔을 멈추고 그리퍼 상태는 유지."""
        self._velocity = (0.0, 0.0, _VERTICAL.get(gesture, 0.0) * self.speed)
        self._finger = _GRIPPER.get(gesture, self._finger)

    def jog(self, x: float, y: float, z: float) -> None:
        """키보드용: 각 방향(-1~1)으로 이동."""
        size = max(1.0, math.sqrt(x * x + y * y + z * z))
        self._velocity = tuple(v / size * self.speed for v in (x, y, z))

    def advance(self, seconds: float) -> None:
        for _ in range(round(seconds / STEP_S)):
            for axis, (low, high) in enumerate(LIMITS):
                moved = self._target[axis] + self._velocity[axis] * STEP_S
                self._target[axis] = min(max(moved, low), high)
            p.setJointMotorControlArray(
                self._arm, range(7), p.POSITION_CONTROL, targetPositions=self._solve(), forces=_FORCES,
                physicsClientId=self.client,
            )
            for finger in _FINGERS:
                p.setJointMotorControl2(
                    self._arm, finger, p.POSITION_CONTROL, targetPosition=self._finger, force=20, maxVelocity=0.1,
                    physicsClientId=self.client,
                )
            p.stepSimulation(physicsClientId=self.client)

    def _solve(self) -> tuple[float, ...]:
        return p.calculateInverseKinematics(
            self._arm, _HAND_LINK, self._target, _DOWN, maxNumIterations=50, residualThreshold=1e-5,
            physicsClientId=self.client,
        )[:7]

    def hand_position(self) -> tuple[float, float, float]:
        return p.getLinkState(self._arm, _HAND_LINK, computeForwardKinematics=True, physicsClientId=self.client)[4]

    def gripper_width(self) -> float:
        return sum(p.getJointState(self._arm, f, physicsClientId=self.client)[0] for f in _FINGERS)

    def cube_position(self) -> tuple[float, float, float]:
        return p.getBasePositionAndOrientation(self._cube, physicsClientId=self.client)[0]

    def close(self) -> None:
        if p.isConnected(self.client):
            p.disconnect(self.client)
