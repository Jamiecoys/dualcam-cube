"""Opening a camera by a number that macOS may have shifted: checked by its picture."""

import threading

import numpy as np
import pytest

from dualcam.capture import camera


class Fake:
    def __init__(self, image=None, stuck=False):
        self.image, self.stuck, self.released = image, stuck, False

    def read(self):
        if self.stuck:
            threading.Event().wait(10)  # a listed camera sending nothing blocks in read()
        return (self.image is not None), self.image

    def release(self):
        self.released = True


def _scene(seed):
    return np.random.default_rng(seed).integers(20, 235, (90, 160, 3), dtype=np.uint8)


def test_the_number_given_is_used_when_it_sends_its_own_picture(monkeypatch):
    cams = {0: Fake(_scene(1)), 1: Fake(_scene(2))}
    monkeypatch.setattr(camera, "open_opencv", lambda i, *a: cams[i])
    index, _, _ = camera.open_checked(1, [], 160, 90, 30, wait_s=0.5)
    assert index == 1


def test_a_shifted_number_finds_the_camera_that_is_neither_silent_nor_already_open(monkeypatch):
    mac = _scene(1)
    cams = {0: Fake(stuck=True), 1: Fake(mac.copy()), 2: Fake(_scene(3))}
    monkeypatch.setattr(camera, "open_opencv", lambda i, *a: cams.get(i) or (_ for _ in ()).throw(RuntimeError()))
    index, _, _ = camera.open_checked(0, [mac], 160, 90, 30, wait_s=0.3)
    assert index == 2
    assert cams[1].released  # the Mac camera opened twice by mistake is let go


def test_black_or_nothing_is_not_a_camera(monkeypatch):
    cams = {0: Fake(np.zeros((90, 160, 3), np.uint8)), 1: Fake(stuck=True)}
    monkeypatch.setattr(camera, "open_opencv", lambda i, *a: cams.get(i) or (_ for _ in ()).throw(RuntimeError()))
    with pytest.raises(RuntimeError):
        camera.open_checked(0, [], 160, 90, 30, wait_s=0.3)
