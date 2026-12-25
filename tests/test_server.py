"""Check the API reply for each type of Triton result. A fake client replaces Triton."""

import asyncio
import json
from io import BytesIO
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi import UploadFile
from tritonclient.utils import InferenceServerException

import server
from modules import triton_utils

LENGTHS = "body_proportion_lengths_(cm)"
RSHOULDER, LSHOULDER, RANKLE = 5, 6, 15


class FakeTriton:
    def __init__(self, boxes, heatmaps, error=None):
        self.outputs = {
            "ENSEMBLE_OUTPUT_FILTER_DET_BOXES": np.array(boxes, np.float32),
            "ENSEMBLE_OUTPUT_HEATMAPS": heatmaps,
        }
        self.error = error

    def get_model_metadata(self, **_):
        if self.error:
            raise self.error
        return SimpleNamespace(
            inputs=[
                SimpleNamespace(name="image", datatype="UINT8", shape=[1, -1, -1, 3]),
                SimpleNamespace(name="threshold", datatype="FP32", shape=[1]),
                SimpleNamespace(name="expand", datatype="FP32", shape=[2]),
            ],
            outputs=[SimpleNamespace(name=name) for name in self.outputs],
        )

    def get_model_config(self, **_):
        inputs = [SimpleNamespace(format=0)] * 3
        return SimpleNamespace(config=SimpleNamespace(input=inputs, max_batch_size=0))

    def infer(self, *_, **__):
        return SimpleNamespace(as_numpy=self.outputs.get)


def person_heatmaps():
    """One person: each keypoint has a different position and the score 1."""
    heatmaps = np.zeros((1, 17, 96, 72), np.float32)
    for i in range(17):
        heatmaps[0, i, 5 * i, 4 * i] = 1
    heatmaps[0, [RSHOULDER, LSHOULDER]] = 0
    heatmaps[0, RSHOULDER, 20, 12] = 1
    heatmaps[0, LSHOULDER, 20, 60] = 1
    return heatmaps


def get_reply(monkeypatch, triton, image=None):
    monkeypatch.setattr(
        triton_utils.grpcclient, "InferenceServerClient", lambda **_: triton
    )
    if image is None:
        image = cv2.imencode(".png", np.zeros((480, 360, 3), np.uint8))[1].tobytes()
    reply = asyncio.run(
        server.body_proportion_length_est_file(
            UploadFile(BytesIO(image)), person_height_in_cm=175, threshold=0.7
        )
    )
    return json.loads(json.dumps(reply))  # numpy values are not permitted


def test_complete_person(monkeypatch):
    reply = get_reply(monkeypatch, FakeTriton([[0, 0, 1, 1]], person_heatmaps()))
    assert reply["code"] == "success"
    assert len(reply[LENGTHS]) == 11
    assert all(length > 0 for length in reply[LENGTHS].values())
    # 48 cells * 5 pixels = 240 pixels, half of the 480 pixels for 175 cm
    assert reply[LENGTHS]["shoulder"] == 87.5


def test_partly_visible_person(monkeypatch):
    heatmaps = person_heatmaps()
    heatmaps[0, RANKLE] = 0
    reply = get_reply(monkeypatch, FakeTriton([[0, 0, 1, 1]], heatmaps))
    assert reply["code"] == "success"
    not_visible = [part for part, length in reply[LENGTHS].items() if length is None]
    assert not_visible == ["lankle_lknee"]
    assert reply[LENGTHS]["shoulder"] == 87.5


def test_no_person(monkeypatch):
    # the model gives one empty crop if there is no person
    triton = FakeTriton(np.zeros((0, 4)), np.zeros((1, 17, 96, 72), np.float32))
    assert get_reply(monkeypatch, triton) == {
        "code": "success",
        "msg": "No humans detected",
        LENGTHS: {},
    }


def test_server_error(monkeypatch):
    triton = FakeTriton([], None, error=InferenceServerException("server is down"))
    assert get_reply(monkeypatch, triton)["code"] == "failed"


def test_file_is_not_an_image(monkeypatch):
    triton = FakeTriton([[0, 0, 1, 1]], person_heatmaps())
    assert get_reply(monkeypatch, triton, image=b"text")["code"] == "failed"
