"""YOLOV3 detection utilities.

IoU, NMS, convert_square, and letter_box are now provided by shared.detection_utils.
This module re-exports them for backward compatibility.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

import numpy as np
from shared.detection_utils import (
    iou_cxcywh as iou,
    nms_cxcywh as nms,
    convert_square,
    letter_box,
)

if __name__ == '__main__':
    bs=np.random.randint(0,50,(10,14))
    print(bs)
    print(nms(bs,0.3,isTorch=False))
