"""MTCNN detection utilities.

IoU, NMS, and convert_square are now provided by shared.detection_utils.
This module re-exports them for backward compatibility.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

import numpy as np
from shared.detection_utils import (
    iou_xyxy as iou,
    nms_xyxy as nms,
    convert_square,
)

if __name__ == '__main__':
    bs=np.random.randint(0,50,(10,14))
    print(bs)
    print(nms(bs,0.3,isTorch=False))
