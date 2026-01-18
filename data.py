from array import array
import struct
from typing import Literal
type DatasetType = Literal['test', 'train']
import numpy as np

class CustomDataSet():

    # Read the mnist dataset https://www.kaggle.com/code/shiyuzhan12/read-mnist-dataset?scriptVersionId=285941076&cellId=1
    def __init__(self, label_fp: str, image_fp: str, type:DatasetType):
        self.type = type
        with open(label_fp, 'rb') as file:
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
            self.labels = np.array(array("B", file.read()))
        
        with open(image_fp, 'rb') as file:
            magic, self.size, self.rows, self.cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
            self.images = np.array(array("B", file.read())).reshape((self.size, self.cols, self.rows)) / 255.0