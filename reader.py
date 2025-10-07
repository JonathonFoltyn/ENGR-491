import dv_processing as dv
import argparse
import pathlib
import cv2
import numpy as np

parser = argparse.ArgumentParser(description='Save aedat4 data to csv.')

parser.add_argument('-f,--file',
                    dest='file',
                    type=str,
                    required=True,
                    metavar='path/to/file',
                    help='Path to an AEDAT4 file')

args = parser.parse_args()

file = pathlib.Path(args.file)
file_parent = file.parent
file_stem = file.stem

# Open the recording file
reader = dv.io.MonoCameraRecording(args.file)


while reader.isRunning():
    
    events = reader.getNextEventBatch()

    if events != None:
        print(f"{events}")

