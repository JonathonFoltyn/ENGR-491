import dv_processing as dv
import argparse
import pathlib
import cv2
import numpy as np
from vispy import app, scene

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
    event_packet = reader.getNextEventBatch()

    if event_packet != None:
        events = event_packet.numpy()
        event_x_data = events['x']
        event_y_data = events['y']

x_data = np.hstack(event_x_data).astype(np.float64)
y_data = np.hstack(event_y_data).astype(np.float64)

sampling_factor = 100

x_data = x_data[::sampling_factor]
y_data = y_data[::sampling_factor]

x_tot = 0
y_tot = 0

# calculating mean of the data sets
for i in range(0, len(x_data)-1):
    x_tot += x_data[i]
    y_tot += y_data[i]

μx = x_tot/len(x_data)
μy = y_tot/len(y_data)

# covariance calculations

cov_xx = 0
cov_xy = 0
cov_yx = 0
cov_yy = 0

for i in range(0, len(x_data)-1):
    cov_xx += (x_data[0] - μx) ** 2
    cov_xy += (x_data[0] - μx) * (y_data[0] - μy)
    cov_xx += (y_data[0] - μy) ** 2

cov_xx = cov_xx/len(x_data)
cov_xy = cov_xy/len(x_data)
cov_yx = cov_xy
cov_yy = cov_yy/len(x_data)

cov_matrix = np.array([[cov_xx, cov_xy],[cov_yx, cov_yy]])

# calculating the eigenvalues and eigen vectors
λ, υ = np.linalg.eig(cov_matrix)




