from lib import NI9213Acquisition

acquisition = NI9213Acquisition(
    sample_interval=1.0,
    duration=180.0,  # Use None to run until Ctrl+C
    csv_path="data/ni9213_acquisitions/test_run.csv",
)

df = acquisition.run()
print(df)

###########################################################



# from lib import CameraFrameCapture

# camera = CameraFrameCapture(
#     camera_index=0,
#     duration=20,
#     output_folder="real_camera_capture",
#     target_fps=10,
#     show_preview=True,
# )

# camera_df = camera.run()
# print(camera_df.head())