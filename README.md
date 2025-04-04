# Web Scanner

This package contains code for extracting a point cloud from a stack of images of a spiderweb.
The majority of the code is just preprocessing or automation scripts, and the actual techniques
for extracting points of interest from an image can be found in `web_scanner/analyze_frame.py`.

## How to Use

The basic usage of this package is to first preprocess a dataset from raw image types, and then
extract points of interest to create a point cloud.

Assuming you have a directory of raw image files (NEF, etc.): `/path/to/folder/`.

You first should run the preprocessing script:

```
python3 preprocess_cli.py /path/to/folder
```

You can optionally use the `-p N` flag to use N processors to speed up the process. This
will create the folder `/path/to/folder_PNG`.

Now, you should create a mask for the dataset using the notebook `notebooks/CreateMask.ipynb`.
This will automatically place the mask into the folder, which will be automatically detected
during the analysis stage. Once this is done, you can extract the point cloud:

```
python3 analyze_cli.py /path/to/folder_PNG -p N -t T --clean
```

This will run the analysis using N processors, with a threshold value of T, and clean the dataset
afterwards. For more details on any of these options, please look at the documentation in the
script file itself. This will output your point cloud file(s) in the current directory.

Alternatively, I have created some bash scripts that automatically detect if there are 
datasets that need to be preprocessed or analyzed; see `analyze_all.sh`, `analyze_batch.sh`,
or `preprocess_all.sh` for more information.

## Notes

The directory `create_mask` contains code for a GUI program to generate a mask for each dataset
that is still very much a work in progress. You can easily create masks using the Jupyter
notebook `notebooks/CreateMask.ipynb` so I have decided it's not a priority to continue
developing this program.

## Todo

- Add HDF5 format compatibility
