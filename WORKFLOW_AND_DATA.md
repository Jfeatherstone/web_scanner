# Workflow and Data

This file describes how I use this library to analyze data from a
light-sheet microscope and create point clouds. The first section describes
the basic workflow, and the second describes how to read data generated
by this library.

## Workflow


### Preprocess image data

I start by collecting experimental data on my light-sheet microscope, which
results in a directory of images like:

```

|- dataset_name
 |-- image_file_0001.NEF
 |-- image_file_0002.NEF
 |-- image_file_0003.NEF
 |-- ...

```

The camera that takes the images for my experiments is a Nikon D800E, so
the files are in the Nikon raw format (NEF). Most image software don't work
too well with this raw files, and they are quite large, so I first preprocess
the image files to a more universal format (usually PNG).

The Python library `rawpy` is able to read these files, so I've created a
script (`scripts/preprocess_cli.py`) to convert a whole dataset.

```

python3 scripts/preprocess_cli.py /path/to/input/folder -o /path/to/output

```

This results in the following new directory:

```

|- dataset_name_PNG
 |-- image_file_0001.png
 |-- image_file_0002.png
 |-- image_file_0003.png
 |-- ...

```

Note that in converting from raw files, you have to process them (apply
color balance, set exposure values, etc.) so if you are starting the
analysis process with a totally new type of data, you may want to play
around with these values a bit. There is a notebook (`notebooks/RawImageTest.ipynb`)
to help you experiment using `rawpy`.

Since I tend to have lots of large images in my datasets, I usually run
this step (and most others) on my university's high performance computer
(HPC). Our HPC system uses `slurm` to submit and manage jobs, so I've
include a slurm script to automate this process (`slurm/preprocess_all.slurm`).
This script has the added benefit of automatically detecting folders in a
given parent folder that don't have a '...\_PNG' counterpart, and running
the preprocess script on all such input folders. So in practice, I almost
always just run the following command, instead of the one above:

```

(on hpc) $ sbatch /path/to/web_scanner/slurm/preprocess_all.slurm

```

If you'd like to use this script on your HPC that also uses slurm, you will
of course have to edit the slurm parameters. These slurm files are essentially
just bash scripts with some extra headers, so you can also easily adapt
this file into a script to be run using some other job manager or even
just on your own computer.

### Create a mask

We have our processed images, so now we create a mask for that image data
to define which parts of the image we are interested in. In my data, the
camera frame ends up capturing data outside of the imaging enclosure as 
well, so I want to tell the subsequent analysis to ignore that region.

I do this using the notebook `notebooks/CreateMask.ipynb`, which will walk
you through each step. At the end, the notebook will save the mask file
into the input image directory, so you should end up with something like:

```

|- dataset_name_PNG
 |-- image_file_0001.png
 |-- image_file_0002.png
 |-- image_file_0003.png
 |-- ...
 |-- mask.png

```

The mask will automatically be detected in the analysis stage, so don't 
change it's name or move it unless you intend to manually specify the
new path.

Since I often take multiple datasets in a row, it is usually fine to just
reuse the same mask for multiple datasets taken in close succession. That
being said, the mask creation process doesn't take that long anyway, so
it's not a big deal to recreate it each time.

### Analyze the images and create the point cloud
