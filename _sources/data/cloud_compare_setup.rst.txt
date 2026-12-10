CloudCompare setup
-------------------

If you are interested in examining or manipulating the spiderweb point clouds and don't already have a specific software in mind, I would highly recommend using `CloudCompare <https://www.cloudcompare.org/>`_. I have written several plugins for this software which makes loading the specific formats used here possible.

Step 1: Install CloudCompare
============================

Depending on your operating system, this process might be slightly different; this tutorial will be for a linux system.

You can install CloudCompare from `their website <https://www.cloudcompare.org/>`_; for linux, this involves using ``flatpak``.

.. code-block:: console

    $ flatpak install flathub org.cloudcompare.CloudCompare


After installation, start the software to make sure everything is loaded and configured.

Step 2: Setup Python
====================

I have written these plugins using Python (alternative is C++), so it is also a good idea to designate a specific Python environment for CloudCompare to use. By default it will use the system installation, but if you're going to use external packages (as we are here), it's much better to install them on an isolated environment.

I will use `Miniforge <https://conda-forge.org/download/>`_ to do this, so install that if you don't already have it or another conda installation. We first create a blank environment; any version of Python is probably fine, but I'll go with 3.12.

.. code-block:: console

    $ conda create -n cloudcompare python=3.12

You'll need to install at least the ``pycc`` package, though now is a good time to install any other dependencies you might
want to use. The installation line below includes all of the requirements for the spiderweb-related plugin.

.. code-block:: console

    $ conda activate cloudcompare
    $ pip install pycc pybind11 pyside2 numpy h5py matplotlib scipy

Next, you'll need the path to that environment. You can find this out by activating the environment (if you haven't already) and searching for the python executable.

.. code-block:: console

    $ conda activate cloudcompare
    $ which python3
    /home/jack/miniconda3/envs/cloudcompare/bin/python3

The actual path you'll want to remember is the above output before the "bin/python3" part.

Now, back in CloudCompare, from the top bar navigate to ``Plugins -> Python plugin -> Show settings`` and change "Python Environment"
to "Local".

.. figure:: ../images/cloudcompare_tutorial_1.png

Using the button just below, set the path to the path you noted above.

After restarting the software, CloudCompare will now use your local Python environment for running plugins and scripts. If you want to further install packages, you can do so by activating the environment and installing them with pip, or using the GUI CloudCompare's Python plugin provides.

Step 3: Add scripts
===================

Next, we'll add the scripts to the script register so we can easily access them as needed. All of the script files can be found in the ``cloudcompare`` folder of this repository. To save them in the register, go to ``Plugins -> Python plugin -> Script register -> Add script`` and select all of the files you will need. Below is a brief description of each file:

.. list-table:: Available scripts
    :widths: 10 40
    :header-rows: 1

    * - Script name
      - Description

    * - load_h5.py
      - A script to load point clouds from the hdf5 format used throughout the rest of this package. Allows the user to select specific point clouds from a single file, and assign colors based on the original pixel intensity.

    * - save_h5.py
      - A script to save point clouds to the hdf5 format used throughout the rest of this package. Allows the user to save specific point clouds from the current DB Tree into a new file or (recommended) into an existing hdf5 file. When saving into an existing file, metadata and intensity values will be copied over from the 'raw' dataset.

    * - gumfooted_threads.py
      - A script to extract the location of gumfooted threads based on manually added polylines.
