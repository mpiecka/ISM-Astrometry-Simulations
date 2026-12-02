# ISM-Astrometry-Simulations

The repository hosts the code used to simulate ISM on-sky motion (`01_CloudAstrometrySimulations.py`) and fit the measured on-sky offsets with an astrometric model (`02_AstrometricFit.py`, merged into a single file using `03_PostprocessAstrometry.py`). The results of these simulations are discussed in our paper (submitted to A&A).

The code is written for Python 3.13.1. Required packages and their versions are listed in `requirements.txt`. The authors of the code do not have rights to host the used JWST PSF images - instead, a link to access them is provided in `Simulation_PSFsConvolution/link_to_PSFs.txt`.
