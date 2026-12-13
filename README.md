# ISM-Astrometry-Simulations

The repository hosts the code used to simulate ISM on-sky motion (`01_CloudAstrometrySimulations.py`) and fit the measured on-sky offsets with an astrometric model (`02_AstrometricFit.py`, merged into a single file using `03_PostprocessAstrometry.py`). The results of these simulations are discussed in our paper (submitted to A&A).

The differential space, in which the astrometric fitting is performed, is non-intuitive. The measured offset between two epochs does not only depend on the underlying on-sky motion but also on the time baseline of the epoch pair, which can generally vary (in our case, around the visibility window). For this reason, the results of the measurements are saved in the following format: (1) both, the true and the measured offsets in RA and DEC between two successive epochs are provided, and (2) the corresponding `TIME` values are represented by the middle time values of the epoch pairs. We note that the curve in the differential space should not be confused with the derivative of the traditional astrometric solution in the positional space, although the three representations are related.

The simulation cloud models are represent by images of Earth's atmospheric clouds. Our aim is not to reproduce exact morphological properties of ISM cloud, instead we rely on a phenomenological approach in which we assume that the atmospherical clouds are morphologically similar enough to ISM clouds, although the underlying physical processes that formed these clouds are different. The images were taken by the authors of the code using personal cameras. The primary results of our simulations are based on the main six clouds, labelled according to the type of atmospheric cloud (those indexed as `1` are morphologically more simple when compared to `2`), with the 35 extra cloud being used only for investigating the impact of Haralick textural features on the astrometric results.

The following precomputed JWST/NIRCam PSF models are used in our simulations:

- `PSF_NIRCam_in_flight_opd_filter_F090W.fits`
- `PSF_NIRCam_in_flight_opd_filter_F200W.fits`
- `PSF_NIRCam_in_flight_opd_filter_F210M.fits`
- `PSF_NIRCam_in_flight_opd_filter_F360M.fits`

These PSF models are obtained from the JWST NIRCam PSF Simulation Library, provided by the Space Telescope Science Institute (STScI) [1]. They were generated using STPSF (formerly WebbPSF), based on representative JWST optical path difference (OPD) maps [2, 3]. The authors do not host the used JWST PSF images - instead, a link to access them is provided in `Simulation_PSFsConvolution/link_to_PSFs.txt`. Once downloaded, the PSF models should be placed in the corresponding folder.

The code is written for Python 3.13.1. Required packages and their versions are listed in `requirements.txt`.

# References:

[1] https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-point-spread-functions

[2] Perrin, M. D., et al. 2014, *Updated point spread function simulations for JWST with WebbPSF*, 2014SPIE.9143E..3XP, DOI: 10.1117/12.2056689

[3] Rigby, J., et al. 2023, *Characterization of JWST science performance from commissioning*, Publications of the Astronomical Society of the Pacific, 135, 048001
