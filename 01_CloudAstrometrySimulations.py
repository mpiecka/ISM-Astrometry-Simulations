# ----------------------------------------------------------------------------
# Prepared by Martin Piecka for the purposes of simulating and measuring ISM
# on-sky motion, including proper motions and parallaxes. The simulated images
# are based on phenomenological similarities to astronomical images, and are
# not to be considered as perfect representations of astronomical images, only
# their crude approximations.
# ----------------------------------------------------------------------------
# ACKNOWLEDGEMENT: ChatGPT (GPT-6) was used for brainstorming and improving
# code readability. The block_rebin() procedure below is a direct result of
# this interaction. All remaining procedures not included in the imported
# packages were written by the human author.
# ----------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
import SimpleITK as sitk
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture
from photutils.centroids import centroid_2dg
from skimage.restoration import estimate_sigma
from scipy.signal import fftconvolve
from scipy.ndimage import (
    shift,
    binary_dilation,
    map_coordinates,
    gaussian_filter
)
import astropy.units as u
from astropy.stats import sigma_clipped_stats
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import (
    SkyCoord,
    CartesianRepresentation,
    solar_system_ephemeris,
    get_body_barycentric
)
from datetime import datetime
from itertools import product
import warnings

# ----------
# Set the working directory to the one containing this script
import os
pathfile=os.path.dirname(__file__)
os.chdir(pathfile)




# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------
# Convenience functions
def make_mask(shape, centers, radii):
    h, w = shape
    Y, X = np.ogrid[:h, :w]
    mask = np.ones((h, w), dtype=bool)
    for (x, y), r in zip(centers, radii):
        mask &= (X - x)**2 + (Y - y)**2 > r**2
    return mask

def year_fraction(day, month, year=2025):
    year_t = Time(f'{year:04d}-{month:02d}-{day:02d}')
    year_value = year_t.datetime.year
    is_leap_year = (
        year_value % 4 == 0
        and (year_value % 100 != 0 or year_value % 400 == 0)
    )
    days_in_year = 366 if is_leap_year else 365
    day_of_year = int(year_t.yday.split(':')[1]) - 1
    return day_of_year / days_in_year

def plot_image(plot_img):
    plt.imshow(
        plot_img,
        cmap='Greys_r',
        vmin=np.nanquantile(plot_img,0.01),
        vmax=np.nanquantile(plot_img,0.99))
    plt.show()



# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------
# Image registration class, provides setup for a SimpleITK registration
# procedure, as well as an image sampling technique, detection of stars
# and galaxies, and a setup of the on-sky motion
class ImgReg:
    def __init__(self, N_sample=100, jitter_size=3):
        self.N_sample = N_sample
        self.jitter = True
        self.jitter_size = jitter_size
        self.fluxer = True
        self.remove_stars = False
        self.auto_noise = True
        self.measured_delta_ra = []
        self.measured_delta_dec = []



    # ----------
    # Main image registration procedures, transforms images into SimpleITK
    # objects, initialises the setup, and extracts pixel offset that provides
    # optimal image alignment
    def register_mi(self, image1, image2, imageMask):

        # --- Convert images to SimpleITK objects
        img1 = sitk.GetImageFromArray(image1.astype(np.float32))
        img2 = sitk.GetImageFromArray(image2.astype(np.float32))
        imgM = sitk.GetImageFromArray(imageMask.astype(np.float32))

        # --- Basic registration setup
        registration_method = sitk.ImageRegistrationMethod()
        registration_method.SetMetricAsCorrelation()
        registration_method.SetMetricFixedMask(imgM)
        registration_method.SetInterpolator(sitk.sitkLinear)
        registration_method.SetOptimizerAsRegularStepGradientDescent(
            learningRate=1.0,
            minStep=1e-5,
            numberOfIterations=300)
        
        # --- Transform initialisation
        initial_transform = sitk.TranslationTransform(2)
        #initial_transform.SetOffset([-3,1])
        registration_method.SetInitialTransform(initial_transform)

        # --- Run registration and apply composite transform if needed
        final_transform = registration_method.Execute(img2, img1)
        if isinstance(final_transform, sitk.CompositeTransform):
            if final_transform.GetNumberOfTransforms() == 1:
                transform = final_transform.GetBackTransform()
            else:
                transform = final_transform.GetTransform(0)
        else:
            transform = final_transform

        # --- Return offset
        shift = transform.GetOffset()
        return shift
    


    # ----------
    # Image registration overhead, connects sampling and main procedures
    def run_img_reg(self, run_img_fixed, run_img_moving, run_img_mask):
        Z1 = run_img_fixed + 0
        Z2 = run_img_moving + 0
        # --- Run sampling + image registration
        run_xoff, run_yoff = self.register_mi(Z2, Z1, run_img_mask)
        # --- Return determined pixel offsets
        return [run_xoff, run_yoff]
    


    # ----------
    # Image sampling procedure used to extract pixel offsets between images,
    # can sample both the flux and the scanning-window size
    def run_img_samp(self, run_img_fixed, run_img_moving, run_img_mask,
                     run_Nsamp, run_fixed_noise, run_moving_noise,
                     run_Report = False, run_samp_flux = True,
                     run_samp_jitt = False, run_samp_jitt_win = [0,0,0,0],
                     run_samp_jitt_whwx = 3, run_samp_jitt_whwy = 3):
        
        # --- Initial setup for jitter sampling
        if run_samp_jitt:
            run_jitt_check_1 = (
                (run_samp_jitt_win[1] - run_samp_jitt_win[0])
                == 0
            )
            run_jitt_check_2 = (
                (run_samp_jitt_win[3] - run_samp_jitt_win[2])
                == 0
            )
            run_jitt_check_3 = (
                (run_samp_jitt_win[1] - run_samp_jitt_win[0])
                < 4*run_samp_jitt_whwx + 1
            )
            run_jitt_check_4 = (
                (run_samp_jitt_win[3] - run_samp_jitt_win[2])
                < 4*run_samp_jitt_whwy + 1
            )
            if (
                run_jitt_check_1 or run_jitt_check_2
                or run_jitt_check_3 or run_jitt_check_4):
                print(
                    'Warning: jitter-sampling setup problematic, '
                    'turning it off.'
                )
                run_samp_jitt = False

        # --- Run sampling
        run_dx = []
        run_dy = []
        for run_i in range(run_Nsamp):
            if run_Report:
                print('Sample: %d / %d' % (run_i+1, run_Nsamp))
            Z1 = run_img_fixed + 0
            Z2 = run_img_moving + 0
            ZM = run_img_mask + 0
            if run_samp_flux:
                Z1 += np.random.normal(
                    0.0, run_fixed_noise, np.shape(run_img_fixed)
                )
                Z2 += np.random.normal(
                    0.0, run_moving_noise, np.shape(run_img_moving)
                )
            if run_samp_jitt:
                run_0 = (
                    run_samp_jitt_win[0]
                    + (2 * np.random.randint(run_samp_jitt_whwx + 1)
                    - run_samp_jitt_whwx)
                )
                run_1 = (
                    run_samp_jitt_win[1]
                    + (2 * np.random.randint(run_samp_jitt_whwx + 1)
                    - run_samp_jitt_whwx)
                )
                run_2 = (
                    run_samp_jitt_win[2]
                    + (2 * np.random.randint(run_samp_jitt_whwy + 1)
                    - run_samp_jitt_whwy)
                )
                run_3 = (
                    run_samp_jitt_win[3]
                    + (2 * np.random.randint(run_samp_jitt_whwy + 1)
                    - run_samp_jitt_whwy)
                )
                Z1 = Z1[run_2:run_3, run_0:run_1]
                Z2 = Z2[run_2:run_3, run_0:run_1]
                ZM = ZM[run_2:run_3, run_0:run_1]
            run_xoff, run_yoff = self.run_img_reg(Z1, Z2, ZM)
            run_dx.append(run_xoff)
            run_dy.append(run_yoff)
        return np.array(run_dx), np.array(run_dy)


    
    # ----------
    # Procedure used to mask stars, works well with HST and JWST observations,
    # might need some changes when applied to simulations so the masks are
    # presently pre-determined using the true models of galaxies (stars not
    # included in these simulations)
    def mask_stars(self, mask_img, mask_thresh=3.0, mask_sigma=3.0,
                   mask_fwhm=3.0, mask_size=1.0, mask_show=True):
        
        # --- Mask stats
        mask_mean, mask_median, mask_std = sigma_clipped_stats(
            mask_img,
            sigma=mask_sigma
        )

        # --- Detect stars
        threshold = mask_thresh*mask_std  # detection threshold
        daofind = DAOStarFinder(fwhm=mask_fwhm, threshold=threshold)
        sources = daofind(mask_img - mask_median)
        
        # --- Create circular apertures (for visualization)
        #positions = np.transpose((sources['xcentroid'], sources['ycentroid']))
        #apertures = CircularAperture(positions, r=5.)

        # --- Create mask for detected stars
        mask = np.zeros_like(mask_img, dtype=bool)
        Y, X = np.indices(mask_img.shape)
        for x, y, flux in zip(
            sources['xcentroid'],
            sources['ycentroid'],
            sources['flux']
        ):
            # Define radius proportional to flux (e.g. sqrt of flux)
            #r_mask = np.min([np.sqrt(flux) * 0.1 , 200.0])
            r_mask = np.abs(flux)**0.3 * mask_size
            r = np.sqrt((X - x)**2 + (Y - y)**2)
            mask |= (r < r_mask)
            
        # --- Grow the mask to cover halos
        mask = binary_dilation(mask, iterations=2)

        # --- Apply the mask
        masked_data = np.copy(mask_img)
        masked_data[mask] = 0.0
        if mask_show:
            plt.figure(figsize=(10,8))
            plt.subplot(1,2,1)
            plt.title("Original")
            plt.imshow(
                mask_img,
                origin='lower',
                cmap='gray',
                vmin=np.quantile(mask_img, 0.05),
                vmax=np.quantile(mask_img, 0.95)
            )
            plt.subplot(1,2,2)
            plt.title("Masked stars")
            plt.imshow(
                masked_data,
                origin='lower',
                cmap='gray',
                vmin=np.quantile(mask_img, 0.05),
                vmax=np.quantile(mask_img, 0.95)
            )
            plt.tight_layout()
            plt.show()
        return np.abs(mask-1)
    

    
    # ----------
    # Takes a list of images (sorted by epoch) and provides offsets
    # in milliarcsec
    def calculate_EpochOffsets(self, calc_imgs, myscene, mycut):
        
        for e in range(len(calc_imgs)-1):
            # --- Prepare images
            img_A = 0.0 + calc_imgs[e]
            img_B = 0.0 + calc_imgs[e+1]
            if self.remove_stars:
                try:
                    mask = self.mask_stars(
                        img_A,
                        mask_thresh=2.0,
                        mask_sigma=2.0,
                        mask_size=0.5,
                        mask_show=False
                    )
                except TypeError:
                    mask = np.ones_like(img_A)
            else:
                mask = np.ones_like(img_A)

            # --- Check histograms of flux for noise (auto or set manually)
            if self.auto_noise:
                noise_est_A = np.mean(
                    estimate_sigma(img_A, channel_axis=None)
                )
                noise_est_B = np.mean(
                    estimate_sigma(img_B, channel_axis=None)
                )
            else:
                noise_est_A = float(input('Reference image noise: '))
                noise_est_B = float(input('Moving image noise: '))

            # --- Resolve pointing offset
            pos_A = self.detect_Galaxies(
                img_A,
                (
                    myscene.galaxies.pos_x 
                    + myscene.galaxies.offsets[e] 
                    * np.cos(np.radians(myscene.galaxies.thetas[e]))
                ),
                (
                    myscene.galaxies.pos_y 
                    + myscene.galaxies.offsets[e] 
                    * np.sin(np.radians(myscene.galaxies.thetas[e]))
                )
            )
            pos_B = self.detect_Galaxies(
                img_B,
                (
                    myscene.galaxies.pos_x 
                    + myscene.galaxies.offsets[e+1] 
                    * np.cos(np.radians(myscene.galaxies.thetas[e+1]))
                ),
                (
                    myscene.galaxies.pos_y 
                    + myscene.galaxies.offsets[e+1] 
                    * np.sin(np.radians(myscene.galaxies.thetas[e+1]))
                )
            )
            pos_dx = np.mean(pos_B[0] - pos_A[0])
            pos_dy = np.mean(pos_B[1] - pos_A[1])
            img_B = shift(
                img_B,
                shift=(-pos_dy, -pos_dx),
                order=3,
                mode='reflect'
            )

            # --- Cut edges to avoid edge effects, added zeros avoid pointers
            img_A = 0.0 + img_A[mycut:len(img_A)-mycut,
                                mycut:len(img_A[0])-mycut]
            img_B = 0.0 + img_B[mycut:len(img_B)-mycut,
                                mycut:len(img_B[0])-mycut]
            mask = 0.0 + mask[mycut:len(mask)-mycut,
                              mycut:len(mask[0])-mycut]

            # --- Cloud motion registration
            reg_dx, reg_dy = self.run_img_samp(
                img_A,
                img_B,
                mask,
                self.N_sample,
                noise_est_A,
                noise_est_B,
                run_samp_flux=self.fluxer,
                run_samp_jitt=self.jitter,
                run_samp_jitt_win=[9, len(img_A[0])-9, 9, len(img_A)-9],
                run_samp_jitt_scx = self.jitter_size,
                run_samp_jitt_scy = self.jitter_size,
                run_Report=False
            )

            # --- Add measured coordinate offsets to their corresponding lists
            self.measured_delta_ra.append(
                np.median(reg_dx) * myscene.astrometry.pixel_scale_x
            )
            self.measured_delta_dec.append(
                np.median(reg_dy) * myscene.astrometry.pixel_scale_y
            )



    # ----------
    # Takes a list of images (sorted by epoch) and provides offsets in
    # milliarcsec (uses no sampling strategy, this is faster but offers
    # no error estimates)
    def calculate_EpochOffsets_Fast(self, calc_imgs, myscene, mycut):

        for e in range(len(calc_imgs)-1):
            # --- Prepare images
            img_A = 0.0 + calc_imgs[e]
            img_B = 0.0 + calc_imgs[e+1]
            galcen = np.column_stack(
                (
                    myscene.galaxies.pos_x
                    + myscene.galaxies.offsets[e]
                    * np.cos(np.radians(myscene.galaxies.thetas[e]))
                ),
                (
                    myscene.galaxies.pos_y
                    + myscene.galaxies.offsets[e]
                    * np.sin(np.radians(myscene.galaxies.thetas[e]))
                )
            )
            mask = make_mask(np.shape(img_A), galcen, myscene.galaxies.radius)

            # --- Resolve pointing offset
            pos_A = self.detect_Galaxies(
                img_A,
                (
                    myscene.galaxies.pos_x
                    + myscene.galaxies.offsets[e]
                    * np.cos(np.radians(myscene.galaxies.thetas[e]))
                ),
                (
                    myscene.galaxies.pos_y
                    + myscene.galaxies.offsets[e]
                    * np.sin(np.radians(myscene.galaxies.thetas[e]))
                )
            )
            pos_B = self.detect_Galaxies(
                img_B,
                (
                    myscene.galaxies.pos_x
                    + myscene.galaxies.offsets[e+1]
                    * np.cos(np.radians(myscene.galaxies.thetas[e+1]))
                ),
                (
                    myscene.galaxies.pos_y
                    + myscene.galaxies.offsets[e+1]
                    * np.sin(np.radians(myscene.galaxies.thetas[e+1]))
                )
            )
            pos_dx = np.mean(pos_B[0] - pos_A[0])
            pos_dy = np.mean(pos_B[1] - pos_A[1])
            img_B = shift(
                img_B,
                shift=(-pos_dy, -pos_dx),
                order=3,
                mode='reflect'
            )

            # --- Cut edges to avoid edge effects, added zeros avoid pointers
            img_A = 0.0 + img_A[mycut:len(img_A)-mycut,
                                mycut:len(img_A[0])-mycut]
            img_B = 0.0 + img_B[mycut:len(img_B)-mycut,
                                mycut:len(img_B[0])-mycut]
            mask = 0.0 + mask[mycut:len(mask)-mycut,
                              mycut:len(mask[0])-mycut]

            # --- Cloud motion registration
            reg_dx, reg_dy = self.register_mi(img_B, img_A, mask)

            # --- Add measured coordinate offsets to their corresponding lists
            self.measured_delta_ra.append(
                reg_dx * myscene.astrometry.pixel_scale_x
            )
            self.measured_delta_dec.append(
                reg_dy * myscene.astrometry.pixel_scale_y
            )



    # ----------
    # Use a list of prior position estimates to detect positions
    # of galaxies in an image, using a 2D Gaussian fit, background
    # is subtracted using 5th percentile value of the subimage flux,
    # the input detection-window size is the full width
    def detect_Galaxies(self, detect_image, detect_ini_x, detect_ini_y,
                        detect_size=15):
        detect_x = []
        detect_y = []
        detect_half = detect_size // 2
        for detect_x0, detect_y0 in zip(detect_ini_x, detect_ini_y):
            detect_x0i = int(round(detect_x0))
            detect_y0i = int(round(detect_y0))
            detect_subimg = detect_image[
                (detect_y0i-detect_half):(detect_y0i+detect_half+1),
                (detect_x0i-detect_half):(detect_x0i+detect_half+1)
            ].astype(np.float64)
            detect_subimg -= np.nanquantile(detect_subimg, 0.05)
            detect_dx, detect_dy = centroid_2dg(detect_subimg)
            detect_x.append(detect_x0i - detect_half + detect_dx)
            detect_y.append(detect_y0i - detect_half + detect_dy)
        return np.array(detect_x), np.array(detect_y)



# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# PSF class, takes care of loading and setting up PSF models
class PSF:
    def __init__(self, direc = ''):
        self.F090W = self.load_PSF(
            direc+'PSF_NIRCam_in_flight_opd_filter_F090W.fits'
        )
        self.F200W = self.load_PSF(
            direc+'PSF_NIRCam_in_flight_opd_filter_F200W.fits'
        )
        self.F210M = self.load_PSF(
            direc+'PSF_NIRCam_in_flight_opd_filter_F210M.fits'
        )
        self.F360M = self.load_PSF(
            direc+'PSF_NIRCam_in_flight_opd_filter_F360M.fits'
        )



    # ----------
    # Allow to call PSFs using strings
    def __getitem__(self, key):
        return getattr(self, key)



    # ----------
    # Convenience function that downsamples the PSF, available JWST
    # PSFs are oversampled by a factor of about 4
    def block_rebin(self, psf, factor):
        h, w = psf.shape
        assert h % factor == 0 and w % factor == 0
        return psf.reshape(h//factor, factor,
                           w//factor, factor).mean(axis=(1,3))



    # ----------
    # Loads a PSF image
    def load_PSF(self, path):
        with fits.open(path) as hdul:
            psf = hdul[0].data.astype(np.float64)
            
        # --- Downloaded PSF is oversampled, needs to be downscaled
        psf = self.block_rebin(psf, factor=4)
        psf /= psf.sum()
        return psf



# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
class Galaxies:
    def __init__(self):
        self.N = 0
        self.img = []
        self.pos_x = []
        self.pos_y = []
        self.flux = []
        self.radius = []
        self.inclin = []
        self.PA = []
        self.sersic_n = []
        self.offsets = None # Used later for pointing offsets
        self.thetas = None  # Used later for pointing offsets



    # ----------
    # Uses a reference image to generate n-galaxies inside the image,
    # parameters of the galaxies are fully randomised, procedure can
    # avoid producing galaxies at positions of high intensity using
    # the avoidance factor gen_avoidance
    def generate_Galaxies(self, gen_img, gen_n_gal, gen_avoidance, gen_cut):

        # --- Determine pixel weights for avoidance
        gen_h, gen_w = gen_img.shape
        gen_img_norm = (
            (gen_img - gen_img.min())
            / (gen_img.max() - gen_img.min() + 1e-12)
        )
        gen_weights = (1.0 - gen_img_norm)**gen_avoidance + 1e-12

        # --- Mask edges
        gen_mask = np.ones_like(gen_weights)
        gen_mask[:gen_cut, :] = 0.0
        gen_mask[-gen_cut:, :] = 0.0
        gen_mask[:, :gen_cut] = 0.0
        gen_mask[:, -gen_cut:] = 0.0
        gen_weights *= gen_mask

        # --- Generate positions using prob. distr. defined by the weights
        gen_prob = gen_weights / gen_weights.sum()
        gen_flat = np.arange(gen_h * gen_w)
        gen_chosen = np.random.choice(
            gen_flat,
            size=gen_n_gal,
            replace=False,
            p=gen_prob.ravel())
        gen_y, gen_x = np.unravel_index(gen_chosen, (gen_h, gen_w))

        # --- Generate galaxy profiles and store parameters
        gen_flux = (
            1.5*255.0/255.0
            + np.abs(np.random.normal(128.0/255.0, 51.0/255.0, gen_n_gal))
        )
        gen_x = gen_x.astype(float) + np.random.random(gen_n_gal) - 0.5
        gen_y = gen_y.astype(float) + np.random.random(gen_n_gal) - 0.5
        gen_radius = 5 + 15 * np.random.random(gen_n_gal)
        gen_inclin = np.random.random(gen_n_gal) * 90
        gen_PA = np.random.random(gen_n_gal) * 360
        gen_sersic_n = 1.0 + np.random.random(gen_n_gal) * 1
        for gen_i in range(gen_n_gal):
            self.img.append(self.SersicProfile(
                sersic_cx = gen_x[gen_i],
                sersic_cy = gen_y[gen_i],
                sersic_shape=np.shape(gen_img),
                sersic_Ipeak = gen_flux[gen_i],
                sersic_Rthresh = gen_radius[gen_i],
                sersic_thresh = 0.05,
                sersic_n = gen_sersic_n[gen_i],
                sersic_I = gen_inclin[gen_i],
                sersic_PA = gen_PA[gen_i]
            ))
        self.N += gen_n_gal
        self.pos_x += list(gen_x)
        self.pos_y += list(gen_y)
        self.flux += list(gen_flux)
        self.radius += list(gen_radius)
        self.inclin += list(gen_inclin)
        self.PA += list(gen_PA)
        self.sersic_n += list(gen_sersic_n)  



    # ----------
    # Intensity profile of galaxies, multi-component models are possible but 
    # presently not included; uses radius parameter sersic_Rthresh at X%
    # peak intensity
    def SersicProfile(self, sersic_cx, sersic_cy, sersic_shape, sersic_Ipeak,
                      sersic_Rthresh, sersic_thresh, sersic_n,
                      sersic_I=0.0, sersic_PA=0.0):

        # --- Coordinates and center coordinates
        sersic_y, sersic_x = np.indices(sersic_shape)
        sersic_x0 = sersic_x - sersic_cx
        sersic_y0 = sersic_y - sersic_cy

        # --- Convert PA to radians, rotate coordinates
        sersic_pa_rad = np.radians(sersic_PA)
        sersic_x_prime = (
            sersic_x0 * np.cos(sersic_pa_rad) 
            + sersic_y0 * np.sin(sersic_pa_rad)
        )
        sersic_y_prime = (
            -sersic_x0 * np.sin(sersic_pa_rad) 
            + sersic_y0 * np.cos(sersic_pa_rad)
        )

        # --- Inclination to axis ratio q
        sersic_q = np.sqrt(
            np.cos(np.radians(sersic_I))**2 
            + 0.1**2 * np.sin(np.radians(sersic_I))**2
        )

        # --- Elliptical radius
        sersic_r = (
            np.sqrt(sersic_x_prime**2 
            + (sersic_y_prime / sersic_q)**2)
        )

        # --- Compute Sersic profile
        sersic_bn = 2 * sersic_n - 1.0/3.0 + 4.0/(405 * sersic_n)
        sersic_Ie = sersic_Ipeak * np.exp(-sersic_bn)
        sersic_Re = (
            sersic_Rthresh 
            * (np.log(1.0/sersic_thresh)/sersic_bn)**(-sersic_n)
        )
        sersic_img = sersic_Ie * np.exp(
            -sersic_bn * ((sersic_r / sersic_Re)**(1.0/sersic_n) - 1.0)
        )
        return sersic_img



# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# The whole class is just for convenience and is not necessary, the function
# here provides interpolation for an easy conversion between required S/N
# and the required flux-to-counts conversion factor
class ShotNoise:
    def __init__(self, snr, count_factor):
        self.snr = snr
        self.count_factor = count_factor



    # ----------
    # Using interpolation, converts S/N to a flux-to-counts factor based on
    # pre-calculated values
    def get_CountFactor(self, get_snr):
        return np.interp(get_snr, self.snr, self.count_factor)
    


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Class representing the on-sky motion model, uses proper motion derived
# from the barycentric frame of reverence and introduces parallax by 
# taking into account the Solar System orbit of the observer
class OnSky:
    def __init__(self, ra, dec, plx, pmra, pmdec, t_ini, t_fin, t_step):
        self.timesFloat = np.arange(t_ini, t_fin + 0.5*t_step, t_step)
        self.times = Time(self.timesFloat, format='decimalyear')
        self.ra_ini = ra
        self.dec_ini = dec
        self.ra = []
        self.dec = []
        self.plx = plx
        self.pmra = pmra
        self.pmdec = pmdec
        self.pixel_scale_x = 31.0/np.cos(np.radians(dec))   # mas/px
        self.pixel_scale_y = 31.0                           # mas/px
        self.delta_ra = []
        self.delta_dec = []



    # ----------
    # Based on the astrometric setup, generates an on-sky motion
    # trajectory that can be used for further analysis
    def generate_OnSkyMotion(self):
        # --- Reference epoch
        gen_c0 = SkyCoord(
            ra = self.ra_ini * u.deg,
            dec = self.dec_ini * u.deg,
            distance = (1000.0 / self.plx) * u.pc,
            pm_ra_cosdec = self.pmra * u.mas/u.yr,
            pm_dec = self.pmdec * u.mas/u.yr,
            obstime = self.times[0],
            frame = 'icrs'
        )
        
        # --- Propagate proper motion
        gen_cc = gen_c0.apply_space_motion(new_obstime=self.times)

        # --- Add parallax effect (Earth reference frame)
        with solar_system_ephemeris.set('builtin'):
            for t, c in zip(self.times, gen_cc):
                # --- Star's barycentric position vector
                star_vec = c.cartesian.xyz.to(u.au)

                # --- Earth barycentric position
                earth_vec = get_body_barycentric('earth', t).xyz.to(u.au)

                # --- Apparent geocentric direction
                apparent_vec = star_vec - earth_vec
                apparent = SkyCoord(
                    CartesianRepresentation(apparent_vec),
                    frame='icrs'
                )
                self.ra.append(apparent.ra.deg)
                self.dec.append(apparent.dec.deg)

        # --- Store the individual coordinate offsets
        gen_ra_diff = []
        gen_dec_diff = []
        for gen_i in range(1, len(self.ra)):
            gen_ra_diff.append(
                (self.ra[gen_i] - self.ra[gen_i - 1]) * (3.6e6)
            )
            gen_dec_diff.append(
                (self.dec[gen_i] - self.dec[gen_i - 1]) * (3.6e6)
            )
        self.delta_ra = 0 + np.array(gen_ra_diff)
        self.delta_dec = 0 + np.array(gen_dec_diff)
    


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
class AstroScene:
    # ----------
    # This is the primary class of the code, it contains information about
    # the scene, including all images, astrometric parameters, and functions
    # used to generate observed images (including PSF convolution and noise)
    def __init__(self, img, ra, dec, plx, pmra, pmdec, t_ini, t_fin, t_step,
                 PSF_directory='', background_flux=0.15):
        
        # --- Initialise cloud image
        self.cloud_img = np.asarray(img, dtype=float)
        self.cloud_img -= np.nanmin(self.cloud_img)
        self.cloud_img += np.nanmax(self.cloud_img) * background_flux
        self.cloud_img /= np.nanmax(self.cloud_img)
        self.cloud_epoch_img = [self.cloud_img]

        # --- Initialise galaxy image
        self.galaxies = Galaxies()
        self.galax_img = np.zeros_like(self.cloud_img)

        # --- Initialise noise
        self.noise = ShotNoise(None, None)
        self.analyse_Noise()

        # --- Initialise scene image
        self.scene_img = None

        # --- Initialise PSFs
        self.psf = PSF(PSF_directory)

        # --- Initialise astrometry
        self.astrometry = OnSky(
            ra,
            dec,
            plx,
            pmra,
            pmdec,
            t_ini,
            t_fin,
            t_step
        )



    # ----------
    # Analyses the cloud image and provides flux-to-counts conversion
    # factors together with measured signal-to-noise, useful for the
    # simulations, the arrays are later used together with interpolation
    def analyse_Noise(self, log_min=0.5, log_max=6.1, log_step=0.1):

        # --- Assume maximum photon count
        log_peak_photons = np.arange(log_min, log_max, log_step)
        analyse_log_peak = []
        analyse_snr = []
        for log_peak in log_peak_photons:

            # --- Convert flux to expected photon counts
            expected_counts = self.cloud_img * 10.0**log_peak

            # --- Apply Poisson (shot) noise
            noisy_counts = np.random.poisson(expected_counts)

            # --- Define S/N as the sqrt of mean expected counts / mean noise
            analyse_log_peak.append(10.0**log_peak)
            analyse_snr.append(np.sqrt(
                np.mean(expected_counts**2) 
                / np.mean((noisy_counts-expected_counts)**2)
            ))
        self.noise.snr = np.array(analyse_snr)
        self.noise.count_factor = np.array(analyse_log_peak)



    # ----------
    # Offsets the position of the cloud image using the specified
    # offset in world coordinates
    def generate_OffsetCloud(self):
        for gen_i in range(len(self.astrometry.delta_ra)):
            gen_img = shift(
                self.cloud_epoch_img[0],
                shift=(
                    np.sum(self.astrometry.delta_dec[:gen_i+1])
                    / self.astrometry.pixel_scale_y,
                    np.sum(self.astrometry.delta_ra[:gen_i+1])
                    / self.astrometry.pixel_scale_x
                ),
                order=3,
                mode='reflect'
            )
            self.cloud_epoch_img.append(gen_img)



    # ----------
    # Resets the galaxies image and galaxies class
    def reset_Galaxies(self):
        self.galaxies = Galaxies()
        self.galax_img = np.zeros_like(self.cloud_img)



    # ----------
    # Generates n-galaxies and builds a static galaxy image
    def generate_Galaxy(self, gen_n_galaxies, gen_avoidance=3, gen_cut=0):
        self.galaxies.generate_Galaxies(
            self.cloud_img,
            gen_n_galaxies,
            gen_avoidance,
            gen_cut
        )
        self.galax_img = np.sum(np.array(self.galaxies.img), axis=0)



    # ----------
    # Adds a displacement field to the scene image, based on an
    # isotropic random field convolved with a Gaussian filter
    def generate_Distortion(self, gen_img, displace_amp, corr_scale):
        
        # --- Generated displacement vectors for each pixel
        gen_ny, gen_nx = gen_img.shape
        gen_ddx = (displace_amp * (2 * np.random.rand(gen_ny, gen_nx) - 1))
        gen_ddy = displace_amp * (2 * np.random.rand(gen_ny, gen_nx) - 1)

        # --- Convolve the displacement vectors with a Gaussian filter
        gen_ddx = gaussian_filter(gen_ddx, sigma=corr_scale)
        gen_ddy = gaussian_filter(gen_ddy, sigma=corr_scale)

        # --- Renormalise to the maximum required displacement amplitude
        gen_norm = np.max(np.sqrt(gen_ddx**2 + gen_ddy**2))
        gen_ddx *= displace_amp / gen_norm
        gen_ddy *= displace_amp / gen_norm

        # --- Generate distorted image
        gen_y, gen_x = np.indices(gen_img.shape)
        gen_coords = [gen_y + gen_ddy, gen_x + gen_ddx]
        self.scene_img = map_coordinates(
            gen_img,
            gen_coords,
            order=3,
            mode='reflect'
        )
        return gen_coords



    # ----------
    # Simulates a pointing offset by shifting the image in a given
    # direction (direction in deg)
    def generate_PointingOffset(self, gen_img, pointing_offset,
                                offset_direction):
        ddx = pointing_offset * np.cos(np.radians(offset_direction))
        ddy = pointing_offset * np.sin(np.radians(offset_direction))
        self.scene_img = shift(
            gen_img,
            shift=(ddy, ddx),
            order=3,
            mode='reflect'
        )



    # ----------
    # Convolves the input image with the input PSF
    def convolve_PSF(self, conv_img, conv_PSF):
        shifted_conv_PSF = shift(
            conv_PSF,
            shift=(-0.5, -0.5),
            order=3,
            mode='reflect'
        )
        self.scene_img = fftconvolve(conv_img, shifted_conv_PSF, mode='same')



    # ----------
    # Starts from a flux-image, converts to a counts-image based on the
    # required S/N, and add Poisson noise; returns both the noisy and the
    # pure (expected counts) images
    def generate_NoisyImage(self, gen_snr):
        if (self.scene_img is None):
            self.scene_img = (self.cloud_img + self.galax_img)
            print(
                'Warning: PSF convolution not applied, '
                'scene image set to default cloud + galaxies.'
            )

        # --- Convert intensity to expected photon counts
        expected_counts = self.scene_img * self.noise.get_CountFactor(gen_snr)

        # --- Apply Poisson (shot) noise
        return np.random.poisson(expected_counts), expected_counts
    


















# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------
# Setup
PATH_SAVE = 'Simulation_Results/'
PATH_PSF = 'Simulation_PSFsConvolution/'
PATH_MODEL = 'Simulation_CloudModels/'
warnings.filterwarnings('ignore')
extensive_save = False   # if True, saves sim.images alongside parameters
os.makedirs(PATH_SAVE, exist_ok=True)
os.makedirs(PATH_SAVE.replace('/', '_Fitting/'), exist_ok=True)


# ----------------------------
# List of simulation parameters
# --- List of true astrometric values: RA, DEC, PLX, PMRA, PMDEC
astro_refs = [[167.475410, -76.516372, 5.26, -22.6, 0.4]]

# --- Name of the simulated cloud
astro_name = 'ChamI'

# --- List of time intervals (yr)
time_interval = [20.0/365.25, 50.0/365.25, 80.0/365.25]

# --- List of S/N value
signal_to_noise = [8, 13, 18, 25]

# --- List of displacement amplitudes (px)
sigma_dist = [0.03, 0.10, 0.30]

# --- List of displacement correlation scales (px)
sigma_corr = [50.0, 100.0, 300.0]

# --- List of pointing offsets (px)
point_offset = [3.23]

# --- List of cloud models
cloud_model = ['EarthCirr1', 'EarthCirr2', 'EarthCuni1']

# --- PSF model
PSF_model = 'F090W'

# --- Number of simulations per set of parameters
N_random = 30

# --- Target visibility window (start day-month, end day-month)
obs_window = [[4,2], [1,9]]

# --- Beginning and end of observations (yr)
obs_start = 2022.0
obs_end = 2027.0

# --- Avoidance factor (unitless) and edge cutoff (px)
avoidance = 6
cut = 15



# ----------------------------
# Simulation loop
for dt, SNR, dist, corr, off, cloud, astro_ref in product(
    time_interval,
    signal_to_noise,
    sigma_dist,
    sigma_corr,
    point_offset,
    cloud_model,
    astro_refs
):

    # --- Not required
    print('--------------------------')
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print([cloud, PSF_model, dt, SNR, off, dist, corr])

    # --- Initialise scene
    img = fits.open('%s%s.fits' % (PATH_MODEL, cloud))[0].data
    scene = AstroScene(
        img,
        *astro_ref,
        obs_start,
        obs_end,
        dt,
        PSF_directory=PATH_PSF
    )

    # --- Generate true on-sky motion
    scene.astrometry.generate_OnSkyMotion()
    scene.generate_OffsetCloud()

    # --- Run N_random randomised images, given the same set of params
    i_rand = 0
    while (i_rand < N_random):
        try:
            # ----------------------------
            # Simulate observations
            # ----------------------------
            # --- Generate galaxies for this iteration
            scene.reset_Galaxies()
            scene.generate_Galaxy(5, gen_avoidance=avoidance, gen_cut=cut)
            scene.galaxies.offsets = []
            scene.galaxies.thetas = []

            # --- Generate observations within the visibility window
            images = []
            pures = []
            distortions = []
            times = scene.astrometry.timesFloat + 0
            phase_1 = year_fraction(*obs_window[0])
            phase_2 = year_fraction(*obs_window[1])
            if (phase_1 < phase_2):
                tmask = ((times-np.floor(times)>phase_1)
                         & (times-np.floor(times)<phase_2))
            else:
                tmask = ((times-np.floor(times)>phase_1)
                         | (times-np.floor(times)<phase_2))
            for i in range(len(scene.cloud_epoch_img)):
                if tmask[i]:
                    scene.galaxies.thetas.append(360 * np.random.random())
                    scene.galaxies.offsets.append(0.0 + off)
                    #scene.scene_img = (
                    #    scene.cloud_epoch_img[i] 
                    #    + scene.galax_img
                    #)
                    distortions.append(scene.generate_Distortion(
                        scene.cloud_epoch_img[i] + scene.galax_img,
                        dist,
                        corr
                    ))
                    scene.generate_PointingOffset(
                        scene.scene_img,
                        scene.galaxies.offsets[-1],
                        scene.galaxies.thetas[-1]
                    )
                    scene.convolve_PSF(scene.scene_img, scene.psf[PSF_model])
                    obs, pur = scene.generate_NoisyImage(SNR)
                    images.append(obs)
                    pures.append(pur)

            # --- Run registration
            true_ra = np.array(scene.astrometry.ra)[tmask]
            true_dec = np.array(scene.astrometry.dec)[tmask]
            true_tt = times[tmask]
            delta_ra = []
            delta_dec = []
            delta_tt = []
            for i in range(len(true_ra)-1):
                delta_ra.append(3.6e6 * (true_ra[i+1] - true_ra[i]))
                delta_dec.append(3.6e6 * (true_dec[i+1] - true_dec[i]))
                delta_tt.append(0.5 * (true_tt[i+1] + true_tt[i]))
            delta_ra = np.array(delta_ra)
            delta_dec = np.array(delta_dec)
            delta_tt = np.array(delta_tt)
            regis = ImgReg()
            #regis.calculate_EpochOffsets(images, scene, cut)
            regis.calculate_EpochOffsets_Fast(images, scene, cut)



            # ----------------------------
            # Save results as a fits file
            # ----------------------------
            if extensive_save:
                primary_hdu = fits.PrimaryHDU(scene.cloud_img)
            else:
                primary_hdu = fits.PrimaryHDU()
            primary_hdu.header['CLDMODEL'] = cloud
            primary_hdu.header['PSFMODEL'] = PSF_model
            primary_hdu.header['REF_RA'] = astro_ref[0]
            primary_hdu.header['REF_DE'] = astro_ref[1]
            primary_hdu.header['REF_PLX'] = astro_ref[2]
            primary_hdu.header['REF_PMRA'] = astro_ref[3]
            primary_hdu.header['REF_PMDE'] = astro_ref[4]
            primary_hdu.header['OBSSTEP'] = dt
            primary_hdu.header['OBSSTART'] = obs_start
            primary_hdu.header['OBSEND'] = obs_end
            primary_hdu.header['WINSTART'] = str(obs_window[0])
            primary_hdu.header['WINEND'] = str(obs_window[1])
            primary_hdu.header['SIMSNR'] = SNR
            primary_hdu.header['POINTOFF'] = off
            primary_hdu.header['SIGDIS'] = dist
            primary_hdu.header['SIGCOR'] = corr
            primary_hdu.header['NRANDOM'] = N_random
            primary_hdu.header['AVOIDANC'] = avoidance


            # ----------------------------
            # --- HDU containing measured and true positional offsets
            cols = [
                fits.Column(
                    name='TIME',
                    array=delta_tt,
                    format='E',
                    unit='yr'
                ),
                fits.Column(
                    name='DRA_MEASURED',
                    array=np.array(regis.measured_delta_ra),
                    format='E',
                    unit='mas'
                ),
                fits.Column(
                    name='DDEC_MEASURED',
                    array=np.array(regis.measured_delta_dec),
                    format='E',
                    unit='mas'
                ),
                fits.Column(
                    name='DRA_TRUE',
                    array=delta_ra,
                    format='E',
                    unit='mas'
                ),
                fits.Column(
                    name='DDEC_TRUE',
                    array=delta_dec,
                    format='E',
                    unit='mas'
                ),
            ]
            delta_hdu = fits.BinTableHDU.from_columns(
                cols,
                name='DELTA_CURVE'
            )


            # ----------------------------
            # --- Pointing offset HDU
            cols = [
                fits.Column(
                    name='TIME',
                    array=true_tt,
                    format='E',
                    unit='yr'
                ),
                fits.Column(
                    name='OFFSET',
                    array=np.array(scene.galaxies.offsets),
                    format='E',
                    unit='px'
                ),
                fits.Column(
                    name='DIRECTION',
                    array=np.array(scene.galaxies.thetas),
                    format='E',
                    unit='deg'
                ),
            ]
            pointing_hdu = fits.BinTableHDU.from_columns(
                cols,
                name='POINTING'
            )


            # ----------------------------
            # --- Galaxy HDU containing params of galaxies
            cols = [
                fits.Column(
                    name='POS_X',
                    array=np.array(scene.galaxies.pos_x),
                    format='E',
                    unit='px'
                ),
                fits.Column(
                    name='POS_Y',
                    array=np.array(scene.galaxies.pos_y),
                    format='E',
                    unit='px'
                ),
                fits.Column(
                    name='FLUX',
                    array=np.array(scene.galaxies.flux),
                    format='E',
                    unit=''
                ),
                fits.Column(
                    name='RADIUS',
                    array=np.array(scene.galaxies.radius),
                    format='E',
                    unit='px'
                ),
                fits.Column(
                    name='SERSIC_N',
                    array=np.array(scene.galaxies.sersic_n),
                    format='E',
                    unit=''
                ),
                fits.Column(
                    name='INCLINATION',
                    array=np.array(scene.galaxies.inclin),
                    format='E',
                    unit='deg'
                ),
                fits.Column(
                    name='PA',
                    array=np.array(scene.galaxies.PA),
                    format='E',
                    unit='deg'
                ),
            ]
            galaxy_param_hdu = fits.BinTableHDU.from_columns(
                cols,
                name='GALAXY_PARAMETERS'
            )


            # ----------------------------
            # --- PSF HDU
            psf_hdu = fits.ImageHDU(
                scene.psf[PSF_model],
                name='PSF_IMAGE'
            )


            # ----------------------------
            # --- Simulation images and their HDUs
            if extensive_save:
                galaxy_hdu = fits.ImageHDU(
                    scene.galax_img,
                    name='GALAXY_IMAGE'
                )

                observed_images = np.array(images).astype(np.float32)
                observed_hdu = fits.ImageHDU(
                    observed_images,
                    name='OBSERVED_IMAGES'
                )
                
                pure_images = np.array(pures).astype(np.float32)
                pure_hdu = fits.ImageHDU(
                    pure_images,
                    name='PURE_IMAGES'
                )

                dist_images = np.array(distortions).astype(np.float32)
                dist_hdu = fits.ImageHDU(
                    dist_images,
                    name='DISTORTION_IMAGES'
                )


            # ----------------------------
            # Generates a list of HDUs, images + params or only params
            if extensive_save:
                hdul = fits.HDUList([
                    primary_hdu,
                    delta_hdu,
                    pointing_hdu,
                    galaxy_hdu,
                    galaxy_param_hdu,
                    psf_hdu,
                    observed_hdu,
                    pure_hdu,
                    dist_hdu,
                ])
            else:
                hdul = fits.HDUList([
                    primary_hdu,
                    delta_hdu,
                    pointing_hdu,
                    # ... galaxy_hdu,
                    galaxy_param_hdu,
                    # ... psf_hdu,
                    # ... observed_hdu,
                    # ... pure_hdu,
                    # ... dist_hdu,
                ])


            # ----------------------------
            # --- Save the HDU list to a fits file
            hdul.writeto('%s%s_%s_%s_%s_%s_%s_%s_%s_IT%d.fits' % (
                PATH_SAVE,
                astro_name,
                cloud,
                PSF_model,
                '%.2f' % (dt),
                str(SNR),
                str(off),
                str(dist),
                str(corr),
                i_rand+1
            ), overwrite=True)


            # ----------------------------
            # --- Next iteration of randomised images (same params)
            i_rand += 1

        except ValueError as err_msg:
            if 'to fit a 2D Gaussian' in str(err_msg):
                # This can happen when a galaxy is too non-ideal for
                # the 2D-gauss fitting, just ignore and try again
                pass
            else:
                raise