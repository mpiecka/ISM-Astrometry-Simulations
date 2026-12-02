# Adapted by Miki, in part from this tutorial from Anthony Brown:
# https://github.com/agabrown/astrometry-inference-tutorials/blob/master/luminosity-calibration/DemoNegativeParallax.ipynb
# Slightly modified by Martin to include reference positions as free parameters
# Modyfied again by Miki in order to create astrometric solutions from differential positions and not from positions themselves.
# Good code damaged by Martin to slightly improve runtime and work without argparse.
import os
import zipfile
import warnings
import numpy as np
import pandas as pd
from io import BytesIO
from astropy.io import fits
from erfa import ErfaWarning
from astropy import constants
from astropy.time import Time
import matplotlib.pyplot as plt
from astropy.table import Table
from scipy.linalg import lstsq, inv
from scipy.stats import uniform, norm
import matplotlib.gridspec as gridspec
from pygaia.astrometry.vectorastrometry import astrometry_to_phase_space
from astropy.coordinates import get_body_barycentric, solar_system_ephemeris
from pygaia.astrometry.coordinates import CoordinateTransformation, Transformations

pathfile = os.path.dirname(__file__)
os.chdir(pathfile)
warnings.filterwarnings('ignore', category = ErfaWarning)
plt.rcParams['text.usetex'] = True


def dataframe_to_fits(df, name):
    '''
    Convert a Pandas DataFrame into a FITS file.
    '''
    t = Table.from_pandas(df)
    t.write(name, format = 'fits', overwrite = True)


def ephemeris_earth(t):
    """
    Compute the barycentric position of the Earth at times t using
    astropy's built-in ephemeris (JPL DE430).

    Parameters
    ----------
    t : float or array of float
        Times in Julian years (e.g. 2022.5).

    Returns
    -------
    bO : ndarray, shape (3, N)
        Cartesian ICRS barycentric position of the Earth in AU.
        bO[0] = x, bO[1] = y, bO[2] = z.
    """
    # Covert times to astropy's Time format
    times = Time(t, format = 'decimalyear')

    # Get Earth's barycentric position from the JPL ephemeris
    with solar_system_ephemeris.set('builtin'):
        earth_pos = get_body_barycentric('earth', times)

    # Extract barycentric position vector of Earth
    b_x = earth_pos.x.to('AU').value
    b_y = earth_pos.y.to('AU').value
    b_z = earth_pos.z.to('AU').value
    return np.vstack([b_x, b_y, b_z])


def calc_epochpos_topocentric(alpha, delta, parallax, mura, mudec, vrad, t, refepoch, ephem = ephemeris_earth, eqMat = False):
    """
    For each observation epoch calculate the topocentric positions delta_alpha*cos(delta) and
    delta_delta given the astrometric parameters of a source, the observation times, and the
    ephemeris (in the BCRS) for the observer.

    Parameters
    ----------
    alpha : float
        Right ascension at reference epoch (radians)
    delta : float
        Declination at reference epoch (radians)
    parallax : float
        Parallax (mas), negative values allowed
    mura : float
        Proper motion in right ascension, including cos(delta) factor (mas/yr)
    mudec : float
        Proper motion in declination (mas/yr)
    vrad : float
        Radial velocity (km/s)
    t : float array
        Observation times (Julian year)
    refepoch : float
        Reference epoch (Julian year)
    ephem : function
        Funtion providing the observer's ephemeris in BCRS at times t (units of AU)

    Keywords
    --------
    eqMat : boolean
        If True return the equations matrix for solving for proper motion and parallax from a
        set of observations (simplified: ignores radial motion effect and assumes perfectly known
        observation times and a perfectly known position at the reference epoch).

    Returns
    -------
    Arrays delta_alpha* and delta_delta (local plane coordinates with respect to (alpha, delta)).
    """
    mastorad = np.pi/(180*3600*1000)

    if parallax < 0:
        signparallax = 1
    else:
        signparallax = -1

    # Phase space coordinates at reference epoch. Ignore light travel time from source to observer and take the
    # absolute value of the parallax in order to handle negative parallaxes according to the interpretation that
    # the observer's orbit is then going the other way around the sun.
    bS_x, bS_y, bS_z, vS_x, vS_y, vS_z = astrometry_to_phase_space(alpha, delta, np.abs(parallax), mura, mudec, vrad)

    # Normal triad, defined at the reference epoch.
    p = np.array([-np.sin(alpha), np.cos(alpha), 0.0])
    q = np.array([-np.sin(delta)*np.cos(alpha), -np.sin(delta)*np.sin(alpha), np.cos(delta)])
    r = np.array([np.cos(delta)*np.cos(alpha), np.cos(delta)*np.sin(alpha), np.sin(delta)])

    # Calculate observer's ephemeris.
    bO_bcrs = ephem(t)

    au_in_meter = 149597870700.0 # Astronomical Unit in meter, IAU constant and defining length
    julian_year_seconds = 365.25*86400.0 # Number of seconds in Julian year
    parsec = au_in_meter*180*3600/np.pi # Definition of parsec

    # Include the Roemer delay, take units into account.
    tB = t+np.dot(r, bO_bcrs)*au_in_meter/constants.c.value/julian_year_seconds

    # Phase space coordinates for the observation times.
    bS_bcrs = np.zeros((3,t.size))
    bS_bcrs[0,:] = bS_x+vS_x*(tB-refepoch)*(1000*julian_year_seconds/parsec)
    bS_bcrs[1,:] = bS_y+vS_y*(tB-refepoch)*(1000*julian_year_seconds/parsec)
    bS_bcrs[2,:] = bS_z+vS_z*(tB-refepoch)*(1000*julian_year_seconds/parsec)

    uO = bS_bcrs + signparallax * bO_bcrs*au_in_meter/parsec
    alpha_obs = np.arctan2(uO[1,:], uO[0,:])
    indices = (alpha_obs<0)
    alpha_obs[indices] = alpha_obs[indices]+2*np.pi
    delta_obs = np.arctan2(uO[2,:], np.sqrt(uO[0,:]**2+uO[1,:]**2))

    # Calculate the difference between the observed direction to the source at time t and the coordinate direction
    # with respect to the solar system barycentre at the reference epoch (alpha, delta).
    delta_alpha = (alpha_obs - alpha)*np.cos(delta_obs)/mastorad
    delta_delta = (delta_obs - delta)/mastorad

    if eqMat:
        nobs = t.size
        A = np.zeros((2*nobs,3))
        A[0:nobs,0] = -np.dot(p,bO_bcrs)
        A[nobs:2*nobs,0] = -np.dot(q,bO_bcrs)
        A[0:nobs,1] = (tB-refepoch)
        A[nobs:2*nobs,2] = (tB-refepoch)
        return delta_alpha, delta_delta, A
    else:
        return delta_alpha, delta_delta


def fit_astrometry_differential(t1, t2, delta_ra_obs, delta_dec_obs,
                                ra_rad, dec_rad, sigma_shift_ra, sigma_shift_dec,
                                ephem = ephemeris_earth,
                                consider_correlation = True):
    """
    Fit parallax and proper motion from pairwise ISM image-registration
    offsets using Generalized Least Squares (GLS).

    When consider_correlation = True, accounts for the tridiagonal covariance
    structure arising from shared images in consecutive pairs.

    Parameters
    ----------
    t1, t2 : array-like, shape (M,)
        First and second epoch of every image pair [decimal year].

    delta_ra_obs, delta_dec_obs : array-like, shape (M,)
        Measured RA* and DEC offsets from image registration [mas].
        Convention: image(t2) − image(t1).

    ra_rad, dec_rad : float
        Approximate sky position of the ISM cloud [rad].

    sigma_shift_ra, sigma_shift_dec : float
        Uncertainty in positional shift.
        The uncertainty in image position is a factor of sqrt(2) less than this.

    ephem : callable
        Ephemeris function.

    consider_correlation : bool
        If True, use the tridiagonal covariance matrix for
        consecutive pairs. If False, assume independent shifts
        (diagonal covariance, equivalent to OLS with sigma_shift
        = sqrt(2) * sigma_image).

    Returns
    -------
    params : ndarray, shape (3,)
        Fitted [parallax (mas), mu_alpha* (mas/yr), mu_delta (mas/yr)].

    cov : ndarray, shape (3, 3)
        Covariance matrix of the fitted parameters.

    chi2_red : float
        Reduced chi-squared of the fit.
    """
    sigma_image_ra = sigma_shift_ra/np.sqrt(2)    # mas (uncertainty in image position)
    sigma_image_dec = sigma_shift_dec/np.sqrt(2)  # mas (uncertainty in image position)

    npairs = len(t1)

    # Normal triad at the cloud direction
    p = np.array([-np.sin(ra_rad),
                  +np.cos(ra_rad),
                   0.0])
    q = np.array([-np.sin(dec_rad)*np.cos(ra_rad),
                  -np.sin(dec_rad)*np.sin(ra_rad),
                  +np.cos(dec_rad)])

    # Observer ephemeris at both epochs of every pair
    bO1 = ephem(t1)        # shape (3, npairs), units: AU
    bO2 = ephem(t2)        # shape (3, npairs), units: AU
    dbO = bO2-bO1          # Differential barycentric position

    # Differential parallax factors [AU]
    dPi_ra  = -(p @ dbO)   # shape (npairs,)
    dPi_dec = -(q @ dbO)   # shape (npairs,)

    # Time baselines [yr]
    dt = t2-t1             # shape (npairs,)

    # Design matrix (2M rows × 3 columns)
    # columns: [parallax, μ_α*, μ_δ]
    A = np.zeros((2*npairs, 3))

    # RA block (rows 0 … M-1)
    A[:npairs, 0] = dPi_ra          # multiplicative factor for the parallax
    A[:npairs, 1] = dt              # multiplicative factor for the proper motion RA

    # DEC block (rows M … 2M-1)
    A[npairs:, 0] = dPi_dec         # multiplicative factor for the parallax  (at the end of the same column!)
    A[npairs:, 2] = dt              # multiplicative factor for the proper motion DEC

    # Observation vector
    y = np.concatenate([delta_ra_obs, delta_dec_obs])

    # Build covariance matrix
    if consider_correlation:
        # Tridiagonal covariance for consecutive shifts
        # C[i,i] = 2*sigma^2, C[i,i±1] = -sigma^2
        C_ra = np.zeros((npairs, npairs))
        C_dec = np.zeros((npairs, npairs))
        for i in range(npairs):
            C_ra[i, i]  = 2.0*sigma_image_ra**2
            C_dec[i, i] = 2.0*sigma_image_dec**2
            if i > 0:
                C_ra[i, i-1]  = -sigma_image_ra**2
                C_ra[i-1, i]  = -sigma_image_ra**2
                C_dec[i, i-1] = -sigma_image_dec**2
                C_dec[i-1, i] = -sigma_image_dec**2
        # Full block-diagonal covariance (2M × 2M)
        C_full = np.zeros((2*npairs, 2*npairs))
        C_full[:npairs, :npairs] = C_ra
        C_full[npairs:, npairs:] = C_dec
    else:
        # Diagonal: each shift has variance 2*sigma_image^2
        diag = np.concatenate([np.full(npairs, sigma_shift_ra**2),
                               np.full(npairs, sigma_shift_dec**2)])
        C_full = np.diag(diag)

    # Least-squares solution with covariance
    C_inv = inv(C_full)
    AtCinv = A.T @ C_inv
    cov = inv(AtCinv @ A)
    params = cov @ (AtCinv @ y)


    # Reduced chi-squared
    residuals = y-A @ params
    chi2 = residuals @ C_inv @ residuals
    ndof = 2*npairs-3
    chi2_red = chi2/ndof if ndof > 0 else np.nan

    return params, cov, chi2_red


# COMMAND LINE ARGUMENTS
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# Fitting setup
load_folder_name = 'Simulation_Results'
save_folder_name = 'Simulation_Results_Fitting'
meas_unc_ra  = 7.75          # mas
meas_unc_dec = 7.75          # mas
use_correlation = True
verbosity = False
do_plot = False
save_data = 'fits'
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================
# ======================

list_of_filenames = [
    f for f in os.listdir(load_folder_name)
    if os.path.isfile(os.path.join(load_folder_name, f))
    and not f.startswith('.')
]

N_files = len(list_of_filenames)
for ijk in range(N_files):
    print('%d/%d' % (ijk+1, N_files))
    # Create dataframe with simulation results
    fits_file_name = list_of_filenames[ijk] + ''
    fits_file_name = fits_file_name.replace('.fits', '')
    choices = fits_file_name.split('_')
    with fits.open((load_folder_name+'/'+fits_file_name+'.fits')) as hdul:
        data = hdul[1].data
        pointings = hdul[2].data
        df = pd.DataFrame(data.tolist(), columns = data.names)
        dp = pd.DataFrame(pointings.tolist(), columns = pointings.names)
    if verbosity:
        print('\n'*2+'  Analysing simulation file:\n  '+fits_file_name+'.fits'+'\n'*2)


    # COMPUTING THE ASTROMETRIC SOLUTION
    # ==================================
    # Cloud parameters:
    ra_ref = np.deg2rad(hdul[0].header['REF_RA'])           # rad
    dec_ref = np.deg2rad(hdul[0].header['REF_DE'])          # rad
    plx_ref = hdul[0].header['REF_PLX']                     # mas
    pmra_ref = hdul[0].header['REF_PMRA']                   # mas/yr
    pmdec_ref = hdul[0].header['REF_PMDE']                  # mas/yr

    # Simulated observational data:
    times = dp['TIME'].values  # All epochs for the pointings (27 values)
    t1 = times[:-1]            # epochs of the first image in each pair (26 values)
    t2 = times[1:]             # epochs of the second image in each pair (26 values)
    delta_ra_true = df['DRA_TRUE'].values*np.cos(dec_ref)    # Correcting the simulated data from ra to ra* = ra*cos(dec)
    delta_dec_true = df['DDEC_TRUE'].values
    delta_ra_obs = df['DRA_MEASURED'].values*np.cos(dec_ref) # Correcting the simulated data from ra to ra* = ra*cos(dec)
    delta_dec_obs = df['DDEC_MEASURED'].values

    # Least-squares fitting of the differential astrometry
    params, cov, xisq = fit_astrometry_differential(t1, t2, delta_ra_obs, delta_dec_obs,
                                                    ra_ref, dec_ref, meas_unc_ra, meas_unc_dec,
                                                    consider_correlation = use_correlation)
    errs = np.sqrt(np.diag(cov))
    plx_pmra_corr  = cov[0, 1]/(errs[0]*errs[1])
    plx_pmdec_corr = cov[0, 2]/(errs[0]*errs[2])
    pmra_pmdec_corr = cov[1, 2]/(errs[1]*errs[2])

    if verbosity:
        print("===============================================")
        print("  Differential astrometric solution")
        print("===============================================")
        print(f"  Parallax (measured) : {params[0]:+8.3f} ± {errs[0]:.3f} mas")
        print(f"  Parallax (true)     : {plx_ref:+8.3f} mas")
        print(f"  Rel. uncertainty    : {100*errs[0]/params[0]:6.1f} %")
        print(f"  Error deviation     : {np.abs(params[0]-plx_ref)/errs[0]:7.2f} sigma\n")
        print(f"  PM_RA (measured)    : {params[1]:+8.3f} ± {errs[1]:.3f} mas/yr")
        print(f"  PM_RA (true)        : {pmra_ref:+8.3f} mas/yr")
        print(f"  Error deviation     : {np.abs(params[1]-pmra_ref)/errs[1]:7.2f} sigma\n")
        print(f"  PM_DEC (measured)   : {params[2]:+8.3f} ± {errs[2]:.3f} mas/yr")
        print(f"  PM_DEC (true)       : {pmdec_ref:+8.3f} mas/yr")
        print(f"  Error deviation     : {np.abs(params[2]-pmdec_ref)/errs[2]:7.2f} sigma")
        print("==============================================="+"\n"*2)




    # SAVE DATA IN TXT FILE:
    # ======================
    results = pd.DataFrame({'File_Name':[fits_file_name+'.fits'],
                            'ISM_Cloud':[choices[0]],
                            'Earth_Cloud':[choices[1]],
                            'PSF':[choices[2]],
                            'Timestep':[float(choices[3])],
                            'Epoch_First':[times[0]],
                            'Epoch_Last':[times[-1]],
                            'Number_Epochs':[int(len(times))],
                            'SNR':[float(choices[4])],
                            'Pointing_offset':[float(choices[5])],
                            'SIG_DIS':[float(choices[6])],
                            'SIG_COR':[float(choices[7])],
                            'Simulation_Num':[int(choices[8].split('IT')[-1])],
                            'ra_ref':[np.rad2deg(ra_ref)],
                            'dec_ref':[np.rad2deg(dec_ref)],
                            'delta_ra_err':[meas_unc_ra],
                            'delta_dec_err':[meas_unc_dec],
                            'plx_true':[plx_ref],
                            'pmra_true':[pmra_ref],
                            'pmdec_true':[pmdec_ref],
                            'plx_fit':[params[0]],
                            'plx_err_fit':[errs[0]],
                            'pmra_fit':[params[1]],
                            'pmra_err_fit':[errs[1]],
                            'pmdec_fit':[params[2]],
                            'pmdec_err_fit':[errs[2]],
                            'plx_pmra_corr':[plx_pmra_corr],
                            'plx_pmdec_corr':[plx_pmdec_corr],
                            'pmra_pmdec_corr':[pmra_pmdec_corr],
                            'reduced_xisq_fit':[xisq]})
    if save_data == 'pkl':
        pkl_file_name = 'Fitted_Solution_'+fits_file_name+'.pkl'
        results.to_pickle(save_folder_name+'/'+pkl_file_name)
        if verbosity:
            print(f'  Results saved as Pandas DataFrame to: {pkl_file_name}'+'\n'*2)
    elif save_data == 'fits':
        new_fits_file_name = 'Fitted_Solution_'+fits_file_name+'.fits'
        dataframe_to_fits(results, save_folder_name+'/'+new_fits_file_name)
        if verbosity:
            print(f'  Results saved as a FITS file to: {new_fits_file_name}'+'\n'*2)



    # CREATE DIFFERENTIAL ASTROMETRIC CURVE FROM ESTIMATED ASTROMETRIC PARAMETERS
    # ===========================================================================
    # Vectors of the tangent plane in the sky
    if do_plot:
        p_vec = np.array([-np.sin(ra_ref), np.cos(ra_ref), 0.0])
        q_vec = np.array([-np.sin(dec_ref)*np.cos(ra_ref),
                        -np.sin(dec_ref)*np.sin(ra_ref),
                            np.cos(dec_ref)])

    # Differential astrometric curves at measurement epochs (true and model)
    if do_plot:
        bO1 = ephemeris_earth(t1)
        bO2 = ephemeris_earth(t2)
        dbO = bO2-bO1
        dPi_ra  = -(p_vec @ dbO)
        dPi_dec = -(q_vec @ dbO)
        dt_pairs = t2-t1
        model_dra  = params[0]*dPi_ra+params[1]*dt_pairs
        model_ddec = params[0]*dPi_dec+params[2]*dt_pairs
        true_dra  = plx_ref*dPi_ra+pmra_ref*dt_pairs      # Created only in orther to check if true_dra == delta_ra_true
        true_ddec = plx_ref*dPi_dec+pmdec_ref*dt_pairs    # Created only in orther to check if true_ddec == delta_dec_true

    # Astrometric smooth absolute curves (true and model)
    if do_plot:
        times_all = np.linspace(times.min(), times.max(), 250)
        ra_true, dec_true = calc_epochpos_topocentric(ra_ref, dec_ref, plx_ref, pmra_ref, pmdec_ref, 0, times_all, times.min())
        ra_model, dec_model = calc_epochpos_topocentric(ra_ref, dec_ref, params[0], params[1], params[2], 0, times_all, times.min())
        # The initial on-sky position is a free parameter for us (since we worked with differential data)
        # so here I'm just aligning the first_epoch coordinates so both curves start from the same point:
        ra_true, dec_true = ra_true-ra_true[0], dec_true-dec_true[0]
        ra_model, dec_model = ra_model-ra_model[0], dec_model-dec_model[0]

    # Astrometric absolute curves at measurement epochs (true, observed and model)
    if do_plot:
        ra_true_epochs = [np.sum(true_dra[:i]) for i in range(len(true_dra)+1)]
        dec_true_epochs = [np.sum(true_ddec[:i]) for i in range(len(true_ddec)+1)]
        ra_obs_epochs = [np.sum(delta_ra_obs[:i]) for i in range(len(delta_ra_obs)+1)]
        dec_obs_epochs = [np.sum(delta_dec_obs[:i]) for i in range(len(delta_dec_obs)+1)]
        ra_model_epochs = [np.sum(model_dra[:i]) for i in range(len(model_dra)+1)]
        dec_model_epochs = [np.sum(model_ddec[:i]) for i in range(len(model_ddec)+1)]


    # PLOTTING SIMULATED DATA
    # =======================
    if do_plot:
        plt.style.use('dark_background')
        t_min, t_max = df['TIME'].values.min(), df['TIME'].values.max()
        t_plot_margin = 0.1
        x_min, x_max = t_min-t_plot_margin, t_max+t_plot_margin
        fig = plt.figure(figsize = (25, 7))
        # fig.suptitle('Simulation identifier: '+fits_file_name, y = 0.95, fontsize = 17)
        gs = gridspec.GridSpec(2, 23, height_ratios = [1, 1], hspace = 0, wspace = 8)
        ax1 = fig.add_subplot(gs[:, :8])
        ax2 = fig.add_subplot(gs[0, 8:21])
        ax3 = fig.add_subplot(gs[1, 8:21])
        ax_info = fig.add_subplot(gs[:, 21:])
        # On-sky astrometric curves Panel
        ax1.plot(ra_true, dec_true, linestyle = '--', linewidth = 1.0, color = 'cyan', alpha = 0.5, zorder = 0)
        ax1.plot(ra_true_epochs, dec_true_epochs, linestyle = '-', linewidth = 1.0, color = 'cyan', zorder = 0)
        ax1.plot(ra_obs_epochs, dec_obs_epochs, linestyle = '-', linewidth = 1.0, color = 'magenta', zorder = 1)
        ax1.plot(ra_model, dec_model, linestyle = '--', linewidth = 1.0, color = 'crimson', alpha = 0.5, zorder = 2)
        ax1.plot(ra_model_epochs, dec_model_epochs, linestyle = '-', linewidth = 1.0, color = 'crimson', zorder = 2)
        ax1.scatter([0, 0], [0, 0], s= 40, color = 'white', zorder = 3, alpha = 0.5)
        ax1.minorticks_on()
        ax1.tick_params(which = 'major', length = 7, width = 1, labelsize = 13)
        ax1.tick_params(which = 'minor', length = 3.5, width = 1)
        ax1.tick_params(axis = 'both', which = 'both', direction = 'in', top = True, left = True, bottom = True, right = True)
        ax1.set_xlabel(r'$\alpha^*-\alpha^*_{ref}$ [mas]', fontsize = 15)
        ax1.set_ylabel(r'$\delta-\delta_{ref}$ [mas]', fontsize = 15)
        ax1.set_title('On-sky astrometric curves', fontsize = 17)
        # DRA Panel
        ax2.plot(df['TIME'], delta_ra_true, linestyle = '-', linewidth = 2, color = 'cyan', zorder = 0)
        ax2.scatter(df['TIME'], delta_ra_obs, s = 18, c = 'magenta', zorder = 1)
        ax2.plot(df['TIME'], model_dra, linestyle = '-', linewidth = 2, color = 'crimson', zorder = 2)
        ax2.minorticks_on()
        ax2.set_xticklabels([])
        ax2.tick_params(which = 'major', length = 7, width = 1, labelsize = 13)
        ax2.tick_params(which = 'minor', length = 3.5, width = 1)
        ax2.tick_params(axis = 'both', which = 'both', direction = 'in', top = True, left = True, bottom = True, right = True)
        ax2.set_xlim(x_min, x_max)
        ax2.set_ylabel(r'$\Delta \alpha^*$ [mas]', fontsize = 15)
        ax2.set_title('Differential astrometry curves', fontsize = 17)
        # DDEC Panel
        ax3.plot(df['TIME'], delta_dec_true, linestyle = '-', linewidth = 2, color = 'cyan', zorder = 0)
        ax3.scatter(df['TIME'], delta_dec_obs, s = 18, c = 'magenta', zorder = 1)
        ax3.plot(df['TIME'], model_ddec, linestyle = '-', linewidth = 2, color = 'crimson', zorder = 2)
        ax3.minorticks_on()
        ax3.tick_params(which = 'major', length = 7, width = 1, labelsize = 13)
        ax3.tick_params(which = 'minor', length = 3.5, width = 1)
        ax3.tick_params(axis = 'both', which = 'both', direction = 'in', top = True, left = True, bottom = True, right = True)
        ax3.set_xlim(x_min, x_max)
        ax3.set_xlabel('Epoch [yr]', fontsize = 15)
        ax3.set_ylabel(r'$\Delta \delta$ [mas]', fontsize = 15)
        # Information middle panel
        ax_info.axis('off')
        # Information: Layout constants
        y = 0.97            # current y position (starts at top)
        x0 = -0.5           # left margin
        dy = 0.033          # vertical step per line
        dy_ul = 0.016       # title → underline gap
        dy_post = 0.04      # underline → first item gap
        dy_sec = 0.05       # extra gap between sections
        x_eq = -0.15        # center of '=' sign
        x_num_r = 0.41      # right edge for right-aligned numbers
        x_unit = 0.42       # left edge for left-aligned units
        # Information: Simulation parameters
        ax_info.text(x0, y, 'Simulation parameters', fontsize = 13, fontweight = 'bold', color = 'white', transform = ax_info.transAxes)
        y -= dy_ul
        ax_info.plot([x0, 0.75], [y, y], '-', color = 'white', lw = 0.7, transform = ax_info.transAxes, clip_on = False)
        y -= dy_post
        sim_items = [f'ISM Cloud: {choices[0]}',
                    f'Earth Cloud: {choices[1]}',
                    f'PSF: {choices[2]}',
                    f'Timestep: {choices[3]} yr',
                    f'SNR: {choices[4]}',
                    f'Pointing offset: {choices[5]} px',
                    r'$\sigma_{\mathrm{DIS}}$: ' + choices[6],
                    r'$\sigma_{\mathrm{COR}}$: ' + choices[7],
                    f'Simulation: ' + choices[8].split('IT')[-1]]
        for item in sim_items:
            ax_info.text(x0, y, item, fontsize = 10, color = 'white', transform = ax_info.transAxes)
            y -= dy
        y -= dy_sec

        # Information: True astrometry
        ax_info.text(x0, y, 'True astrometry', fontsize = 13, fontweight = 'bold', color = 'cyan', transform = ax_info.transAxes)
        y -= dy_ul
        ax_info.plot([x0, 0.60], [y, y], '-', color = 'cyan', lw = 0.7, transform = ax_info.transAxes, clip_on = False)
        y -= dy_post
        true_rows = [(r'$\alpha_{\mathrm{ref}}$', r'$'+f'{np.rad2deg(ra_ref):.3f}'+r'$', r'$^{\circ}$'),
                    (r'$\delta_{\mathrm{ref}}$', r'$'+f'{np.rad2deg(dec_ref):+.3f}'+r'$', r'$^{\circ}$'),
                    (r'$\varpi$', r'$'+f'{plx_ref:.3f}'+r'$', 'mas'),
                    (r'$\mu_{\alpha^*}$', r'$'+f'{pmra_ref:+.3f}'+r'$', 'mas/yr'),
                    (r'$\mu_{\delta}$', r'$'+f'{pmdec_ref:+.3f}'+r'$', 'mas/yr')]
        for sym, num, unit in true_rows:
            ax_info.text(x0, y, sym, fontsize = 11, color = 'cyan', ha = 'left', transform = ax_info.transAxes)
            ax_info.text(x_eq, y, r'$=$', fontsize = 9, color = 'cyan', ha = 'center', transform = ax_info.transAxes)
            ax_info.text(x_num_r, y, num, fontsize = 9, color = 'cyan', ha = 'right', transform = ax_info.transAxes)
            ax_info.text(x_unit, y, unit, fontsize = 9, color = 'cyan', ha = 'left', transform = ax_info.transAxes)
            y -= dy
        y -= dy_sec

        # Information: Fitted astrometry
        ax_info.text(x0, y, 'Fitted astrometry', fontsize =  13, fontweight =  'bold', color =  'crimson', transform =  ax_info.transAxes)
        y -= dy_ul
        ax_info.plot([x0, 0.65], [y, y], '-', color = 'crimson', lw = 0.7, transform = ax_info.transAxes, clip_on = False)
        y -= dy_post
        fit_lines = [r'$\varpi_{\mathrm{fit}}$ = '+f'{params[0]:.3f}'+r' $\pm$ '+f'{errs[0]:.3f} mas',
                    r'$\sigma_\varpi / \varpi$ = '+f'{100*errs[0]/params[0]:.1f}'+r' \%',
                    r'$|\varpi - \varpi_{\mathrm{fit}}| / \sigma_\varpi$ = '+f'{np.abs(params[0]-plx_ref)/errs[0]:.2f}'+r' $\sigma$',
                    r'$\mu_{\alpha^*\!,\,\mathrm{fit}}$ = '+f'{params[1]:+.3f}'+r' $\pm$ '+f'{errs[1]:.3f} mas/yr',
                    r'$|\mu_{\alpha^*} \!-\! \mu_{\alpha^*\!,\,\mathrm{fit}}|'+r' / \sigma_{\mu_{\alpha^*}}$ = '+f'{np.abs(params[1]-pmra_ref)/errs[1]:.2f}'+r' $\sigma$',
                    r'$\mu_{\delta,\,\mathrm{fit}}$ = '+f'{params[2]:+.3f}'+r' $\pm$ '+f'{errs[2]:.3f} mas/yr',
                    r'$|\mu_\delta \!-\! \mu_{\delta,\,\mathrm{fit}}|'+r' / \sigma_{\mu_\delta}$ = '+f'{np.abs(params[2]-pmdec_ref)/errs[2]:.2f}'+r' $\sigma$']
        ax_info.text(x0, y, fit_lines[0], fontsize = 10, color = 'crimson', transform = ax_info.transAxes)
        y -= dy
        ax_info.text(x0, y, fit_lines[1], fontsize = 10, color = 'crimson', transform = ax_info.transAxes)
        y -= dy
        ax_info.text(x0, y, fit_lines[2], fontsize = 10, color = 'crimson', transform = ax_info.transAxes)
        y -= dy+0.02
        ax_info.text(x0, y, fit_lines[3], fontsize = 10, color = 'crimson', transform = ax_info.transAxes)
        y -= dy
        ax_info.text(x0, y, fit_lines[4], fontsize = 10, color = 'crimson', transform = ax_info.transAxes)
        y -= dy+0.02
        ax_info.text(x0, y, fit_lines[5], fontsize = 10, color = 'crimson', transform = ax_info.transAxes)
        y -= dy
        ax_info.text(x0, y, fit_lines[6], fontsize = 10, color = 'crimson', transform = ax_info.transAxes)

        # Save
        plt.savefig(fits_file_name+'.png', format = 'png', dpi = 400)
        plt.close('all')
        if verbosity:
            print(f'  Plot saved to: {fits_file_name}'+'.png'+'\n'*2)