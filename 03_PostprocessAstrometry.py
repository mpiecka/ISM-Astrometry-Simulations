import os
pathfile=os.path.dirname(__file__)
os.chdir(pathfile)
from astropy.table import Table, vstack
from pathlib import Path

# ----------
# Loads individual astrometric solutions and merge them into a single file
folder = Path('Simulation_Results_Fitting')
files = sorted(folder.glob('*.fits'))
tables = [Table.read(f) for f in files]
combined = vstack(tables)
combined.write('astrometry_merged.fits', overwrite=True)