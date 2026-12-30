# Data and code for the distance scale and missing mass of galaxy clusters in MOND

This repository contains the data and the code of the Letter

> F. R. Villatoro, "The missing mass of galaxy clusters in MOND depends on the distance scale",

which comments on

> F. Combes, "Modified Newtonian Dynamics and galaxy clusters", *Proc. Natl. Acad. Sci. U.S.A.* **123**, e2630246123 (2026), https://doi.org/10.1073/pnas.2630246123 (called "the article" below).

The programs reproduce the masses plotted in the article for the 106 clusters of the extended HIFLUGCS sample, repeat the calculation with another Hubble constant, and compute every number and the figure of the Letter.

## Use

Python 3.10 or later is needed.

```
pip install -r requirements.txt
python reproduce.py      # prints every number and compares it with the Letter
python make_figure.py    # writes fig1_left.pdf and fig1_right.pdf
```

Both programs run in a few seconds.

## Contents

| File | Content |
|---|---|
| `clusters.py` | Gas model, Newtonian, MOND and visible masses |
| `reproduce.py` | Numbers of the Letter |
| `make_figure.py` | Figure of the Letter |
| `read_published_figures.py` | Reads the curves and symbols of Figs. 2 and 3 from the PDF of the article |
| `data/hiflugcs.csv` | Cluster catalogue |
| `data/published_fig2.csv` | Curves of Fig. 2 of the article |
| `data/published_fig3.csv` | Symbols of Fig. 3 of the article, as decimal logarithms of the masses in solar masses |

## Data

**Catalogue.** `data/hiflugcs.csv` is taken from Tables 1 to 5 of Y. Chen et al., *Astron. Astrophys.* **466**, 805 (2007), https://doi.org/10.1051/0004-6361:20066471, as given in arXiv:astro-ph/0702482. All values are for a Hubble constant of 50 km/s/Mpc, a matter density of 1 and no cosmological constant. The columns are the redshift, the temperature of the hot component, the single beta model (exponent, core radius and central electron density), the mass deposition rate, the total mass and radius for a mean density of 500 times the critical one, the gas fraction and gas mass inside that radius, and, for 49 clusters, the amplitudes, exponents and core radii of the double beta model.

**Published values.** The figures of the journal PDF are vector graphics. `read_published_figures.py` reads the coordinates of the curves and symbols from the PDF and converts them with the tick marks of the axes. The PDF is not included. After downloading it from the journal, the two files are obtained again with

```
python read_published_figures.py pnas.2630246123.pdf
```

Fig. 3 of the article has a symbol for the MOND mass in 104 of the 106 clusters.

## Calculation

The class `Analysis` in `clusters.py` collects the choices of each version of the calculation. Its default values reproduce the published MOND, visible and missing masses of all the clusters within 5%. They are the following.

1. The catalogue values are used as given, without conversion to another Hubble constant.
2. In the double beta models, the squared central densities are proportional to the surface brightness amplitudes. The projection of a beta model also gives a factor equal to the core radius and a factor that depends on the exponent, which are included with `projection=True`.
3. The Newtonian mass is 0.975 times the hydrostatic mass of an isothermal gas. In clusters with a positive mass deposition rate it is multiplied by r/(24 kpc) inside 24 kpc.
4. The MOND mass follows from the radial acceleration relation with an acceleration constant of 3500 (km/s)²/kpc, which is 1.13 × 10⁻¹⁰ m/s².
5. The gas density is 1.10 proton masses per electron.
6. The stellar fraction of Eq. 10 of the article multiplies the gas mass. With `stars_of_total=True` it multiplies the total mass.
7. The central galaxy of Eq. 11 has a Hernquist profile with a half-mass radius of 0.05 R500.
8. Four clusters need inputs that differ from the catalogue: 2A0335 (exponent 0.615), A1736 (exponent 0.642), A0119 (central density 0.0010 cm⁻³) and M49 (exponent 0.542, core radius 15.5 kpc).

The missing mass is the maximum of the cumulative difference between the MOND and the visible mass, as in the article.

The function `corrected(H0)` uses the catalogue inputs, the projection factors, the stellar fraction of the total mass, no temperature gradient, an acceleration constant of 1.2 × 10⁻¹⁰ m/s² and a gas density of 1.169 proton masses per electron, the composition assumed in the catalogue. Distances are converted at fixed angular size and temperature to a flat universe with a matter density of 0.3.

## License

The code is distributed under the MIT License. The numerical values in `data/` come from the publications cited above, which should be cited when they are used.
