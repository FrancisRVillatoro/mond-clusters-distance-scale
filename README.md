# Data and code for the distance scale and missing mass of galaxy clusters in MOND

This repository contains the data and the code of the Letter

> F. R. Villatoro, "The missing mass of galaxy clusters in MOND depends on the distance scale",

which comments on

> F. Combes, "Modified Newtonian Dynamics and galaxy clusters", *Proc. Natl. Acad. Sci. U.S.A.* **123**, e2630246123 (2026), https://doi.org/10.1073/pnas.2630246123 (called "the article" below).

The programs reproduce the masses plotted in the article for the 106 clusters of the extended HIFLUGCS sample, repeat the calculation with another Hubble constant, compare the Newtonian mass of the cool-core clusters with the hydrostatic equation, and compute every number and the figure of the Letter.

## Use

Python 3.10 or later is needed.

```
pip install -r requirements.txt
python reproduce.py              # prints every number and compares it with the Letter
python reproduce.py --clusters   # masses of each cluster, as published, reproduced and corrected
python make_figure.py            # writes fig1_left.pdf and fig1_right.pdf
```

The programs run in a few seconds.

## Contents

| File | Content |
|---|---|
| `clusters.py` | Gas model, Newtonian, MOND and visible masses |
| `reproduce.py` | Numbers of the Letter and masses of each cluster |
| `make_figure.py` | Figure of the Letter |
| `read_published_figures.py` | Reads the curves and symbols of the figures from the PDF files of the article and its supporting information |
| `data/hiflugcs.csv` | Cluster catalog |
| `data/published_curves.csv` | Mass profiles of the 106 clusters in Fig. 2 of the article and Figs. S1 to S17 of its supporting information |
| `data/published_fig3.csv` | Symbols of Fig. 3 of the article, as decimal logarithms of the masses in solar masses |

## Data

**Catalog.** `data/hiflugcs.csv` is taken from Tables 1 to 5 of Y. Chen et al., *Astron. Astrophys.* **466**, 805 (2007), https://doi.org/10.1051/0004-6361:20066471, as given in arXiv:astro-ph/0702482. All values are for a Hubble constant of 50 km/s/Mpc, a matter density of 1 and no cosmological constant. The columns are the redshift, the temperature of the hot component, the single beta model (exponent, core radius and central electron density), the mass deposition rate, the total mass and radius for a mean density of 500 times the critical one, the gas fraction and gas mass inside that radius, and, for 49 clusters, the amplitudes, exponents and core radii of the double beta model.

**Published values.** The figures of the article and of its supporting information are vector graphics. `read_published_figures.py` reads the coordinates of the curves and symbols from the two PDF files and converts them with the tick marks of the axes. The PDF files are not included. After downloading them from the journal, the two data files are obtained again with

```
python read_published_figures.py pnas.2630246123.pdf pnas.2630246123.sapp.pdf
```

`published_curves.csv` gives the Newtonian, visible and missing masses in solar masses and the density of the missing mass in solar masses per cubic kiloparsec at the 80 radii of each profile. A value is missing where the curve lies outside the frame of the figure. Fig. 3 of the article has a symbol for the MOND mass in 104 of the 106 clusters. In 36 of them the visible mass exceeds the MOND mass. Table 2 of the article lists 21 clusters with an overmassive outer part.

## Calculation

The class `Analysis` in `clusters.py` collects the choices of each version of the calculation. Its default values reproduce the masses of Fig. 3 of the article. The largest deviation of any cluster is 0.4% for the MOND mass, 3.4% for the visible mass and 4.8% for the missing mass. The choices are the following.

1. The catalog values are used as given, without conversion to another Hubble constant.
2. In the double beta models, the squared central densities are proportional to the surface brightness amplitudes. The projection of a beta model along the line of sight also gives a factor equal to the core radius and a factor that depends on the exponent, which are included with `projection=True`. In both cases the total central density is that of the catalog. With the projection factors, the gas masses of the catalog are recovered within 5% in 47 of the 49 clusters.
3. The Newtonian mass is 0.975 times the hydrostatic mass of an isothermal gas. In clusters with a positive mass deposition rate it is multiplied by r/(24 kpc) inside 24 kpc.
4. The MOND mass follows from the radial acceleration relation with an acceleration constant of 3500 (km/s)²/kpc, which is 1.13 × 10⁻¹⁰ m/s².
5. The gas density is 1.10 proton masses per electron.
6. The stellar fraction of Eq. 10 of the article multiplies the gas mass. With `stars_of_total=True` it multiplies the total mass and follows the Newtonian mass profile.
7. The central galaxy of Eq. 11 has a Hernquist profile with a half-mass radius of 0.05 R500.
8. Four clusters need inputs that differ from the catalog: 2A0335 (exponent 0.615), A1736 (exponent 0.642), A0119 (central density 0.0010 cm⁻³) and M49 (exponent 0.542, core radius 15.5 kpc).

The missing mass is the maximum of the cumulative difference between the MOND and the visible mass, as in the article.

**Another Hubble constant.** Distances are converted from the cosmology of the catalog to a flat universe with a matter density of 0.3. The angular sizes, the surface brightness and the temperature are kept, so that radii scale as the distance d and densities as d^(-1/2). R500 is then recalculated as the radius of mean density 500 times the critical density of the new cosmology. With `fixed_angle=True` the profiles end at the angular size of the catalog R500 instead.

**Corrected version.** The function `corrected(H0)` uses the catalog inputs, the projection factors, the stellar fraction of the total mass, no factor r/(24 kpc), an acceleration constant of 1.2 × 10⁻¹⁰ m/s² and a gas density of 1.169 proton masses per electron, the composition assumed in the catalog.

**Temperature of the cool cores.** The article describes a temperature T that rises linearly with radius from a center 20% cooler than the global value T_h. With t = T/T_h and a = -d ln n/d ln r, where n is the gas density, its Eq. 7 gives

```
M / M_isothermal = t - (dt / d ln r) / a
```

For t = 0.8 + b r this is 0.8 + b r (1 - 1/a), which is lower than 0.8 wherever a < 1, for any positive slope b and therefore for any radius at which the rise ends. The same bound holds if the rise starts at a radius other than zero. In 43 of the 50 cool-core clusters a < 1 between 20 and 24 kpc.

## License

The code is distributed under the MIT License. The numerical values in `data/` come from the publications cited above, which should be cited when they are used.
