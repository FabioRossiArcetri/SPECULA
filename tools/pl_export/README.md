# Making the photonic-lantern files a SPECULA simulation reads

Two files, produced off-line by the two scripts here, are all a SPECULA
simulation needs:

| file | produced by | read by |
|---|---|---|
| `calib/pl_char/<lantern>.npz` | `export_pl_characterization.py` (needs **cbeam**) | `LanternCharacterization` |
| `calib/pl_rec/<lantern>_<model>.npz` | `export_piston_model.py` (needs **PLREC** + scikit-learn) | `LanternCubicModel` |

Both are plain `.npz` in the layout of `iteras.lib.storage` (a JSON header plus
named arrays), so `LanternCharacterization.restore()` / `LanternCubicModel.restore()` read
them, they can be inspected with `numpy`, and they do not depend on the library
that produced them (no pickles, no cbeam, no scikit-learn at simulation time).

## The characterization

The characterization of a lantern at one wavelength is a cbeam `ChainPropagator`:
the finite-element eigenmodes of the lantern input face, the coupling matrices
along the taper and the output channel basis. Everything from the field on that
face to the complex amplitude of each output channel is linear, so it reduces to

    g = mode_projector[w] @ E_mesh          # project onto the LP modes (n_modes, n_mesh)
    c = channel_matrix[w] @ g               # propagate to the channels (n_ports, n_modes)
    signals[w] = |c|**2                     # power fraction of the incident power

`mode_projector[w]` is cbeam's `ModalProjector` (row k is `conj(v_k)^T B`, with `B`
the finite-element mass matrix), and `channel_matrix[w]` is
`ChainPropagator.compute_transfer_matrix(channel_basis=True)` divided by the
incident-power normalization. The script computes both and checks them against
cbeam itself (`--check`): for random modal vectors it compares `A @ g` with
`propagate()` + `to_channel_basis()`, and for random mesh fields it compares
`P @ E_mesh` with `ModalProjector.project_batch()`; on the reference files the
agreement is ~1e-8 and ~1e-16 relative.

    python export_pl_characterization.py --lantern pl19_1200 \
        --wavelengths 1150:1250:5 \
        --cbeam-examples /raid1/frossi/dev/work/cbeam/examples \
        --out calib/pl_char/pl19_1200_1150_1250_5nm.npz

The script only *reads* the cbeam cache: a wavelength that is not already
characterized is reported (`characterize.py` takes ~13 minutes and several GB per
wavelength). The `data/` directory it reads is `../data` of the `examples`
directory it is given.

The equivalent pupil diameter is stored with the data
(`LanternCharacterization.reference_pupil_diameter_m`, ~0.29 m for `pl19_1200`): a
pupil of that diameter gives the same diffraction pattern, relative to the
lantern, as the one the characterization was computed with. The dispersed PL
sensor uses it to rescale the mesh positions to whatever pupil the simulation has,
so the PSF does not need to be resized by hand.

## The reconstructor

PLREC fits, per wavelength, a sparse degree-3 polynomial that regresses the phasor
`[sin, cos](2*pi*p/period)` of each piston from the lantern channel powers, and
caches each fit as a pickle of scikit-learn objects. The second script flattens
those into plain numbers: the monomial exponents of the non-zero terms, the
weights (with the standardization of the monomials folded in), the offset, the
standardization of the input signals, and the per-wavelength error used to weight
the unwrap. On the reference fits the exported evaluation agrees with the pickled
scikit-learn pipeline to ~1e-10.

    python export_piston_model.py \
        --dataset /raid1/frossi/dev/PLREC/data/ml/pl19_1200/spectral_41wl.npz \
        --cache   /raid1/frossi/dev/PLREC/data/ml/pl19_1200/cache_perlambda \
        --tag wrap1-d3-K1282-f19-n8000 --wavelengths 1150:1250:10 \
        --span 2000 --pl-name pl19_1200 \
        --out calib/pl_rec/pl19_1200_k1282_1150_1250_10nm.npz

The script needs the dataset the models were fitted on, only for the input
standardization and the per-wavelength error. `--span` is the capture range
searched by `SpectralPistonUnwrapper` (+-nm); the reference datasets span +-8
lambda (9600 nm for this lantern), while the ANDES piston disturbances call for
+-2000 nm.

## Wavelengths

The per-wavelength fits exist only at the wavelengths PLREC fitted (10 nm spacing
for the reference runs, `WL_USE = arange(0, 41, 2)`). The characterization can be
exported on a finer grid — the sensor then reports the lantern photometry at every
one of them — and `LanternPistonReconstructor` selects the rows it has models for by
wavelength, as long as the sensor marks its output with `wavelengths_nm` (it does).
