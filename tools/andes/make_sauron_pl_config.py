"""Build config/ANDES/andes_sauron_pl.yml: the sauron ANDES setup with the PL piston loop.

Starting point: sauron's /raid2/andes/config/params_andes.yml (copied verbatim as
params_andes_sauron.yml). Changes, all on a NEW file:

  1. the lift is removed: the `unwrapper` block (SoftLimiter + the two MMSE
     modes<->petals recmats) and its `in_ost` input in `control`. That is the machinery
     which let the high-order DM correct the petal pistons; without it the petals are
     left to the lantern, as in the ANDES design;
  2. the dispersed-lantern chain is inserted (pl_char, pl_model, pl_sensor, pl_rec,
     pl_unwrap) plus the piston loop (integrator) and its DM (dm_correction);
  3. `dm_correction.out_layer:-1` is added to the propagation.

Nothing is written over an existing file, and the sauron original is left untouched.
"""
import io
import re

SRC = 'C:/Users/fabio/Python/sauron-andes/params_andes_sauron.yml'
DST = 'config/ANDES/andes_sauron_pl.yml'
PL = 'config/ANDES/andes_pl_piston.yml'

s = io.open(SRC, encoding='utf-8').read()
pl = io.open(PL, encoding='utf-8').read()

# ---- 1. remove the lift ---------------------------------------------------------
n_unw = s.count('\nunwrapper:')
s = re.sub(r'\nunwrapper:\n(?:  [^\n]*\n|\n)*', '\n', s, count=1)
s = re.sub(r'\n    in_ost: *\'unwrapper\.out_ost:-1\'', '', s, count=1)
print(f'unwrapper blocks removed: {n_unw}')

# ---- 2. add dm_correction to the propagation ------------------------------------
s = s.replace("                        'dm.out_layer:-1',",
              "                        'dm.out_layer:-1',\n"
              "                        'dm_correction.out_layer:-1',", 1)

# ---- 3. transplant the lantern chain -------------------------------------------
def block(name, text):
    """Return the `name:` block from `text` (up to the next top-level key)."""
    i = text.index('\n%s:' % name) + 1
    m = re.search(r'\n[a-zA-Z_][a-zA-Z0-9_]*:', text[i:])
    return text[i:i + m.start() + 1]

CHAIN = [block(n, pl) for n in ('pl_char', 'pl_sensor', 'pl_rec', 'pl_unwrap',
                                'integrator', 'dm_correction')]

# pl_model: keep the class and tag from our config, without the long commentary
model = block('pl_model', pl)
cls = re.search(r'\n  class: +\'([A-Za-z]+)\'', model).group(1)
tag = re.search(r'\n  tag: +\'([^\']+)\'', model).group(1)
MODEL = ("pl_model:\n"
         "  class:             '%s'\n"
         "  tag:               '%s'\n"
         "  # the reconstructor of the PLREC study, fitted on the 120 nm AO dataset at\n"
         "  # 1100-1300 nm in 10 nm steps; see config/ANDES/andes_pl_piston.yml for the\n"
         "  # comparison with the cubic OMP and with the characterization-only variant\n"
         % (cls, tag))

INSERT = ('\n# ---------------------------------------------------------------------------\n'
          '# The dispersed photonic lantern and the petal-piston loop (replaces the lift)\n'
          '# ---------------------------------------------------------------------------\n'
          + block('pl_char', pl) + '\n' + MODEL + '\n'
          + block('pl_sensor', pl) + '\n'
          + block('pl_rec', pl) + '\n'
          + block('pl_unwrap', pl) + '\n'
          + block('integrator', pl) + '\n'
          + block('dm_correction', pl) + '\n')

anchor = '\ndisturbance_petals:'
s = s.replace(anchor, INSERT + anchor, 1)

header = ('# ANDES SCAO with the dispersed photonic lantern closing the petal pistons.\n'
          '# Base: /raid2/andes/config/params_andes.yml (sauron), copied unchanged; the lift\n'
          '# (SoftLimiter + MMSE modes<->petals recmats) is removed and the lantern chain of\n'
          '# config/ANDES/andes_pl_piston.yml is inserted. Calibration root: ./calib\n'
          '# assembled by tools/andes/make_sauron_pl_calib.sh\n\n')

io.open(DST, 'w', encoding='utf-8', newline='\n').write(header + s)
print('written', DST)
for k in ('unwrapper', 'pl_char', 'pl_sensor', 'pl_rec', 'pl_unwrap', 'integrator',
          'dm_correction', 'in_ost'):
    print(f'  {k}: {s.count(k)} mention(s)')
