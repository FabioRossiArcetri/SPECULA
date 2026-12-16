#!/bin/bash
# Build a run directory for the ANDES dual-LIFT end-to-end runs, as a COPY of the reference one:
#   bash setup_run.sh <RUN_DIR> [SRC]        SRC default: /home/frossi/andes_run (readable by the andes group)
#
# Copies into RUN_DIR (nothing is linked to SRC; existing files are not overwritten):
#   fpcf/*.yml, fpcf/runs_ron1.txt      the configurations (paths inside are relative to RUN_DIR)
#   fpcf/models*.pkl, fpcf/*.npy        the closed-form constants (from the calibration runs) and the evaluation inputs
#   calib_fpcf/, calib_plate/           the SPECULA calibration roots: the files made for these runs (time histories,
#                                       FPCF mode basis, plates) are copied; everything else stays a link to the
#                                       shared ANDES calibration tree /raid2/andes/SPECULA_calib
# Afterwards RUN_DIR needs only this checkout, a Python environment and /raid2/andes/SPECULA_calib.
set -e
RUN=${1:?usage: bash setup_run.sh <RUN_DIR> [SRC]}
SRC=${2:-/home/frossi/andes_run}
mkdir -p "$RUN"/fpcf "$RUN"/logs "$RUN"/output
RUN=$(cd "$RUN" && pwd)

echo "configurations"
cp -n "$SRC"/fpcf/*.yml "$SRC"/fpcf/runs_ron1.txt "$RUN"/fpcf/

echo "closed-form constants and evaluation inputs (~420 MB)"
for f in models.pkl models_plate.pkl models_smooth.pkl models_tt.pkl models_rescal_s3.pkl \
         fpcf_calib_meta.npy fpcf_calib_hist.npy pupil_idx.npy fpcf_modes_400.npy fpcf_hold.npy \
         fpcf_open_hist_m8.npy fpcf_open_hist_m14.npy fpcf_open_hist_m17.npy \
         fpcf_ttgrid_axis.npy fpcf_ttgrid_hist.npy fpcf_ttgrid_meta.npy lift_check_plate.npy; do
  [ -e "$SRC/fpcf/$f" ] && cp -n "$SRC/fpcf/$f" "$RUN/fpcf/"
done

echo "calibration roots"
for root in calib_fpcf calib_plate; do
  cp -a -n "$SRC/$root" "$RUN/"                 # real files copied, links copied as links
done
# links into SRC (calib_plate/{data,ifunc,time_hist} -> SRC/calib_fpcf/...) become links inside RUN
find "$RUN"/calib_fpcf "$RUN"/calib_plate -type l | while read -r l; do
  t=$(readlink "$l")
  case $t in
    "$SRC"/*) ln -sfn "$(realpath -m --relative-to="$(dirname "$l")" "$RUN/${t#"$SRC"/}")" "$l" ;;
  esac
done
left=$(find "$RUN"/calib_fpcf "$RUN"/calib_plate -type l -lname "$SRC/*" | wc -l)
broken=$(find -L "$RUN"/calib_fpcf "$RUN"/calib_plate -type l 2>/dev/null | wc -l)
echo "links into $SRC left: $left   broken links: $broken"
echo "run directory ready: $RUN ($(du -sh "$RUN" | cut -f1))"
