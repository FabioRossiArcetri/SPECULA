#!/bin/bash
# Move the FPCF run outputs from ~/andes_run/output to /raid1/frossi/fpcf_output, verify, leave symlinks.
set -u
SRC=/home/frossi/andes_run/output
DST=/raid1/frossi/fpcf_output
mkdir -p $DST
cd $SRC || exit 1
for d in fpcf_calib fpcf_open_m8 fpcf_open_m14 fpcf_open_m17 fpcf_rescal_s3 fpcf_ttgrid \
         cl_open_s065m8 cl_lift_s065m8 cl_fpcf_s065m8 cl_lift_sq30 cl_fpcf_sq30 cl_lift_rnd20 cl_fpcf_rnd20; do
  [ -L "$d" ] && { echo "$d: already a link"; continue; }
  [ -d "$d" ] || { echo "$d: missing"; continue; }
  rsync -a "$d/" "$DST/$d/" || { echo "$d: rsync FAILED, source kept"; continue; }
  n1=$(find "$d" -type f | wc -l); n2=$(find "$DST/$d" -type f | wc -l)
  s1=$(du -sb --apparent-size "$d" | cut -f1); s2=$(du -sb --apparent-size "$DST/$d" | cut -f1)
  if [ "$n1" = "$n2" ] && [ "$s1" = "$s2" ]; then
    rm -rf "$d" && ln -s "$DST/$d" "$d" && echo "$d: moved ($n1 files, $s1 bytes)"
  else
    echo "$d: MISMATCH files $n1/$n2 bytes $s1/$s2, source kept"
  fi
done
echo DONE
df -h /home | tail -1
