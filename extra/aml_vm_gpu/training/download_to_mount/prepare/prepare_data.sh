#!/usr/bin/env bash
# Copies the Imagenette data asset once to a folder of the VM's host disk, run by prepare_data_job_t4.yml.
#   bash prepare_data.sh <source_dir> <dataset_disk_location>
# The data is copied to <dataset_disk_location> (full path), created with its missing parents if needed.
# It must be on a host folder passed into the container with resources.docker_args
# (e.g. --volume=/mnt/data:/mnt/data): any other path is the container filesystem, deleted when the job ends.
# Imagenette is already train/<class>/*.JPEG + val/<class>/*.JPEG: no conversion, only a copy.
# Skips the copy when <dest>/.prepare_complete exists (a previous run finished).
# Unlike the checks/ scripts, it exits with an error when something is wrong: the job should go red.
set -u
shopt -s dotglob nullglob   # globs below also match hidden files, and expand to nothing when empty

src="$1"
dest="${2%/}"   # strip a trailing slash: /mnt/data/x/ -> /mnt/data/x
marker="$dest/.prepare_complete"
tmp="$dest/.partial"   # inside dest, so it is on the same disk and the final move is a rename

case "$dest" in ""|"/") echo "ERROR: invalid dataset_disk_location '$2'"; exit 1 ;; esac

echo "== source:      $src"
echo "== destination: $dest"

if [ ! -d "$dest" ]; then
  # If the path is not under the folder passed in with docker_args, this creates it on the container
  # filesystem: the check below then stops the job (nothing is lost, the container is discarded).
  mkdir -p "$dest" || { echo "ERROR: cannot create $dest"; exit 1; }
  echo "== Created $dest"
fi
if [ ! -w "$dest" ]; then
  echo "ERROR: $dest is not writable inside the container."
  exit 1
fi

# The copy must land on the host disk passed in, not on the container or the OS disk:
#  - overlay   = container filesystem, deleted when the job ends
#  - same device as the working dir = OS disk (docker -v creates a missing host path on the OS disk)
dest_fs=$(df -P "$dest" | tail -n 1 | awk '{print $1}')
work_fs=$(df -P "$PWD" | tail -n 1 | awk '{print $1}')
echo "== $dest is on: $dest_fs (job working dir is on: $work_fs)"
df -hP "$dest" | tail -n 1 | awk '{print "   size: "$2"  used: "$3"  avail: "$4"  mounted on: "$6}'
if [ "$dest_fs" = "overlay" ]; then
  echo "ERROR: $dest is on the container filesystem: the copy would be lost when the job ends."
  echo "       Check resources.docker_args in the job YAML."
  exit 1
fi
if [ "$dest_fs" = "$work_fs" ]; then
  echo "ERROR: $dest is on the same disk as the working dir (the OS disk), not on the data disk."
  echo "       The host path in resources.docker_args is probably not on the disk you expect."
  exit 1
fi

if [ -f "$marker" ]; then
  echo "== Already prepared, nothing to do:"; sed 's/^/   /' "$marker"
  exit 0
fi

# Never delete data we did not write: without a marker, dest must be empty (a leftover .partial is fine)
others=$(find "$dest" -mindepth 1 -maxdepth 1 ! -name .partial | head -n 5)
if [ -n "$others" ]; then
  echo "ERROR: $dest is not empty and has no $marker. Not touching it; empty it or pick another folder:"
  echo "$others" | sed 's/^/   /'
  exit 1
fi

# Copy into dest/.partial first, so an interrupted copy never looks complete
rm -rf "$tmp" && mkdir -p "$tmp" || { echo "ERROR: cannot create $tmp"; exit 1; }
echo "== Copying..."
start=$(date +%s)
# -R, not -a: the source can be a FUSE mount (ro_mount), where preserving owner/permissions can fail
cp -R "$src"/. "$tmp"/ || { echo "ERROR: copy failed"; exit 1; }
secs=$(( $(date +%s) - start ))

n_src=$(find "$src" -type f | wc -l)
n_dst=$(find "$tmp" -type f | wc -l)
echo "== Files: source $n_src, copied $n_dst, in ${secs}s"
if [ "$n_src" != "$n_dst" ]; then
  echo "ERROR: file count mismatch, leaving $tmp for inspection"
  exit 1
fi

mv "$tmp"/* "$dest"/ && rmdir "$tmp" || { echo "ERROR: cannot move $tmp content into $dest"; exit 1; }
printf 'files: %s\nsize: %s\nsource: %s\njob: %s\ndate: %s\n' \
  "$n_dst" "$(du -sh "$dest" | cut -f1)" "$src" "${AZUREML_RUN_ID:-unknown}" "$(date -Is)" > "$marker"
echo "== Done:"; sed 's/^/   /' "$marker"
echo "== Top-level content of $dest:"; ls -la "$dest"
