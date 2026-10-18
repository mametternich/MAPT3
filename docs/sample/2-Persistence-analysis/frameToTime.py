"""
@summary: convert StagYY output frame numbers to model time.

The time belonging to a written frame is stored in the header of each binary
StagYY field file (e.g. +op/<stem>_t01021), right after rcmb and istep -- the
same approach as ReadStagTime.m in ~/Documents/MATLAB/Convert_output_to_VTK/.
The model folders are searched for on the external hard drives; results are
cached locally so the drives only need to be mounted the first time.
"""

import glob
import json
import os
import re
import struct

VOLUMES = ('MarsBook', 'VenusBook', 'EarthBook', 'MercuryBook')
MODELS_SUBDIR = os.path.join('Earth', 'Models')
SEC_PER_YEAR = 3.1556736e7  # StagYY year (365.24 days)
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frame_times_cache.json')
FIELD_PREFERENCE = ('t', 'eta', 'vp', 'bs', 'age')  # scalar fields first, any other field as fallback


def read_stag_time(fname):
    """Read (istep, time [s]) from the header of a binary StagYY field file."""
    with open(fname, 'rb') as f:
        magic, = struct.unpack('<i', f.read(4))
        if magic > 8000:  # 64-bit file
            f.read(4)
            ifmt, ffmt, isz, fsz = '<q', '<d', 8, 8
        else:
            ifmt, ffmt, isz, fsz = '<i', '<f', 4, 4
        nxtot, nytot, nztot, nblocks = struct.unpack(f'<4{ifmt[1]}', f.read(4 * isz))
        f.read(2 * fsz)                  # aspect ratio
        f.read(4 * isz)                  # nnx, nny, nnz, nnb
        f.read((2 * nztot + 1) * fsz)    # z-coordinates
        f.read(fsz)                      # rcmb
        istep, = struct.unpack(ifmt, f.read(isz))
        time, = struct.unpack(ffmt, f.read(fsz))
    return istep, time


def find_model_dirs(model_name, volumes=VOLUMES):
    """Return all model folders (containing +op) for model_name on the mounted drives."""
    dirs = []
    for vol in volumes:
        model_dir = os.path.join('/Volumes', vol, MODELS_SUBDIR, model_name)
        if os.path.isdir(os.path.join(model_dir, '+op')):
            dirs.append(model_dir)
    return dirs


def field_files_by_frame(model_dir):
    """Map frame number -> one binary field file in model_dir/+op (preferring temperature)."""
    op_dir = os.path.join(model_dir, '+op')
    time_dat = glob.glob(os.path.join(op_dir, '*_time.dat'))
    stem = os.path.basename(time_dat[0])[:-len('_time.dat')] if time_dat else None
    pattern = re.compile(rf'^{re.escape(stem)}_([A-Za-z]+)(\d{{5}})$' if stem else r'^.+_([A-Za-z]+)(\d{5})$')

    candidates = {}
    for name in os.listdir(op_dir):
        match = pattern.match(name)
        if match:
            field, frame = match.group(1), int(match.group(2))
            candidates.setdefault(frame, {})[field] = os.path.join(op_dir, name)

    files = {}
    for frame, fields in candidates.items():
        preferred = [fields[f] for f in FIELD_PREFERENCE if f in fields]
        files[frame] = preferred[0] if preferred else sorted(fields.values())[0]
    return files


def _load_cache(cache_file):
    if cache_file and os.path.isfile(cache_file):
        try:
            with open(cache_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            print(f'WARNING: could not read frame-time cache {cache_file}, rebuilding it.')
    return {}


def _save_cache(cache, cache_file):
    if cache_file:
        with open(cache_file, 'w') as f:
            json.dump(cache, f, indent=1, sort_keys=True)


def get_frame_times(model_name, frames, volumes=VOLUMES, cache_file=CACHE_FILE):
    """
    Return {frame: forward model time [Myr]} for the requested frames of model_name.

    Frames whose time cannot be determined are left out (with a warning).
    If the model exists on several drives, the copy holding most requested frames is used.
    """
    frames = sorted({int(fr) for fr in frames})
    cache = _load_cache(cache_file)
    model_cache = cache.get(model_name, {})
    missing = [fr for fr in frames if str(fr) not in model_cache]

    if missing:
        model_dirs = find_model_dirs(model_name, volumes)
        if not model_dirs:
            print(f'WARNING: model folder for {model_name} not found on any of {volumes} '
                  f'(drives mounted?). {len(missing)} frame(s) have no time.')
        else:
            files_per_dir = {d: field_files_by_frame(d) for d in model_dirs}
            best_dir = max(model_dirs, key=lambda d: sum(fr in files_per_dir[d] for fr in missing))
            if len(model_dirs) > 1:
                print(f'{model_name} found in {model_dirs}; using {best_dir}')
            for fr in missing:
                fname = files_per_dir[best_dir].get(fr)
                if fname is None:
                    continue
                try:
                    istep, time_s = read_stag_time(fname)
                except (OSError, struct.error) as exc:
                    print(f'WARNING: could not read time from {fname} ({exc}).')
                    continue
                model_cache[str(fr)] = {'istep': istep, 'time_Myr': time_s / SEC_PER_YEAR / 1e6}
            cache[model_name] = model_cache
            _save_cache(cache, cache_file)

    times = {fr: model_cache[str(fr)]['time_Myr'] for fr in frames if str(fr) in model_cache}
    not_found = [fr for fr in frames if fr not in times]
    if not_found:
        print(f'WARNING: no time found for {model_name} frames {not_found}.')
    return times


if __name__ == '__main__':
    import sys
    # usage: python frameToTime.py <model_name> <frame> [<frame> ...]
    for fr, t in get_frame_times(sys.argv[1], sys.argv[2:]).items():
        print(f'{sys.argv[1]} frame {fr:05d}: {t:.3f} Myr')
