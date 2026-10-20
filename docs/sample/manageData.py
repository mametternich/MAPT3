import os
import re
import shutil
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict

assess = 1      # will assess all models in the data folders and print memory usage
delete = 0      # will delete the files in models
dry_run = 0     # if 1, only report what would be deleted without removing anything
# Which data folders to delete from. Use 'all' (default) or any combination of
# 'xdmf', 'ttk', 'optimized', e.g. ['optimized'] or ['ttk', 'optimized']
delete_targets = 'optimized'

models = []
models.append('fDys30-sc')
# models.append('fDys40-sc')
# models.append('fDys40_eta20-sc')
# models.append('fDys20-ysg-sc')
# models.append('fDys30-ysg-sc')
# models.append('fDys40-ysg-sc')
# models.append('fDys50-ysg-sc')
# models.append('fDys20_eta20-ysg-sc')
# models.append('fDys30_eta20-ysg-sc')
# models.append('fDys40_eta20-ysg-sc')
# models.append('fDys50_eta20-ysg-sc')
# models.append('Dys20-sc')
# models.append('Dys30-sc')
# models.append('Dys40-sc')
# models.append('Dys50-sc')
# models.append('Dys20_eta20-sc')
# models.append('Dys30_eta20-sc')
# models.append('Dys40_eta20-sc')
# models.append('Dys50_eta20-sc')

xdmf_path = os.path.join(os.path.dirname(__file__), 'XDMF-H5')
ttk_root = os.path.join(os.path.dirname(__file__), '1-Tessellation/TTK_outputs')
opti_path = os.path.join(os.path.dirname(__file__), '2-Persistence-analysis/OPTIMIZED/')


def format_size_mb(size_bytes):
    return f"{size_bytes / (1024 * 1024):.3f} MB"
def format_size_gb(size_bytes):
    return f"{size_bytes / (1024 * 1024 * 1024):.3f} GB"
def matches_model_file(name, model):
    # match files like model_123.h5 or model_123.xdmf (optional extra suffixes)
    return bool(re.match(rf'^{re.escape(model)}(?:_\d+(?:_.*)?)?\.(?:h5|xdmf)$', name))
def ttk_frame(entry_name, model):
    # match entries like prefix_model_123 or prefix_model_123.csv; returns the frame or None
    m = re.search(rf'(^|_){re.escape(model)}_(\d+)(?:\.[^/]+)?$', entry_name)
    return m.group(2) if m else None
def file_frame(file_name, model, exts=('h5', 'xdmf')):
    # match files like model_123.h5 or model_123_suffix.xdmf; returns the frame or None
    m = re.match(rf'^{re.escape(model)}_(\d+)(?:_.*)?\.(?:{"|".join(exts)})$', file_name)
    return m.group(1) if m else None


def get_ttk_dirs(base_path):
    if not os.path.isdir(base_path):
        return []
    return [
        os.path.join(base_path, entry_name)
        for entry_name in sorted(os.listdir(base_path))
        if os.path.isdir(os.path.join(base_path, entry_name)) and re.match(r'^p\d+$', entry_name)
    ]


def get_dir_size_bytes(path):
    """Return total size in bytes for files under `path` (walks recursively with os.scandir)."""
    total = 0
    stack = [path]
    while stack:
        try:
            it = os.scandir(stack.pop())
        except OSError:
            continue
        with it:
            for entry in it:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
    return total


def get_dir_sizes_parallel(paths, workers=4):
    """Return sizes in bytes for each of `paths`, computed in parallel processes.

    Uses 'fork' so the workers don't re-run this script; falls back to serial where fork is unavailable.
    More than ~4 workers doesn't help since the file system becomes the bottleneck.
    """
    try:
        ctx = multiprocessing.get_context('fork')
    except ValueError:
        return [get_dir_size_bytes(p) for p in paths]
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
        return list(executor.map(get_dir_size_bytes, paths))


DELETE_TARGETS = ('xdmf', 'ttk', 'optimized')


def remove_path(path):
    """Delete a file or directory and return the number of bytes freed."""
    if os.path.isdir(path):
        size = get_dir_size_bytes(path)
        if not dry_run:
            shutil.rmtree(path)
    else:
        size = os.path.getsize(path)
        if not dry_run:
            os.remove(path)
    return size


def delete_xdmf(model, frame_freed):
    """Delete the model's .h5/.xdmf files from XDMF-H5. Returns bytes freed."""
    freed = 0
    if not os.path.isdir(xdmf_path):
        return 0
    for file_name in os.listdir(xdmf_path):
        if matches_model_file(file_name, model):
            size = remove_path(os.path.join(xdmf_path, file_name))
            frame_freed[file_frame(file_name, model) or '?'] += size
            freed += size
    return freed


def delete_ttk(model, frame_freed):
    """Delete the model's files and directories from all TTK_outputs/p* folders. Returns bytes freed."""
    freed = 0
    for ttk_dir in get_ttk_dirs(ttk_root):
        for entry_name in os.listdir(ttk_dir):
            frame = ttk_frame(entry_name, model)
            if frame is None:
                continue
            size = remove_path(os.path.join(ttk_dir, entry_name))
            frame_freed[frame] += size
            freed += size
    return freed


def delete_optimized(model, frame_freed):
    """Delete the model's .h5 files from OPTIMIZED. Returns bytes freed."""
    freed = 0
    if not os.path.isdir(opti_path):
        return 0
    for file_name in os.listdir(opti_path):
        if file_name.endswith('.h5') and matches_model_file(file_name, model):
            size = remove_path(os.path.join(opti_path, file_name))
            frame_freed[file_frame(file_name, model, exts=('h5',)) or '?'] += size
            freed += size
    return freed


def resolve_targets(targets='all'):
    """Normalize `targets` ('all', a single name, or a list of names) to a tuple of target names."""
    if targets == 'all':
        return DELETE_TARGETS
    if isinstance(targets, str):
        targets = [targets]
    unknown = set(targets) - set(DELETE_TARGETS)
    if unknown:
        raise ValueError(f"Unknown delete target(s) {sorted(unknown)}; choose from {DELETE_TARGETS} or 'all'")
    return tuple(t for t in DELETE_TARGETS if t in targets)


def delete_models(models, targets='all'):
    """Delete data of `models` from the selected folders (see `delete_targets`). Returns bytes freed."""
    targets = resolve_targets(targets)
    delete_funcs = {'xdmf': delete_xdmf, 'ttk': delete_ttk, 'optimized': delete_optimized}
    folder_labels = {
        'xdmf': os.path.relpath(xdmf_path, os.path.dirname(__file__)),
        'ttk': os.path.join(os.path.relpath(ttk_root, os.path.dirname(__file__)), 'p*'),
        'optimized': os.path.relpath(opti_path, os.path.dirname(__file__)),
    }
    label_width = max(len(label) for label in folder_labels.values())
    action = "Would free" if dry_run else "Freed"
    print(f"{'[DRY RUN] ' if dry_run else ''}Deleting from: {', '.join(folder_labels[t] for t in targets)}")

    total_freed_bytes = 0
    for model in models:
        print(f"{'Would delete' if dry_run else 'Deleting'} model: {model}")
        model_freed_bytes = 0
        for target in targets:
            frame_freed = defaultdict(int)  # frame_freed[frame_id] = cumulative_bytes
            freed = delete_funcs[target](model, frame_freed)
            model_freed_bytes += freed
            # Print all frames of this folder in one row (sorted numerically if possible)
            frames = sorted((int(f) if f.isdigit() else f for f in frame_freed), key=lambda x: (isinstance(x, str), x))
            print(f"  {folder_labels[target]:<{label_width}}  {format_size_mb(freed):>13}  frames: {frames if frames else 'none'}")
        print(f"> {action} for model {model}: {format_size_mb(model_freed_bytes)}")
        total_freed_bytes += model_freed_bytes

    print(f"Total {action.lower()}: {format_size_gb(total_freed_bytes)}")
    print()
    return total_freed_bytes


# Give overview of which models and which frames are in the data folders
for model in models:
    print(f"Model: {model}")
    xdmf_frames = sorted({int(fr) for f in os.listdir(xdmf_path) if (fr := file_frame(f, model))})
    print(f"  frames found in XDMF-H5:     {xdmf_frames}")

    ttk_frames = sorted({int(fr) for ttk_dir in get_ttk_dirs(ttk_root)
                         for e in os.listdir(ttk_dir) if (fr := ttk_frame(e, model))})
    print(f"  frames found in TTK_outputs: {ttk_frames}")

    opti_frames = sorted({int(fr) for f in os.listdir(opti_path) if (fr := file_frame(f, model, exts=('h5',)))})
    print(f"  frames found in OPTIMIZED:   {opti_frames}")

print()
if delete:
    delete_models(models, delete_targets)

if assess:
    print()
    print("Other models found per directory:")

    directory_patterns = [
        ("XDMF-H5", xdmf_path, [rf'^(.+)_\d+\.(?:h5|xdmf)$']),
        ("TTK_outputs", ttk_root, [rf'^[^_]+_(.+)_\d+\.csv$', rf'^[^_]+_(.+)_\d+$']),
        ("OPTIMIZED", opti_path, [rf'^(.+)_\d+_.*\.h5$']),
    ]

    for directory_name, directory_path, patterns in directory_patterns:
        directory_models = set()
        if directory_name == "TTK_outputs":
            for ttk_dir in get_ttk_dirs(directory_path):
                for entry_name in os.listdir(ttk_dir):
                    for pattern in patterns:
                        match = re.match(pattern, entry_name)
                        if match:
                            directory_models.add(match.group(1))
                            break
        else:
            for entry_name in os.listdir(directory_path):
                for pattern in patterns:
                    match = re.match(pattern, entry_name)
                    if match:
                        directory_models.add(match.group(1))
                        break

        extra_models = sorted(directory_models.difference(models))
        summary = ", ".join(extra_models) if extra_models else "none"
        print(f"  {directory_name} ({len(extra_models)} models): {summary}")

    # Compute and print total sizes for the three data folders
    print()
    print("Calculating memory of all data (may take a while):")
    start_time = time.time()

    # Each TTK_outputs/p* folder is its own job so they are walked in parallel
    ttk_dirs = get_ttk_dirs(ttk_root)
    sizes = get_dir_sizes_parallel([xdmf_path, opti_path] + ttk_dirs)
    xdmf_total_bytes, opti_total_bytes = sizes[0], sizes[1]
    ttk_total_bytes = sum(sizes[2:])
    combined_bytes = xdmf_total_bytes + ttk_total_bytes + opti_total_bytes

    print(f"  XDMF-H5:     {format_size_gb(xdmf_total_bytes)} ({format_size_mb(xdmf_total_bytes)})")
    print(f"  TTK_outputs: {format_size_gb(ttk_total_bytes)} ({format_size_mb(ttk_total_bytes)})")
    print(f"  OPTIMIZED:   {format_size_gb(opti_total_bytes)} ({format_size_mb(opti_total_bytes)})")
    print(f"  Combined:    {format_size_gb(combined_bytes)} ({format_size_mb(combined_bytes)})")
    print(f"  (computed in {time.time() - start_time:.1f} s)")
