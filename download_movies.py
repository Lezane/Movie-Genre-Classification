#!/usr/bin/env python3
"""Download the original movie metadata for Movie-Genre-Classification.

Place this script in the repository root, then run:
    python download_movies.py
    python sanity_checks_2_3.py --check both --download-kaggle --epochs 10

Uses only Python's standard library. The default destination is movies.csv
beside this script. Existing files are validated and retained; --overwrite
explicitly replaces them. Downloads are validated before an atomic rename,
so a failed download never leaves a partial movies.csv or destroys an old one.
This downloads metadata, not poster images. dataset.prepare_data downloads
posters later. This public dataset is not guaranteed to match a previous local
CSV: preserve the old CSV/posters/manifest for exact historical comparisons.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen

URL = 'https://huggingface.co/datasets/Pablinho/movies-dataset/resolve/main/9000plus.csv'
REQUIRED_COLUMNS = {'Genre', 'Poster_Url'}


def validate_csv(path: Path) -> tuple[int, int]:
    """Check the column names consumed by dataset.prepare_data and count rows."""
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}; found {reader.fieldnames}')
        count = usable = incomplete = 0
        for row in reader:
            if None in row:
                raise ValueError(f'Too many CSV fields near line {reader.line_num}')
            if any(value is None for value in row.values()):
                incomplete += 1
            count += 1
            if (row['Genre'] or '').strip() and (row['Poster_Url'] or '').strip():
                usable += 1
    if not usable:
        raise ValueError('CSV contains no rows with both Genre and Poster_Url.')
    if incomplete:
        print(f'Warning: {incomplete} incomplete CSV records retained unchanged. '
              'The training loader drops records missing Genre or Poster_Url.', file=sys.stderr)
    return count, usable


def download(destination: Path, overwrite: bool = False, timeout: float = 60) -> Path:
    destination = destination.expanduser().resolve()
    if destination.exists() and not overwrite:
        count, usable = validate_csv(destination)
        print(f'Keeping existing file: {destination} ({count} rows; {usable} with genre/poster URL).')
        print('Use --overwrite only if you intend to replace this dataset.')
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = Request(URL, headers={'User-Agent': 'Movie-Genre-Classification/1.0'})
        print(f'Downloading dataset to {destination}', flush=True)
        with urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(mode='wb', dir=destination.parent,
                                             prefix='.movies-download-', suffix='.tmp',
                                             delete=False) as stream:
                temporary = Path(stream.name)
                shutil.copyfileobj(response, stream, length=1024 * 1024)
                stream.flush()
                os.fsync(stream.fileno())
        count, usable = validate_csv(temporary)
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Hard-link publication is atomic and refuses a concurrently created file.
            os.link(temporary, destination)
        print(f'Saved: {destination}')
        print(f'Rows: {count}; rows with genre/poster URL: {usable}')
        print('Ready for sanity_checks_2_3.py. Poster availability is checked later.')
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent / 'movies.csv')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--timeout', type=float, default=60,
                        help='Network socket timeout in seconds (default: 60)')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    try:
        download(args.output, args.overwrite, args.timeout)
    except (OSError, ValueError, csv.Error) as exc:
        print(f'Download failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
