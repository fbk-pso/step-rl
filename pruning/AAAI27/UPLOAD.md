# Publishing and using this release

This directory contains the frozen AAAI27 code, original paper results, models,
and input datasets. It contains no paper title or author list.

## GitHub checkout

Two trace CSVs exceed GitHub's 100 MB file limit. This branch stores those two
files as `.csv.gz` archives. From this directory, restore them before running
experiments or checking the complete artifact:

```bash
python3 materialize_data.py
sha256sum -c SHA256SUMS
python3 verify_artifact.py
```

The restore script verifies the compressed files and the original CSV hashes.
It is safe to rerun. The `SHA256SUMS` file covers both the distributed archives
and the restored CSVs, so run the checksum command after restoration. Git LFS
is not required. The root `README.md` contains installation and reproduction
instructions; `RESULTS.md` indexes the original paper results.

## Zenodo

The separately prepared `AAAI27-public-20261207.tar.gz` archive contains the
same release with the original CSVs already expanded. Verify its extracted
contents with `sha256sum -c SHA256SUMS` from the extracted directory.
