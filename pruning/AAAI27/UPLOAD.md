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

Upload `AAAI27-zenodo-20261216.tar.gz` and its accompanying `.sha256` file.
This standalone archive includes the original logs, curated data and results,
generated tables and plots, and both large trace CSVs already expanded. The
archive extracts into an `AAAI27/` directory. Verify it with:

```bash
sha256sum -c AAAI27-zenodo-20261216.tar.gz.sha256
tar -xzf AAAI27-zenodo-20261216.tar.gz
cd AAAI27
sha256sum -c SHA256SUMS
python3 verify_artifact.py
```

The archive carries no paper title or author list. Add the required record
metadata in Zenodo when creating the deposit.
