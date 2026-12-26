# Archived runs

Each folder holds the manifest written when an experiment was frozen. To avoid sixteen copies of the project, a folder contains only the sources that differ from the current ones. Run 001 is complete. Every Python, CUDA and launcher file listed in the manifests is present, either here or at the project root.

- **001–009** keep their measurements, interactive pages and the images those pages use. Intermediate frames, smoke tests and repeated videos were left out.
- **010–017** keep manifests and changed sources here. Their data and selected images are in the matching `*_results` folders at the project root.
- **002** has no archive. Its page is in [comparison](../comparison/index.html).

Omitted files are listed in the manifests but absent from this repository. They include old copies of the README and log, most intermediate PNGs, and the 166 MB lighting teacher `predict_results/cornell.pt`.

Run `python verify_runs.py` from the research folder to match everything against the SHA-256 manifests. Add `--omitted` to list what is absent. The check fails when an archived source no longer exists anywhere in the tree. Before changing a current source, copy the old version into the run that used it.

To rebuild a source snapshot, copy the listed root files into an empty folder, then copy the run folder over them. Scripts in a run folder do not run on their own.
