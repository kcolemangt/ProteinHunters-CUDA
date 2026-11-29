# Native source export

`colabfold-cuda.tar.gz` contains only the tracked source files of the native
commit in `upstream.json`. It includes the original Beer-Ware license. No
checkpoints, compiled binaries, credentials, or repository history are included.

Setup verifies the archive's SHA-256, the original Git commit object in
`colabfold-cuda.commit`, and the complete Git source tree. It reconstructs a
shallow checkout at the exact pinned commit, without network access. Ordinary
source verification then applies, including refusal to overwrite local changes.

To refresh the export after deliberately changing the native pin:

```sh
python tools/vendor_native.py
```

This command requires a clean native checkout at that pin. Review the source,
license and manifest changes together. Model weights retain their separate terms
and are obtained independently.
