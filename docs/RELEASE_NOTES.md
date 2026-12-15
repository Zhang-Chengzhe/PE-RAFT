Initial PE-RAFT inference distribution with the T1brain checkpoint selected at step 45,000 by maximum validation MI.

- Pure model checkpoint: pe_raft_t1brain.pth (46.62 MiB); SHA256SUMS is attached.
- Defaults match the weights: max_disp_model=18, T1_brain.nii.gz, 12 iterations, working shape 128x128x80.
- Includes English/Chinese usage, CUDA extension source, a verified downloader, and release tooling.
- Requires Linux and an NVIDIA CUDA GPU. Full CUDA inference was not rerun in the packaging session because its NVIDIA driver was unavailable.
- Fieldmap-to-eddy integration remains unvalidated.
- The owner has not selected an additional license for original contributions or model weights. Upstream components retain their original licenses.
