Final box 3D deliverables

- `box_reconstructed_detailed.obj`: detailed mesh reconstructed from multi-view images (best realism).
- `box_reconstructed_detailed.glb`: GLB version for quick viewing.
- `box_clean_watertight.glb`: clean watertight cuboid approximation (best for AR/game placement).
- `box_sparse_cloud.ply`: sparse COLMAP point cloud for inspection.

Notes:
- Dense stereo and texture baking were not available on this machine due CUDA-only dense stage in the current pipeline.
- If you want photoreal texture mapping, run the same image set on a GPU-enabled COLMAP/OpenMVS workflow and bake textures onto `box_reconstructed_detailed.obj`.
