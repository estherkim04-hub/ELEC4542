# Five-minute recorded presentation — English script / storyboard

> Record the presenter narrating the sections below. For submission, replace the "pending" statements with measured GPU results (if completed) and include at least one D_reuse clip. Current A/B/C montage is a preliminary demonstration, NOT final evidence for D.

**0:00–0:30 | Problem and question**
Hello. Our project studies a simple but challenging task: making a three-dimensional-looking camera movement from a single image. When the camera moves, previously hidden regions become visible. The source image contains no information about them. Independent inpainting may fill these regions differently in every frame, producing flicker. We ask how this problem changes with camera motion and whether geometry-aware reuse helps.

**0:30–1:10 | Pipeline**
We first estimate scene depth using Depth Anything 3. Using camera intrinsics, we lift pixels into a colored point cloud. We then move a virtual camera and render new viewpoints with a z-buffer. The renderer produces both the visible colors and a mask indicating the missing pixels. We distinguish two types of holes: content beyond the image border and surfaces revealed behind foreground objects.

**1:10–2:00 | Four experimental conditions**
We compare four conditions. A contains only depth-based warping, leaving holes black. B passes the warped image and its hole mask to a diffusion inpainter, keeping the model's entire output. C keeps only the generated pixels inside the holes, preserving the original known pixels exactly. D adds reconstructed pixels back into the three-dimensional scene using estimated or propagated depth. Later frames can then reuse those points rather than independently regenerating the same regions.

**2:00–2:35 | Data and geometry validation**
We debugged the pipeline with five photographs. For the main evaluation, we prepared five RealEstate10K clips at three normalized displacement levels. The dataset provides real target frames and camera trajectories. Since the translation scale and monocular depth scale differ, we align them with matched image features and robust reprojection errors. On a kitchen pilot, scale alignment reduced error into the range of about one to two pixels.

**2:35–3:20 | Preliminary videos, A/B/C**
Here are the same camera movements with the first three approaches. Warping alone reveals black holes. Full-output inpainting fills them but alters some known pixels as part of model decoding. Selective compositing keeps the known pixels unchanged and uses generated content only where necessary. On our twenty-five-frame example, the visible-region mean absolute error relative to the warped frame was about 5.42 for B and zero for C. The zero result is a construction property, not a ground-truth quality improvement.

**3:20–4:15 | Temporal consistency and evaluation**
The most important question is whether reusing inpainted three-dimensional content reduces flicker. We designed a pose-guided temporal error metric: reproject pixels from one frame to the next, skip uncertain or occluded correspondences, and measure the color difference. We also compare PSNR, SSIM, and spatial LPIPS against the RealEstate10K target frames, separately on visible pixels, border holes and disoccluded areas. We additionally record runtime and the fraction of each frame that needs fresh inpainting. Full four-condition quantitative results remain pending until the GPU evaluation is executed.

**4:15–4:45 | Limitations**
Our pipeline still depends on monocular depth accuracy. Thin geometry, glass and reflections are especially difficult. Inpainted areas have uncertain depth and may accumulate incorrect 3D surfaces over time. Moreover, we currently have only five RealEstate10K clips, so generalization claims must be cautious.

**4:45–5:00 | Wrap-up**
Our preliminary analysis confirms the value of selective compositing for preserving known pixels. The central next finding is whether scene reuse improves consistency across displacement and occlusion types. Thank you.

## Recommended video visuals
- Introduction: source photograph, simulated camera translation and black holes.
- Method: diagram of RGB → DA3 depth → point cloud → warp/hole mask → A/B/C/D.
- A/B/C: use supplied `ELEC4542_ABC_comparison.mp4`.
- D and evaluation: replace with a genuinely generated D video and real summary plots.
- Close: study limitations and member contributions.
