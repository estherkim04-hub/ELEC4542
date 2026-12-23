# Analyzing Occlusion and Temporal Consistency in Depth-Aware Image-to-Video Generation
**ELEC4542 — Deep Learning | Two-member course project | Interim report, 8 December 2026**

> **Research integrity notice:** The geometry pilot and one 25-frame B/C test are documented below. The full RealEstate10K GPU comparisons of A/B/C/D have not been run in this environment; no unobserved quantitative results are claimed. Replace the pending parts with `final_results/summary.csv` before submission.

## Abstract
Moving a virtual camera away from a single photograph creates disoccluded regions with no observed color. A depth-based 3D renderer can preserve source-image pixels but cannot reconstruct those hidden surfaces. Diffusion inpainting can fill the gaps independently in each frame, potentially causing temporal flicker. We examine image quality separately on previously visible, image-border and disoccluded regions and compare four strategies: depth warping (A), raw full-frame output of masked inpainting (B), selective compositing (C), and selective compositing with geometry-aware reuse (D). We use pretrained Depth Anything 3, RealEstate10K camera trajectories, and controlled camera displacement. Existing preliminary runs demonstrate that selective compositing preserves known pixels exactly and illustrate object hallucination and frame-to-frame instability in filled regions. Whether geometry-aware reuse quantitatively improves consistency across scenes remains to be verified by full GPU evaluation.

## 1. Research Questions
**RQ1:** How do normalized camera displacement and hole type affect reconstruction quality? **RQ2:** Does geometry-aware reuse improve temporal consistency, especially at large displacement? **RQ3:** What quality–runtime trade-offs arise from full-output inpainting, selective compositing, and reuse?

## 2. Method
Depth Anything 3 predicts source-view z-depth (metres) and camera intrinsics. Backprojection forms a colored point cloud. With OpenCV world-to-camera poses, z-buffer rendering produces target-view RGB, per-pixel z-depth, and holes. RealEstate10K pose translations are aligned to depth by selecting a scale that minimizes median SIFT-match reprojection error; estimates are aggregated over several frames. Target views with rotation <15° are separated into d_norm ≈ 0.05, 0.10 and 0.20 bands, where d_norm is camera translation divided by median source depth. The dataset's actual intrinsics are used after resizing to 1024×576.

A uses rendered RGB without filling; B runs masked diffusion inpainting but keeps the full decoded frame; C uses the identical diffusion output, copying only hole pixels onto the untouched warped image; D follows C and adds 3D points from filled regions to the scene before subsequent rendering. The existing D geometry implementation uses background-depth propagation by default; an aligned learned depth estimate is optional. Consequently, D's temporal persistence can be affected by depth uncertainty.

## 3. Data and Protocol
Initial debugging used five phone photographs (IMG_6368–IMG_6372), two synthetic paths and three displacement bands: 30 sequences. RealEstate10K handover lists five usable clips, three displacement levels each (15 sequences), with 9–25 frames depending on camera motion and reference target images (`gt/`). The RealEstate10K sample includes both interior and exterior views and is smaller than the originally proposed 20–30 clips. Evaluate all conditions using equal camera paths, the same diffusion model configuration and seeds 0, 1, 2; exclude source frame 0000. Report the mask fractions of visible, border and disocclusion regions. Border = missing pixels projected outside the source image; disocclusion = hole AND NOT border.

## 4. Metrics
Image quality: PSNR and local SSIM map averaged within each region against a real target frame; spatial LPIPS averaged within the mask (with image context). Real targets exist for RealEstate10K only. Frame-to-frame consistency: forward-project depth-supported pixels from frame t to t+1 with relative camera poses, reject out-of-view pixels and depth-inconsistent matches, and calculate RGB MAE over retained correspondences. For inpainted holes with no depth, the implementation uses neighboring-background-depth as a **proxy**, not ground-truth filled geometry. Report match fraction alongside error. Runtime: inference and rendering time per frame; fraction of holes requiring fresh inpainting, plus sample-weighted summaries. PSNR against the warped input is infinity outside C's mask by construction and is not evidence of superior novel-view reconstruction.

## 5. Verified Preliminary Results
The team's geometry pilot on a kitchen clip reports reprojection error dropping from 27–80 pixels to 1.2–1.9 pixels after scale alignment. For a rendered target view it reports visible-region PSNR 21.2 dB (SSIM 0.72) at d_norm 0.08 and 19.0 dB (SSIM 0.60) at d_norm 0.23. The 25-frame sample `photo_IMG_6369_lateral_d0.1` yielded average visible-region MAE 5.4208 for B vs the warped input, compared with 0.0000 for C. This shows C's pixel-preservation invariant, not better agreement with an unobserved real target. The shared videos qualitatively show frame-to-frame changes in synthesized geometry, motivating D. Prior unit tests of D found >85% synthetic hole coverage in a controlled case; this is not evidence of comparable gains on RealEstate10K.

At d_norm 0.2, the handover reports average photo lateral hole decomposition 18.1% border / 9.8% disocclusion, photo orbit 9.0% / 11.2%, RealEstate10K 9.7% / 8.4%. Results must be stratified by hole type because lateral motion frequently adds image borders while orbital motion reveals surfaces behind occluders.

**Pending measured outcomes:** A/B/C/D ground-truth PSNR, SSIM and LPIPS across all 15 sequences; the geometry-guided flicker metric; runtime and re-inpainting fraction; qualitative D frames; failure-case comparison. The attached evaluator produces `metrics.csv`, `summary.csv` and figures once the GPU run is completed.

## 6. Limitations and Conclusion
Depth Anything 3 focal length estimates on the team's five phone images ranged 60–70°, even though the photos came from one device. View-dependent reflections, thin structure and glass violate a single-layer point-cloud assumption. Pretrained SD 1.5 inpainting is not a native 1024×576 model; model and resolution must be held fixed when comparing conditions. Camera paths with strong rotation and unreliable pose alignment have been filtered, limiting generality. The five-clip RealEstate10K set is small and scene-diverse. SSIM at mask edges can include neighboring pixels; LPIPS is sensitive to plausible but nonidentical invented texture. Depth-proxy temporal matching excludes unreliable pixels and can bias temporal comparisons. The validated preliminary result is that selective compositing prevents unnecessary changes to known pixels. Claims that temporal reuse improves perceptual quality or temporal consistency require the pending full experiment.

## Team Contributions
**Member 1:** Depth Anything 3, RealEstate10K extraction, pose/scale alignment, point-cloud rendering, masks, scene updating and synthetic-depth checks. **Member 2:** Diffusion inpainting, selective compositing, region-aware quality metrics, temporal reprojection evaluation, controlled experiment automation and comparative figures. Both: design, interpretation and final deliverables.

## References
1. Shih et al. *3D Photography Using Context-Aware Layered Depth Inpainting.* CVPR 2020. https://openaccess.thecvf.com/content_CVPR_2020/html/Shih_3D_Photography_Using_Context-Aware_Layered_Depth_Inpainting_CVPR_2020_paper.html
2. Depth Anything 3, official implementation: https://github.com/ByteDance-Seed/Depth-Anything-3
3. RealEstate10K, official dataset: https://google.github.io/realestate10k/download.html
4. LucidDreamer, official project: https://luciddreamer-cvlab.github.io/
5. Stable Diffusion inpainting, source model: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting
