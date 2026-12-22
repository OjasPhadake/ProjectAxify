# SPEC: Rate–Distortion Optimal Local-δ Medial Axis Image Codec

**Working name:** Adaptive δMA codec (builds on the split, topology-aware compression project)
**Owner:** Ojas Phadake
**Status:** Draft v0.1, 21 Dec 2026

---

## 1. Problem

The δ-Medial Axis (δMA; Marie, Labbani-Igbida & Mouaddib, *Pattern Recognition* 56, 2016) prunes a discrete medial axis with a single global parameter δ. That one value has to cover the whole image:

- If δ is set high, the representation is cheap, but thin and fine structures get destroyed.
- If δ is set low, detail is preserved, but noisy and flat regions waste bits on spurious branches.

Medial-axis compression of grayscale and colour images (DMD → CDMD → SDMD → 3S-DMD, from Telea's group) already works through threshold-set decomposition. Those methods control simplification with **saliency heuristics**, though. 3S-DMD's simplification is already spatially varying: it keeps points where `σ·2^(μ−1) > δ` (μ = image saliency), which is equivalent to a local threshold `δ·2^(1−μ)`. SDMD also makes one storage-driven choice, encoding the upper or lower threshold set per layer. But we found none that chooses the pruning threshold by minimizing **coded bits plus distortion**, and none that uses δMA. (Their δ is a saliency threshold, not the δ of δMA.)

**Gap:** in the literature checked so far (section 3), no medial-axis codec chooses local δMA pruning by minimizing actual coded bits plus distortion across the threshold-set layers of grayscale and colour images.

**Not claimed as new:** spatially varying simplification (SSDMD, 3S-DMD), or pruning that trades skeleton simplicity against reconstruction error (Shen et al. 2012; Gierke & Peter 2025).

## 2. Goals / Non-goals

**Goals**
1. A per-region δ map chosen to minimize `J = D + λ·R`.
2. δMA as the per-layer skeletonizer in a threshold-set grayscale/colour pipeline.
3. Topology-aware split encoding of the MAT, plus entropy coding.
4. Joint allocation of the bit budget across layers, δ values and colour channels.
5. A reproducible benchmark and an open-source, pip-installable library.

**Non-goals (v1)**
- Beating neural codecs on natural photographs.
- Video.
- Real-time encoding. Decoding should be fast; encoding is allowed to be slow.

## 3. Positioning against prior work

| Work | What it does | Difference from this project |
|---|---|---|
| δMA (Marie et al. 2016) | Single-δ robust discrete medial axis for binary shapes | Makes δ local and R-D optimal, and extends it to gray/colour |
| λ-medial axis / DLMA (Chaussard et al.) | Single-λ filtered medial axis | Same limitation of one global parameter |
| DMD / CDMD / SDMD (Telea group, 2013–2021) | Threshold sets + saliency-pruned MATs (+ splines in SDMD) | Swaps in δMA and replaces the heuristic threshold with R-D optimized local δ |
| Saliency DMD / 3S-DMD (Wang et al. 2021, 2023) | Saliency map controls local simplification; in 3S-DMD this is equivalent to a spatially varying threshold | The local control here is driven by bits and distortion, not perceived importance |
| Skeleton pruning as a trade-off (Shen, Bai, Yang & Latecki, 2012) | Greedily removes end branches to minimize α·(area error) + log(skeleton length), preserving topology | Uses skeleton length, not coded bits; no δMA, no codec; binary only |
| Skeletonisation scale-spaces (Gierke & Peter, 2025; arXiv 2503.03450, 2509.21398) | Greedily removes the skeleton points that add least reconstruction error; evaluated on CE-Shape-1 | Counts skeleton points and leaves entropy coding out of scope; no δMA; binary only |
| Compressing binary images with the MAT (Mühlhaus, bachelor's thesis, Saarland Univ., 2020) | Cited by Gierke & Peter for entropy considerations | **Unknown: text not found yet** |
| Morphological decomposition via minimum set cover (Farazmanesh & Tavakoli, JMIV 2018) | Compresses binary images; cites δMA | **Unknown: full text not read yet** |
| R-D optimal skeleton shape coding (Wang, Schuster, Katsaggelos & Pappas, ICIP 2001 / TIP 2003; `tip_skeleton.pdf`, read in full) | "Skeleton" = midpoints between the left and right edge in each pixel row, with the horizontal distance. A 4-D DAG shortest path places the control points of both signals jointly. Beats optimal polygon outlines on the "Kids" and "Weather" video shapes | No medial axis, no disks, no pruning or choice per branch; several skeletons are optimized independently. **To cite, not to claim:** joint DAG placement of skeleton and distance corners, and "skeletons beat outlines" |
| Scale-adaptive pruning (Miklos et al., scale axis, 3D) | Adaptive feature ordering instead of one uniform threshold | Aimed at 3D shape stability, not compression |
| Variational pruning (Rong & Ju, SGP 2023) | Global significance measure for MA pruning | Not tied to rate or reconstruction error |

**Novelty check (22 Dec 2026):** screened the papers citing δMA (2016), saliency DMD (VISAPP 2021) and SDMD (J. Imaging 2021) in OpenAlex and Semantic Scholar, mostly by title, and ran topic searches. No paper found that makes the claim in section 1.

**TODO before claiming novelty:**
- [ ] Read Farazmanesh & Tavakoli 2018 in full (doi:10.1007/s10851-018-0825-x).
- [ ] Get Mühlhaus 2020 (ask Pascal Peter's group at Saarland).
- [x] Read Wang, Schuster, Katsaggelos & Pappas (TIP 2003) in full. No overlap with the claim in section 1.
- [ ] Read J. Wang's thesis, *Dense Medial Descriptors for Image Compression and Manipulation* (Groningen, 2022).
- [ ] Repeat the "cited by" pass in Google Scholar.
- [ ] Search patents properly (only one web search so far).

## 4. System overview

```
                 ┌──────────────────────────── encoder ───────────────────────────┐
input image ──► colour transform ──► layer selection ──► per-layer δMA ──► MAT coding ──► bitstream
 (RGB)          (RGB / YCbCr)        (L of 256 levels)    with δ(x) map     (split topo +
                                            ▲               ▲                entropy / splines)
                                            └──── R-D optimizer (λ) ────┘
                 └────────────────────────────────────────────────────────────────┘

bitstream ──► decode MATs ──► rasterize disks per layer ──► stack layers ──► interlayer interpolation ──► colour inverse ──► output
```

## 5. Components

### 5.1 Colour transform
- Options are RGB, YCbCr and HSV, selected by a config flag.
- CDMD reported that YCbCr gives roughly 2× the compression of RGB but makes layer control harder. Section 5.5 is intended to address this.
- Chroma channels may get coarser δ and fewer layers than luma.

### 5.2 Layer selection
- An 8-bit channel gives 256 nested threshold sets `T_v = {p : I(p) ≥ v}`.
- The baseline is CDMD's cumulative-histogram merging (target L ≈ 20–40, minimum perceivable difference 5).
- v2 makes L part of the joint R-D allocation in 5.5.

### 5.3 Per-layer δMA with local δ(x)
- Region partition options:
  - (a) Quadtree blocks over the layer
  - (b) Skeleton branches (δ per branch)
  - (c) Superpixels
- Each region r picks δ_r from a discrete set `Δ = {δ_1 < … < δ_K}` (e.g. K = 8).
- δMA pruning at a point uses the δ of the region the point belongs to. Boundary handling between regions needs care, because a branch can cross a region border. Default: assign each branch to the region holding its endpoint farthest from the junction.
- **Topology is a measured option, not a hard rule.** Plain δMA already breaks it: where a neck is thinner than δ, the skeleton usually splits (51 of 63 random test shapes with such a neck, 1 of 286 without).
  - Always report how often each method changes the number of connected pieces or holes in the reconstruction.
  - `preserve_topology` option: when on, reject any local choice that changes the topology of the layer's reconstruction. Compare on and off at equal bits (ablation 7).
  - Possible advantage to test: local δ can stay small at necks and be large elsewhere, which a single global δ cannot.

### 5.4 R-D optimizer
- Objective per layer: `min_{δ_r, ε_r} Σ_r [ D_r(δ_r, ε_r) + λ·R_r(δ_r, ε_r) ]`, where ε is the allowed radius error (5.6).
- **The δ map costs no bits.** The decoder only needs the points and radii that survive pruning, never δ.
- D is the reconstruction error for the layer: pixel XOR for binary, MSE or (1 − MS-SSIM) on the final image.
- R is the bits for the MAT points, radii and topology, as measured by `mat_coding.py`.
- Solvers, in order of effort:
  1. Independent greedy choice per region. This ignores interactions between neighbouring regions.
  2. Quadtree prune-and-merge with Lagrangian cost, in the style of Shukla/Dragotti R-D tree coding.
  3. DAG / dynamic programming along skeleton branches, in the style of Wang–Katsaggelos.
- λ sweep traces the R-D curve.

### 5.5 Joint allocation (v2)
- A single λ is shared across layers and channels, so the bit budget flows to wherever it lowers distortion most.
- Decision variables: which layers to keep, the per-layer δ maps, and the per-channel budget.

### 5.6 MAT encoding
- Split encoding that preserves topology (from the existing project): decompose the skeleton graph into branches at junctions and encode the junction graph separately.
- Per branch: chain-coded points (always exact so far), plus the radius sequence. Exact radii take over 70% of the bits, so radii are approximated, with a maximum error ε in pixels:
  - `round`: every radius rounded. Better below about 2% wrong pixels.
  - `lines`: straight pieces of radius against length along the branch. Better above that, but cannot get below about 1.2% wrong pixels (`round`: about 0.8%) with ε ≥ 0.25.
  - `mat_polylines.py`: positions and radii together as straight pieces. Needs 40–51% fewer bits than the above at 2–10% wrong pixels.
  - Later option: B-splines for points and radii, as in SDMD.
- Entropy coder: arithmetic coding with context modelling. Start with a simple adaptive model.

### 5.7 Decoder
- Rasterize the union of disks for each layer, then stack the layers.
- Linear interpolation between consecutive kept levels removes banding.

### 5.8 Learned δ predictor (optional, v3)
- A small CNN maps an image patch to a δ map, trained to imitate the slow optimizer from 5.4.
- Purpose: encoding speed. It also makes the work fit ML venues.

## 6. Evaluation

**Datasets**
| Setting | Dataset |
|---|---|
| Binary | MPEG-7 CE-Shape-1, Kimia shapes |
| Gray / colour (direct comparison) | CDMD 100-image benchmark (10 classes) |
| Natural photos | Kodak (24 images); optionally CLIC subset |
| Graphics-like | Text, cartoon, scientific visualization classes (where MAT codecs are strongest) |

**Metrics**
- Rate in bits per pixel, plus compression ratio for comparison with CDMD/SDMD.
- Distortion: PSNR, MS-SSIM. For binary: Hausdorff, Jaccard.
- Full R-D curves and BD-rate against each baseline.
- Encode and decode time.

**Baselines**
- **Gray / colour:** JPEG, JPEG2000, BPG (or HEVC-intra), CDMD, SDMD, and saliency-driven DMD (3S-DMD).
- **Binary:** lossless CCITT Group 4 (and JBIG2 if available), which any lossy result must clearly beat in bits; a lossy outline coder (polygons, `contour_coding.py`); global-δ δMA with the best δ and ε **per shape** (the most important ablation), Shen-style branch pruning, and Gierke & Peter's greedy point removal. All use the same MAT encoder, so that differences come from pruning alone.

**Ablations**
1. Global δ vs local δ, holding everything else fixed.
2. Each partition type (quadtree / branch / superpixel).
3. Each solver (greedy / quadtree / DAG).
4. Exact, rounded and straight-line radii.
5. Each colour space.
6. Split topology-aware encoding vs naive point encoding.
7. With and without the `preserve_topology` option (5.3), compared at equal bits. Gierke & Peter report up to 80% lower error than branch pruning at equal skeleton size without it, but that counts points, not bits.

**Success criteria (v1)**
- Local δ beats the best global δ **chosen per shape** by ≥ 10% BD-rate on MPEG-7 binary shapes, with the same radius coding. (One δ for all shapes is too weak: choosing δ per shape already beats it by about 17%.)
- On MPEG-7, needs clearly fewer bits than lossless Group 4 at ≤ 1% wrong pixels.
- On the CDMD benchmark, the codec beats CDMD at equal MS-SSIM.
- On the graphics-like classes, it is competitive with or better than JPEG2000.

**Grayscale go/no-go test (M4, 22 Dec 2026).** 12 images (first example of each sub-class in the SDMD authors' repository, github.com/WangJieying/SDMD-resources), up to 14 threshold set layers at 600 pixels, 3 quality levels, SSIM on grayscale at full size.
- SDMD's published sizes and SSIM were recomputed and match (sizes include colour; ours are grayscale only, and we shrink the image first).
- Skeletons reach SDMD's SSIM on 6 of 12 images, with 13–32% of its bytes. On the other 6 they never reach it: 14 layers at 600 pixels are not enough.
- AVIF (grayscale, also allowed to shrink) beats skeletons on 12 of 12, by a factor of 1.1 to 6.3 (geometric mean 3.3).
- On the 7 images where the two can be compared, skeletons need about 25% more bytes than outlines.
- Limits: a quick encoder (one δ start, two tuning passes), nothing shared between layers, one quality measure, and no CDMD run (needs a GPU).

**Results with the shortest path solver (M3, 70 shapes, 22 Dec 2026).** BD-rate with 95% bootstrap intervals over shapes; negative means fewer bits.
| Comparison | BD-rate |
|---|---|
| Choice per branch (local δ) vs one δ per shape, both with the solver | −6.8% [−9.7, −4.1] |
| Solver vs the M2 search, choice per branch | −3.9% [−4.8, −3.2] |
| Solver vs the M2 search, one δ per shape | −3.9% [−5.1, −2.9] |
| Choice per branch with the solver vs outlines with curves | +8.0% [+2.0, +15.0] |

- **The 10% criterion is not met**, and a better solver does not help: single δ gains as much from it as local δ. The gain does grow with the error: −5.3% at 1% wrong pixels, −10.5% at 5%.
- Against outlines: +22% at 1% wrong pixels, no clear difference from 3% up. The outlines did not get a shortest path solver, so this comparison now slightly favours skeletons.

**Earlier results (M2, same shapes).** BD-rate with 95% bootstrap intervals over shapes; negative means fewer bits.
| Comparison | BD-rate |
|---|---|
| Choice per branch (local δ) vs one δ per shape, both tuned | −7.2% [−10.7, −3.8] |
| Same, with 8 instead of 3 starting points for one δ | −6.7% [−10.3, −3.3] |
| Tuning the corners, one δ per shape | −31.6% [−33.8, −29.5] |
| Choice per branch vs outlines with curves, both tuned | +12.4% [+6.0, +19.9] |
| Best of skeleton and outline per shape vs outline only | −5.2% [−7.4, −3.4] |

- The first success criterion (at least 10%) is **not met**: local δ helps, but by about 7%.
- The second is **met**: about 1,270 bits at 1% wrong pixels, against 4,146 for lossless Group 4.
- Topology changes in about 30% of the results for every method, outlines included.
- The three-starts comparison and the 8-start one use slightly different λ ranges.

## 7. Software

All work happens in this repo. Existing `src/` files are fixed and extended in place, and new files are added to `src/` only where nothing suitable exists.

```
ProjectAxify/
├── src/
│   ├── dma.py                      # (existing) distance transform, δMA; add local δ(x)
│   ├── utility.py                  # (existing) shared helpers
│   ├── generate.py                 # (existing) binarization
│   ├── compress_blackwhite.py      # (existing) binary encoder
│   ├── reconstruct_blackwhite.py   # (existing) binary decoder, disk rasterization
│   ├── compress_greyscale.py       # (existing) threshold-set layers, layer selection
│   ├── reconstruct_greyscale.py    # (existing) layer stacking, interpolation
│   ├── compress_colour.py          # (existing) colour transform, per-channel encoding
│   ├── reconstruct_colour.py       # (existing) colour decoder
│   ├── ssim.py                     # (existing) extend with the other metrics
│   ├── mat_coding.py               # (new) split topology encoding, entropy coder, bitstream
│   ├── mat_polylines.py            # (new) skeleton as straight pieces of position and radius
│   ├── contour_coding.py           # (new) lossy outline coder with sharp or smooth corners, baseline
│   ├── rd_optimizer.py             # (new) choice per branch, corner tuning, shortest path solver
│   ├── grey_layers.py              # (new) threshold set layers: levels, coding, rebuilding, SSIM
│   ├── delta_map.py                # (new) heatmap of the implied local δ
│   └── benchmark.py                # (new) datasets, R-D curves, BD-rate, baselines
├── tests/                          # (new) correctness tests
├── axify_webapp.py                 # (existing) must keep working
└── axify.ipynb                     # (existing) must keep working
```
- Python with NumPy/SciPy first. Move δMA to C++ (pybind11) only if speed becomes a problem.
- The web app runs the `src/compress_*.py` files as scripts, and the notebook imports functions from `src/`. Keep the script behaviour, image paths, and function names and arguments they rely on, and check both after changing shared code.
- Bitstream changes make old `.axy` files unreadable, so add a format version to the header.
- Ship a bitstream format spec, a pip package built from this repo, and reproducible benchmark scripts.

**Fix first (before M1), done 22 Dec 2026:**
- [x] Disk drawing rounded the radius up and cut off the right and bottom edges, in all three decoders. Now one shared `fill_disk` in `utility.py`.
- [x] `integer_transforms`: some squared distances were wrong. Now matches brute force exactly.
- [x] `test_segment` compared a squared distance with δ. δ is now a plain distance in pixels, so the same δ prunes harder than before.
- [x] `format_dma`: skeletons touching the image border produced negative coordinates.
- [x] Tests in `tests/test_binary_core.py`, including exact reconstruction with no pruning.
- [x] Checked against the 2016 paper (`paper.pdf`). δ is a plain distance, compared with `≥`. Fixed to match: exact-mode distances (Algorithm 2), the midpoint in fast mode (Algorithm 5), pixels on the image edge (Algorithm 4), and the choice between tied projections.
- Deliberate differences from the paper's pseudocode: `≥ δ` instead of `> δ` (follows Definition 3; the pseudocode loops forever at equality), and a minimum step of 0.001 px.

## 8. Milestones

| # | Milestone | Output |
|---|---|---|
| M1 (done) | Global-δ δMA baseline + binary R-D harness on MPEG-7 | Baseline curves |
| M2 (done) | Local δ per branch + greedy solver (binary). Quadtree not done | About 7% fewer bits: below the 10% target |
| M3 (solver done; baselines and `preserve_topology` not) | Branch-wise DAG solver, choosing δ and radius error together | Full binary result → **DGMM / ICIP paper** |
| M4 | Threshold-set gray pipeline + CDMD benchmark | Gray results |
| M5 | Colour + joint allocation | Colour results |
| M6 | Splines, entropy coder tuning, full baselines and ablations | **Journal paper** (Pattern Recognition / TIP) |
| M7 (opt.) | Learned δ predictor | ML-venue extension |

## 9. Target venues

- **Conferences:**
  - DGMM, the natural fit for discrete medial axis work
  - IEEE ICIP
  - DCC, if the R-D results are strong
  - VISAPP / GRAPP, the DMD line's home
- **Journals:**
  - Pattern Recognition, where δMA was published
  - IEEE TIP
  - Signal Processing: Image Communication
  - Pattern Recognition Letters
  - CVIU
  - JMIV
  - Computers & Graphics
- **Stretch:** CVPR/ICCV/NeurIPS only if M7 grows into a real learned-compression contribution.

## 10. Risks / open questions

- **Skeletons still lose to outline coding on binary shapes, but much less than before.** M3 (70 MPEG-7 shapes, everything tuned for J): skeletons as straight pieces with a choice per branch need +8.0% bits against curved outlines (95% interval +2.0 to +15.0%): +22% at 1% wrong pixels, about level from 3% up. Before (M1) they needed more than twice the bits. This also threatens the gray/colour pipeline, since each threshold-set layer is a binary shape. Shapes with notched edges (`device6-1`, `device8-1`) are worst, elongated ones (`guitar-1`, `pencil-1`) best. Mitigation: choose skeleton or outline per shape (−5.2% against outlines only).
- **Small samples mislead.** On 8 shapes skeletons seemed to beat outlines by 7–13%; on all 70 they do not. Report only 70-shape results with confidence intervals.
- **Interactions between regions.** Pruning in one region changes the topology seen by its neighbours, so greedy choices may be inconsistent. Mitigation: the DAG/tree solvers, plus the topology check.
- **Natural photos.** MAT codecs lose to transform codecs on texture. Frame the contribution around graphics-like content, interpretability and a vector/editable representation.
- **Open:** which distortion measure should drive optimization, binary per layer or final-image MS-SSIM?
- **Open:** should δ vary across layers as well as within them? Proposal: let each layer have its own map.