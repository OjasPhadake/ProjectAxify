# Decisions

One line each, oldest first. **[you]** = you decided or approved it. **[me]** = I decided it.

## 22 Dec 2026, before you left
- [you] Do the novelty check before writing code.
- [you] Narrow the novelty claim: local δMA pruning chosen by real coded bits plus distortion.
- [you] Work in this repo's own files; no separate `adaptive_dma/` package.
- [you] Fix the existing δMA code first (disk drawing, distance transform, δ units).
- [me] Fix `format_dma` too: it produced negative coordinates at image borders.
- [you] Web app δ presets lowered to 1.41 (B/W, gray) and 1.22 (colour) to keep quality.
- [me] Use `≥ δ` as in the paper's definition, not `> δ` as in its pseudocode, which can loop forever.
- [me] Break ties between nearest background pixels as the paper's text says, not as its Algorithm 1 does.
- [you] Topology is a measured option, not a hard rule (plain δMA already breaks it at thin necks).
- [me] Benchmark on 70 MPEG-7 shapes (first of each class) to keep runs short.
- [me] Dataset downloaded from imageprocessingplace.com; the original Temple University links are dead.
- [me] Keep `paper.pdf`, the dataset and the benchmark results out of git.
- [you] Approximate the radii, since exact ones take over 70% of the bits.
- [you] Baselines: lossless G4, and the best δ per shape instead of one δ for all.
- [you] The δ map costs no bits, because the decoder never needs δ.
- [you] Test a lossy outline coder. Result: it needs less than half the bits of skeletons.
- [me] Pass mark for skeletons as straight pieces: within about 20% of the outline coder's bits.
- [me] Dropped the idea of drawing disks slightly smaller: it made straight pieces worse.

## While you are away
- [you] I lead the research on my own, following the current direction and the spec.
- [me] Nothing is committed, pushed or published; everything stays in this folder for you to review.
- [me] Fixed a bug in my new drawing code (shapes came out one pixel too fat) before judging skeletons.
- [me] Added tighter error limits for straight pieces, because position and radius errors add up.
- [me] `benchmark.py --parts` reruns only one method, so experiments stay short.
- [me] Pass mark result (70 shapes): straight-piece skeletons need +7% bits vs outlines at 10% error, +12% at 5%, +22% at 3%, but +114% at 1%. Close enough at 3% and above, so continue to local δ (M2).
- [me] Local δ is done per branch (spec option b), not per quadtree block: keep or drop each branch, with its own accuracy.
- [me] Pieces are drawn with an exact formula instead of many sampled disks: faster and no gaps.
- [me] Skeletons are split by longest path first, so limbs stay whole and spurs become separate branches.
- [me] Local δ starts from four global δ values and rejoins limbs after dropping spurs, to avoid bad local choices.
- [me] After choosing branches, single corners may move by one unit if that lowers J (wrong pixels + λ × bits).
- [me] Loosened one new test from 5% to 6% error: thinning a small round shape to one pixel already costs about 5%.
- [me] First local δ result (8 shapes): 15-26% fewer bits than the best global setting per shape, and 6-20% fewer than outlines at 2-5% error. Not trusted yet.
- [me] To be fair, the outline coder and the global-δ baseline get the same corner fine-tuning as local δ.
- [me] With equal tuning (8 shapes) the local δ gain vanished: equal to one δ per shape at 3%, worse at 2% and 5%. Tuned outlines win nearly everywhere. The earlier 15-26% gain came from the tuning, not from local δ.
- [me] Local δ should never lose to one δ, so the optimizer was getting stuck. It now starts from the best single-δ solutions and picks by real bits.
- [me] Found a bug in my corner tuning: moving a branch did not move the branches attached to it, so decoded skeletons came out wrong (up to 72% error). The "gain vanished" result above is therefore invalid and is being redone.
- [me] Redone after the fix (8 shapes, equal tuning): skeletons need 11-18% fewer bits than polygon outlines at 3-7% error, about the same at 2%, and more at 1%. Local δ saves only 1-7% over the best single δ per shape.
- [me] Adding a tougher rival before believing this: outlines with smooth curves, since disks give skeletons curves for free.
- [me] Every method now gets several starts and keeps the best by real bits, so no method wins through luckier tuning.
- [me] Curved outlines, 8 shapes: skeletons still need 7-13% fewer bits at 3-5% error, equal at 2%, more at 1%. Local δ saves only 0-3% over a tuned single δ (target: 10%).
- [me] Running all 70 shapes (about 25 min) to settle both, without straight-sided outlines: curved ones include them and scored the same.
- [me] "Skeletons beat outlines" is not a new claim: a 2003 paper (Wang, Schuster, Katsaggelos, Pappas) says so in its abstract. I could not open the full text; please download it.
- [me] 70-shape result overturns the 8-shape one: skeletons do NOT beat outlines. +12% bits on average (95% interval +6 to +20%), +26% at 1% error, about level from 3% up.
- [me] Local δ saves 7.2% over a tuned single δ (95% interval 3.8 to 10.7%). Real, but below the 10% target. Checking whether extra search effort explains it.
- [me] Lesson: 8 shapes were too few to judge anything; conclusions now need all 70 with confidence intervals.
- [me] Search effort does not explain the local δ gain: still 6.7% (3.3 to 10.3%) when single δ gets 8 starts.
- [me] Choosing skeleton or outline per shape saves 5.2% against outlines alone.
- [me] Stopped here, before M3 and grayscale: the 10% target was missed, so the direction is yours to choose.

## After you came back
- [you] Build the better solver (M3) next.
- [you] Added the 2003 paper as `tip_skeleton.pdf`. [me] Kept it out of git, like `paper.pdf`.
- [me] Read the 2003 paper: its "skeleton" is row-by-row midpoints, with no medial axis, no pruning and no branch choice. Our claim survives; its shortest-path (DAG) idea must be cited, not claimed.
- [me] New solver: a shortest path places the corners of each branch, and may also cut a branch short or drop a whole subtree.
- [me] Single δ gets the same solver without cutting or dropping, so the comparison shows the effect of local δ only.
- [me] The shortest path solver alone was no better than the old search (8 shapes), so it now starts from the old search's best solutions, for single and local δ alike.
- [me] Combined solver, 8 shapes: 2-3% better cost, but single δ gains as much as local δ, so the gap between them shrinks. Running all 70 shapes before concluding.
- [me] Stopped the first 70-shape solver run after 48 minutes: it had nearly used up the computer's memory. No results were lost from earlier runs, but that run has to start again.
- [me] The benchmark now saves each shape as it finishes, can resume, and uses a fresh worker per shape so memory cannot build up.
- [me] Re-measured the untuned straight pieces: the stored numbers were from before the branch splitting improved. The main comparisons are not affected.
- [me] Solver result (70 shapes): everything needs 3.9% fewer bits, but local δ still saves only 6.8% over single δ (95% interval 4.1 to 9.7%). The 10% target is missed, and a better solver does not change that.
- [me] Against outlines, skeletons now need +8.0% bits (2.0 to 15.0%), about level from 3% error up. The outlines did not get the new solver.
- [you] Show local δ as a heatmap over the shapes. [me] Added `src/delta_map.py`; it maps the implied δ, since the optimizer keeps, cuts or drops branches and never picks a δ.
- [you] Start the quick grayscale go/no-go test. If skeletons don't come close to CDMD, write up the black-and-white result instead.
- [me] The SDMD authors (CDMD's successor) published images, results and sizes. I recomputed them and they match, so SDMD is the grayscale rival; CDMD itself needs a GPU this machine lacks.
- [me] Test images: the first example of each of their 12 sub-classes, chosen before seeing any of our results.
- [me] First check: AVIF beats SDMD on 11 of 12 images at equal size, and 14 layers with free shapes still score below AVIF on most images. Finishing the skeleton vs SDMD test anyway, as agreed.
- [me] Fixed a bug found by a new test before it reached any result: round layers could lose their whole skeleton.
- [me] Grayscale result (12 images): where skeletons reach SDMD's quality (6 of 12) they need 3 to 8 times fewer bytes, but they do not reach it on the other 6. Ours is grayscale only and shrinks the image first; SDMD does neither.
- [me] AVIF beats skeletons on all 12 images, needing about 3.3 times fewer bytes at equal quality. Outlines do about as well as or better than skeletons too.
- [me] My recommendation is no-go for grayscale compression. Waiting for you to decide.
- [you] Commit and push, then build the two missing baselines. [me] Pushed to the branch `local-delta-codec`, not `main`, because `main` is shared.
