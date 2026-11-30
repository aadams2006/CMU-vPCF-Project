# November 30 research follow-up

## Inspect the vectors behind a cluster

Download [the standalone member browser](../../Results/Material_Validation/member_vectors_20261130/inspect_vectors.html) and open it in a current browser. Select the model, cluster, site, and peak to see the displacement arrow and fitted values. All data are embedded. For spreadsheet analysis, start with [the seed-42 peak lookup](../../Results/Material_Validation/member_vectors_20261130/meeting_peak_lookup.csv.gz). Decompress it and filter a column such as IDEC_k3 to the desired cluster. Within that cluster, filter sample_idx to see one measured vPCF. Each row is one HDF5 peak with signed vertical and horizontal displacement, two fitted widths in displacement pixels, and ellipticity. The origin is already subtracted. The 30,992 records retain the original peak order across all 380 sites. For example, the [IDEC three-group gallery](../../Results/Material_Validation/member_vectors_20261130/IDEC_k3_seed42.png) shows the actual peak patterns nearest to, midway from, and farthest from each latent center. Distances rank sites within the corresponding fit only.

[Site features](../../Results/Material_Validation/member_vectors_20261130/sites.csv) contain image coordinates, truth, seven original image statistics and the seven standardized model inputs. [Memberships](../../Results/Material_Validation/member_vectors_20261130/memberships.csv.gz) adds each site's three latent coordinates and full soft assignment vector for DEC/IDEC, K=3/6, seeds 42–46. Join on sample_idx after selecting a method, K and seed. Q values are normalized clustering affinities. The unused q columns in K=3 are blank. Cluster IDs are local to a fit. Each sample_idx indexes the source HDF5 image /experiments/vpcf_images and its variable-length /experiments/vpcf_peaks entry. This lookup preserves physical peak positions that cannot be reconstructed uniquely from seven summary statistics.

## Move the graph

The frozen, orientation-aware encoder uses both absolute origin-relative coordinates and relative edges. For each of 51 enrolled references, translate every noncentral peak by a common vector while keeping the synthetic origin fixed. Rebuild the graph, including radii, edges and neighbor selection. Test both signs of both axes. This simulates a registration error in displacement space. Moving the coordinate frame and origin together leaves the displacements unchanged and gives 51/51 correct. A rigid translation of the source specimen is a different measurement experiment. All offsets below use displacement pixels.

| Offset | Family correct | Exact phase/view correct |
|---:|---:|---:|
| 0, clean | 51/51 | 51/51 |
| 0.5 | 204/204 | 191/204 |
| 1 | 204/204 | 188/204 |
| 2 | 202/204 | 179/204 |
| 4 | 197/204 | 171/204 |
| 8 | 183/204 | 153/204 |

The two 2-pixel family errors are reciprocal horizontal confusions between Ortho-Pca21_010 and Ortho-Pbca_010. Four directions repeatedly probe the same 51 references. A separate angular test rotated peak centers about the origin. Mean fitted width and ellipticity, the shape features actually used by the encoder, were preserved. Family recognition was 50/51 at −5°, 49/51 at +5°, 37/51 at each quarter turn, and 49/51 at 180°. These numerical rotations test orientation sensitivity. A phase-specific symmetry equivalence or a physically correct reindexing of a zone axis requires crystallographic evidence. [Per-reference predictions](../results/shift_tuning_20261130/frozen_predictions.csv)

## Reference diversity and hyperparameter selection

Split phase/view reference identities within each family into 31 fit, 10 development and 10 final identities. All six families occur in every partition. Train the encoder and construct prototypes on fit identities only. Query the nearest enrolled view and score its family when the true view is absent from the gallery. This is a harder task than perturbing an enrolled reference. The split does not establish independent specimens or guarantee distinct symmetry classes.

Six deterministic 40-epoch fits crossed edge-distance loss weights 0, 0.1 and 1 with training coordinate jitter of 0.002 or 0.01 normalized units. Development score gives equal weight to each family and to clean versus 2-pixel offsets, averaging over four directions. All six reached 0.500. The pre-specified first-trial tie rule selected the original settings (0.1, 0.002). On the untouched final identities, the selected fit recognized 5/10 clean families and 19/40 offset queries. The combined family-balanced score was 0.40625. This small search found no improvement. The selected checkpoint is a separate 31-reference experimental model. The deployed 51-reference checkpoint retains SHA-256 54c7088f6ea124c40ad13dacfdd2e5355c9c685b5d8384f658446352cb3d44fe. [Trials and saved model](../results/shift_tuning_20261130)

## Original-image noise and graph diagnostics

Use the 51 original, processed HAADF clean rasters from the successful November replay. Inject independent Poisson draws at maximum expected counts 10, 30, 100, 300 and 1,000 for seeds 101, 202, 303, 404 and 505. Each job repeats atom detection, Gaussian localization, vPCF formation and peak fitting. The runner reuses 12 matching pilot draws and resumes by condition. Clean scoring uses the 51 matched original-image extraction records. Graph or extraction failures count as incorrect.

The scorer compares noisy peaks to the corresponding clean extraction with a one-to-one assignment. The gate is one quarter of that clean reference's median nearest-neighbor spacing. Among in-gate pairs it maximizes cardinality, then minimizes total Euclidean displacement. Missing and extra counts refer to unmatched peaks under that gate. Width change averages the absolute change across both fitted sigmas and all matched pairs. These are diagnostics of association. The same perturbation can simultaneously alter positions, widths, and topology. The 1,000-count Monoclinic_001 seed-101 pilot failure had four missing peaks, zero extra peaks, mean matched displacement 0.0424 pixels and mean absolute width change 0.0225 pixels.

The first complete 51-reference block at 1,000 counts and seed 101 gave 44/51 exact labels and 50/51 families. Monoclinic_001 was the only family error. This one-seed result is a checkpoint of the larger experiment. [Coverage and scored predictions](../results/original_noise_scored_20261130)

## Boundary spatial validation

The source DM3 calibration is 0.01 nm per image pixel. The H5 stores peak coordinates, sites, origins, shapes and rasters, but contains no generating window or contributing atom IDs. Alex confirmed the generating script is unavailable. The reference-image displacement calibration applies to the separate library-image pipeline. The conservative possible support is the entire 500 × 500 pixel boundary image. Under that bound no train/test pair from this image can be certified disjoint. No separate labeled boundary parent was identified. Thus buffered validation and a physical interface width remain unresolved. All 85 Unknown sites retain their vectors and assignments. Only the 295 known phase/view labels support material scoring. Interface membership remains unverified for every site.

## Reproduce

From Phase Boundary Testing, with project Python, run Material_Validation/inspect_member_vectors.py and PIGNN/scripts/shift_and_tune.py. Run Material_Validation/build_vector_browser.py after inspection to regenerate the standalone viewer. The inspection uses the original H5 and archived November fits. If the prior fit directories are absent, extract Results/Material_Validation/member_vectors_20261130/meeting_fit_inputs.zip into Results/Material_Validation. It contains the exact inputs, truth and learned output arrays used in the lookup.

For original-image extraction, use the producer environment and its installed vpcffit source. If needed, regenerate the cached clean inputs with PIGNN/scripts/extract_original_haadf.py using --counts and --seeds with empty lists, --shards 3, and --shard-index 0, 1 and 2 in separate runs. Name their output directories PIGNN/results/original_haadf_clean_20261116_shard0 through shard2. Run PIGNN/scripts/full_noise_sweep.py --producer PATH --workers 4 in that environment, then PIGNN/scripts/summarize_full_noise.py in project Python. The ordinary scorer requires all 1,275 unique conditions before writing the final curve. Its explicit --snapshot option produces partial denominators and records coverage separately.

