# Blind steganalysis of audio by feature-based classification

An audio counterpart of

> D. D. Shankar and A. S. Azhakath, *Blind steganalysis-driven secure transmission
> validation using feature-based classification in JPEG images*,
> Intelligent Systems with Applications **29** (2026) 200623.

The classifier side is kept identical to the paper — SVM and SVM-PSO, six kernels,
four sampling schemes, 10-fold cross-validation, calibration, 50 % payload. What
changes is the carrier and, necessarily, the features: this repository proposes an
audio feature set and then measures whether it earns its place.

---

## 1. How the paper maps onto audio

| Paper (JPEG) | Here (16-bit PCM audio) | Where |
|---|---|---|
| 256×256 image | 2 s mono clip; 16 kHz by default, 44.1 kHz for the ESC-50 runs | `config.py` |
| 8×8 DCT block | 512-sample DCT-II frame | `transform.py` |
| JPEG quantisation table | frequency-increasing step ladder `q(k) = q₀(1 + γk/K)` | `transform.py` |
| calibration: crop 4 px, recompress | calibration: shift framing by 256 samples, re-quantise | `transform.py` |
| LSB replacement (spatial) | LSB replacement on PCM samples | `embed.py` |
| LSB matching (spatial) | ±1 matching on PCM samples | `embed.py` |
| pixel value differencing | **sample value differencing (SVD)** on sample pairs | `embed.py` |
| F5 (DCT) | **F5-A**: magnitude decrement of quantised DCT coefficients | `embed.py` |
| 274 features | 274 mirrored + **63 proposed audio features** = 337 | `features.py` |
| SVM / SVM-PSO, 6 kernels, 4 samplings | unchanged | `kernels.py`, `classify.py` |

Two analogies deserve a note.

**Calibration.** The paper crops four pixels so the 8×8 grid falls out of sync,
then recompresses, which strips the embedding while preserving the cover
statistics. Shifting the audio framing by half a frame desynchronises the frame
grid in exactly the same way. The measured benefit is the same too: turning
calibration off costs about 12 accuracy points (§4 below).

**The cover must already be coded.** In the paper every cover *is* a JPEG, so F5
rewrites coefficients that are already quantised. Embedding F5-A into raw PCM
would instead stamp the quantisation round trip onto every sample, and the
classifier would detect that artefact rather than the steganography. So covers are
passed through analysis/synthesis once first (`dataset.codec_roundtrip`). The
round trip is exactly idempotent afterwards, and F5-A at 0 % payload is a verified
no-op, so the only cover-to-stego difference is the payload.

---

## 2. The proposed audio feature set (337 dimensions)

Groups 1–7 mirror Table 3 of the paper one for one, reading the quantised
coefficients as a (frame × frequency) array instead of a (block × mode) array.
Groups 8–13 are the proposed addition: the perceptual and waveform evidence that
a still image simply does not have.

| # | Group | Method | Dims |
|---|---|---|---|
| **First order (intra-frame)** ||||
| 1 | Global histogram | all quantised coefficients over [−5, 5] | 11 |
| 2 | Individual histogram | 5 lowest modes × 11 bins | 55 |
| 3 | Dual histogram | 9 lower AC modes × 11 bins | 99 |
| **Second order (inter-frame)** ||||
| 4 | Co-occurrence | same mode in adjacent frames, [−2, 2]² | 25 |
| 5 | **Framiness** | waveform discontinuity at frame boundaries, n = 1, 2 | 2 |
| 6 | Variation | total coefficient change along time and frequency | 1 |
| **Markov (inter-frame)** ||||
| 7 | Markov | 4 difference directions, transitions over [−4, 4]², averaged | 81 |
| | | *subtotal, paper mirror* | **274** |
| **Proposed audio-specific** ||||
| 8 | **MFCC statistics** | mean and std of 13 MFCCs | 26 |
| 9 | **Spectral shape** | centroid, spread, roll-off, flatness, flux — mean and std | 10 |
| 10 | **Temporal energy** | zero-crossing rate, RMS, ZCR increment — mean and std | 6 |
| 11 | **LSB plane** | bit ratio, run length, lag-1 autocorrelation, entropy, χ² pair-of-values, RS imbalance | 6 |
| 12 | **Sample-difference histogram** | consecutive-sample differences over [−5, 5] | 11 |
| 13 | **Residual moments** | mean, variance, skewness, kurtosis of the coefficient residual | 4 |
| | | *subtotal, proposed* | **63** |
| | | **total** | **337** |

The rationale for each proposed group:

- **MFCC statistics** — embedding leaves the coarse spectral envelope alone but
  roughens its fine structure, so the *dispersion* of the cepstrum moves even
  when its mean barely does. This turns out to be the single strongest group.
- **Spectral shape** — flatness and flux respond directly to the broadband noise
  floor that ±1 embedding injects.
- **Temporal energy** — ±1 embedding adds sign changes around the zero line, so
  the zero-crossing rate of quiet passages rises measurably.
- **LSB plane** — χ² pair-of-values and RS analysis are the classical attacks on
  LSB replacement and have no counterpart in a block-DCT feature set.
- **Sample-difference histogram** — the direct detector for sample value
  differencing, which reshapes exactly this distribution.
- **Framiness** (group 5) is the audio reinterpretation of blockiness rather than
  a new idea, but it had to be redefined from scratch since there are no 8×8
  borders to measure.

---

## 3. Running it

### 3.1 Install

Python 3.9 or newer and three packages. `ffmpeg` is needed only by
`fetch_corpus.py`, to decode a downloaded corpus — the rest of the pipeline reads
and writes WAV through the standard library.

```bash
git clone https://github.com/syafieqq/audio_steganalysis.git
cd audio_steganalysis

python3 -m venv .venv
.venv/bin/pip install numpy scipy scikit-learn

# macOS: brew install ffmpeg    Debian/Ubuntu: apt install ffmpeg
```

Activate the environment (`source .venv/bin/activate`) or prefix every command
with `.venv/bin/python` — the examples below assume `python` is the venv's.

### 3.2 First run, no download

`run_experiment.py` and `ablation.py` fall back to a synthetic surrogate corpus
when `--audio-dir` is omitted, so this works immediately with nothing downloaded:

```bash
python run_experiment.py
```

That prints Table 4 — SVM, calibrated, holdout — over the 4 algorithms × 6 kernels
× 4 sampling schemes grid, then the 10-fold version, and writes
`results/accuracy.csv`. The surrogate is a stand-in for smoke-testing and for the
ablations; it is easier than real audio by roughly eight points at high payload, so
don't quote its numbers (§4).

### 3.3 Getting a real corpus

ESC-50 is 2000 environmental field recordings, 44.1 kHz mono 16-bit, and is what
every ESC-50 number in §4 comes from:

```bash
curl -LO https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip
unzip -q master.zip
python fetch_corpus.py ESC-50-master/audio --out corpora/esc50 -n 300 \
       --sample-rate 44100 --duration 2.0
```

`fetch_corpus.py` decodes anything ffmpeg reads and cuts one fixed-length clip per
source file — one per file, not several, because two clips cut from one recording
would leak across a train/test split the same way a cover and its own stego would.
It takes a positional source directory (searched recursively) and:

| flag | default | meaning |
|---|---|---|
| `--out` | *required* | output directory for the WAVs |
| `-n`, `--n-clips` | 300 | how many clips to write |
| `--sample-rate` | config (16000) | output rate; **match the corpus** |
| `--duration` | config (2.0) | clip length in seconds |
| `--skip` | 0.5 | seconds to skip at the head of each file |
| `--min-rms` | 200.0 | reject clips quieter than this, so silence isn't used as a cover |

Keep `--sample-rate` equal to the corpus rate: resampling recomputes every sample
and destroys exactly the LSB structure the group-11 features are there to measure.

Note that `openslr.org` and its mirrors, which host LibriSpeech and TIMIT, were
effectively unreachable from here (~1 MB/min, so a 337 MB download would take
hours). ESC-50 from GitHub pulled at 5.5 MB/s. If you want speech rather than
environmental sound, budget time for the download or find a mirror.

### 3.4 The four entry points

**`run_experiment.py`** — the main grid. Embeds each of the four algorithms into
every cover, extracts 337 features, and trains SVM (and optionally SVM-PSO) across
every kernel and sampling scheme.

```bash
# the full ESC-50 run that produced §4: all four tables plus the payload sweep
python run_experiment.py --audio-dir corpora/esc50 \
       --sample-rate 44100 --duration 2.0 --n-cover 300 \
       --full --sweep --save-samples --tag _esc50
```

| flag | default | meaning |
|---|---|---|
| `--audio-dir` | *synthetic* | directory of WAVs from `fetch_corpus.py` |
| `--n-cover` | 120 | number of cover clips |
| `--sample-rate` / `--duration` | 16000 / 2.0 | must match the corpus |
| `--rate` | 0.50 | payload as a fraction of capacity |
| `--full` | off | all four tables (adds SVM-PSO and the 10-fold variants) |
| `--sweep` | off | repeat at several payloads |
| `--sweep-rates` | 0.02 0.05 0.10 0.25 0.50 | payloads for the sweep |
| `--no-calibration` | off | disable calibration, for the ablation in §4 |
| `--paper-split` | off | row-level split as published, instead of clip-disjoint |
| `--pso-particles` / `--pso-iters` | 8 / 8 | PSO search budget |
| `--save-samples` | off | write one cover and four stego WAVs to `results/` |
| `--tag` | *empty* | suffix for the output filenames |
| `--seed` | 20260803 | RNG seed |

**`ablation.py`** — which features actually carry the evidence. Runs the three
feature sets (274 paper mirror, 63 proposed audio, full 337) and each group on its
own, then the calibration on/off comparison. This is what produced the central
table in §4.

```bash
python ablation.py --audio-dir corpora/esc50 \
       --sample-rate 44100 --duration 2.0 --rate 0.10 --tag _esc50
```

Takes `--audio-dir`, `--n-cover` (default 120), `--rate` (default 0.10),
`--sample-rate`, `--duration`, `--seed`, `--tag`.

**`cross_class.py`** — the class-disjoint test, this repository's equivalent of the
paper's INRIA → UCID setup. Cuts ESC-50's 50 sound classes into two disjoint
halves, trains on one and tests on the other, both directions averaged. Requires a
real corpus, since the synthetic surrogate has no sound classes.

```bash
python cross_class.py --audio-dir corpora/esc50 \
       --sample-rate 44100 --duration 2.0 --rate 0.10
```

Takes `--audio-dir` (**required**), `--n-cover` (default 300), `--rate` (default
0.10), `--sample-rate`, `--duration`, `--seed`, `--tag` (default `_esc50`).

**`fetch_corpus.py`** — corpus preparation, covered in §3.3 above.

### 3.5 What comes out

Everything lands in `results/`, with `--tag` appended to each filename so runs
don't overwrite each other:

| file | from | contents |
|---|---|---|
| `accuracy<tag>.csv` | `run_experiment.py` | one row per algorithm × kernel × sampling × classifier |
| `config<tag>.json` | `run_experiment.py` | the full resolved `Config`, so a run is reproducible |
| `ablation<tag>.csv` | `ablation.py` | accuracy per feature set and per group |
| `cross_class<tag>.csv` | `cross_class.py` | class-disjoint accuracy, both directions |
| `cover.wav`, `stego_*.wav` | `--save-samples` | one cover and its four stego versions, to listen to |

The tables in §4 are also printed to stdout as they are computed; the committed
`results/full_run.log` and `results/full_run_esc50.log` are those transcripts for
the synthetic and ESC-50 runs. On 300 ESC-50 clips, feature extraction is about a
minute and the full `--full --sweep` grid takes appreciably longer, dominated by
the PSO fits.

The committed CSVs under `results/` are the outputs behind every number in §4, so
you can check the tables without rerunning anything. `corpora/` is not committed —
it is regenerated by `fetch_corpus.py`, and ESC-50 is CC BY-NC.

### Two methodological departures, both deliberate

**Clip-disjoint splits are the default.** A cover and the stego made *from that
same cover* share almost every property that is not the payload. If they land on
opposite sides of a split, the classifier can match them rather than detect the
embedding. The paper avoids this by training on INRIA and testing on UCID, two
disjoint corpora; with a single corpus the equivalent safeguard is to keep each
clip's cover and stego together in every fold. `--paper-split` reproduces the
published row-level behaviour if you want to compare.

Under clip-disjoint splitting each fold is balanced by construction, so
`stratified` collapses onto `linear` and `automatic` onto `shuffle`. That is why
the four sampling columns show only two distinct behaviours in the default mode
and four under `--paper-split`.

**PSO fits on training data only.** Fitness is an inner 3-fold cross-validation
over the training split, so the reported test accuracy is not contaminated by
hyperparameter selection.

---

## 4. What the experiments show

Synthetic surrogate corpus, 120 covers, 10 % payload, dot kernel, automatic
sampling, 10-fold, clip-disjoint (`ablation.py`):

| Feature set | LSBR | LSBM | SVD | F5-A | mean |
|---|---|---|---|---|---|
| paper mirror only (274) | 49.58 | 50.00 | 49.58 | **82.08** | 57.81 |
| proposed audio only (63) | **87.50** | **88.75** | **100.00** | 65.00 | 85.31 |
| full set (337) | 83.33 | 86.25 | 100.00 | 85.83 | **88.85** |

This is the central result. **The paper's 274 features, transplanted to audio,
sit at chance for all three time-domain algorithms.** They detect only F5-A, the
one method that writes into the transform domain they describe. The reason is
mechanical: the quantisation step is far larger than one PCM unit, so a ±1 sample
change usually leaves every quantised coefficient untouched. The proposed audio
features cover precisely that gap, and the two halves are complementary rather
than redundant — neither alone is best on all four algorithms.

**It replicates on real audio.** The same ablation on 300 ESC-50 field recordings,
2 s at their native 44.1 kHz with no resampling, beside the synthetic surrogate:

| Feature set | corpus | LSBR | LSBM | SVD | F5-A | mean |
|---|---|---|---|---|---|---|
| paper mirror only (274) | synthetic | 49.58 | 50.00 | 49.58 | 82.08 | 57.81 |
| paper mirror only (274) | **ESC-50** | **49.67** | **49.50** | **50.17** | **85.00** | **58.58** |
| proposed audio only (63) | synthetic | 87.50 | 88.75 | 100.00 | 65.00 | 85.31 |
| proposed audio only (63) | **ESC-50** | **86.33** | **85.50** | **98.33** | **60.00** | **82.54** |
| full set (337) | synthetic | 83.33 | 86.25 | 100.00 | 85.83 | 88.85 |
| full set (337) | **ESC-50** | **74.00** | **75.33** | **97.67** | **86.50** | **83.38** |

The agreement is close enough to be dull, which is exactly the point: the 274
paper features sit within half a point of chance for all three time-domain
algorithms on both corpora, and the proposed features recover 85–98 % on both.
Real audio does sharpen one thing — the dilution cost is larger. The full 337-D
set gives up 12 points on LSBR against the 63-D audio set alone, against 4 points
on the surrogate, because 274 dimensions that are pure noise for time-domain
embedding hurt a dot kernel more when the informative dimensions are noisier too.

Calibration also holds up on real audio: 83.38 % with, 71.62 % without, an
11.8-point gain against 12.0 on the surrogate.

**And it survives a class-disjoint split.** Every table above splits ESC-50
clip-disjointly, which is leak-free for the cover/stego pair but still lets the
classifier see chainsaws and roosters in both training and test. `cross_class.py`
closes that gap the way the paper does with INRIA → UCID: ESC-50's 50 sound
classes are cut into two disjoint halves, the detector trains on one half and is
tested on the other, both directions averaged (10 % payload, dot kernel).

| Feature set | LSBR | LSBM | SVD | F5-A | mean | Δ vs shared classes |
|---|---|---|---|---|---|---|
| paper mirror only (274) | 49.50 | 49.82 | 49.84 | 83.99 | 58.29 | −0.29 |
| proposed audio only (63) | 81.61 | 82.14 | 98.16 | 59.70 | 80.40 | −2.14 |
| full set (337) | 73.81 | 73.58 | 96.81 | 87.33 | 82.88 | −0.49 |

This repository predicted the opposite, and was wrong. The expectation written
here beforehand was that accuracy would fall noticeably, "most of all for the
MFCC group, which is the largest contributor and also the one most tied to what
the sound actually is." It falls by 2.1 points at worst, and the MFCC group's own
drop is 0.79. The detector is not quietly classifying sound categories; it is
reading the embedding artefact, and that artefact looks the same on a rooster as
on rain. Per group, the largest drop of any kind is 0.79 points and several
groups move slightly *up*, which is within the noise of a 300-clip corpus.

The one real signal is that the audio-specific set is the most content-dependent
of the three (−4.73 on LSBR), consistent with the reasoning behind the wrong
prediction — just an order of magnitude smaller than predicted.

Ranked by mean accuracy, group by group:

| Group | LSBR | LSBM | SVD | F5-A | mean |
|---|---|---|---|---|---|
| MFCC statistics (26) | 84.58 | 85.00 | 100.00 | 63.33 | **83.23** |
| spectral shape (10) | 74.17 | 74.17 | 99.17 | 69.58 | 79.27 |
| temporal energy (6) | 73.75 | 74.17 | 77.50 | 56.25 | 70.42 |
| sample-difference histogram (11) | 69.17 | 70.83 | 76.25 | 60.00 | 69.06 |
| LSB plane (6) | 67.50 | 64.17 | 60.83 | 59.58 | 63.02 |
| global histogram (11) | 50.00 | 50.00 | 50.42 | 85.00 | 58.85 |
| co-occurrence (25) | 49.17 | 50.42 | 48.75 | 83.75 | 58.02 |
| Markov (81) | 49.17 | 50.00 | 49.17 | 57.08 | 51.35 |
| *(remaining paper-mirror groups)* | ~50 | ~50 | ~50 | 51–55 | ~50.5 |

The five proposed groups occupy the top five places. Note also that the full
337-D set is slightly *worse* than the 63-D audio set on LSBR — 274 uninformative
dimensions dilute the dot kernel, which is a concrete argument for the
dimensionality reduction the paper lists as future work.

**Calibration reproduces the paper's claim.** Same configuration, full feature set:

| | LSBR | LSBM | SVD | F5-A | mean |
|---|---|---|---|---|---|
| with calibration | 83.33 | 86.25 | 100.00 | 85.83 | **88.85** |
| without calibration | 67.50 | 67.50 | 99.17 | 73.33 | 76.88 |

**Payload sweep** (dot kernel, automatic sampling, 10-fold), both corpora:

| payload | LSBR | LSBM | SVD | F5-A | | LSBR | LSBM | SVD | F5-A |
|---|---|---|---|---|---|---|---|---|---|
| | *synthetic* | | | | | **ESC-50** | | | |
| 2 % | 68.75 | 66.25 | 100.00 | 57.08 | | 56.50 | 57.33 | 94.67 | 57.33 |
| 5 % | 75.00 | 76.67 | 100.00 | 71.25 | | 64.67 | 63.17 | 96.50 | 69.83 |
| 10 % | 83.33 | 86.25 | 100.00 | 85.83 | | 74.00 | 75.33 | 97.67 | 86.50 |
| 25 % | 98.75 | 97.50 | 100.00 | 97.50 | | 86.00 | 86.83 | 98.33 | 96.50 |
| 50 % | 100.00 | 100.00 | 100.00 | 99.58 | | 91.83 | 91.00 | 98.33 | 99.33 |

Real audio is consistently harder, and usefully so: the surrogate saturates at
100 % for LSB replacement and matching by 50 % payload, whereas ESC-50 tops out
near 92 %. Anyone quoting the surrogate numbers would be overstating the detector
by about eight points. The low-payload end is where a feature set is really
tested, and both corpora agree that 2 % payload is close to undetectable for the
LSB methods.

SVD is the exception, high everywhere, because sample value differencing
re-randomises the difference within its quantisation range and leaves step
artefacts in the difference histogram — the same weakness PVD has in images,
amplified because audio sample differences are strongly peaked at zero.

**Kernels on real audio** (10-fold, clip-disjoint, 50 % payload, ESC-50, mean over
the four sampling schemes):

| kernel | LSBR | LSBM | SVD | F5-A |
|---|---|---|---|---|
| dot | 92.03 | 91.40 | 98.33 | 99.47 |
| radial | 93.84 | 94.16 | 96.25 | 99.16 |
| anova | 93.50 | 93.91 | 99.09 | 99.50 |
| polynomial | 85.00 | 85.00 | 93.41 | 91.84 |
| epanechnikov | 63.66 | 63.50 | 67.00 | 72.09 |
| multiquadric | 25.67 | 24.16 | 5.75 | 1.42 |

The ordering matches the synthetic run and the paper: dot, radial and ANOVA are
reliable, polynomial is mid-range, Epanechnikov needs tuning, and multiquadric is
inverted. Real audio separates the top three less sharply than the surrogate did,
where dot and ANOVA both sat above 99 % on every algorithm.

**SVM versus SVM-PSO.** Mean accuracy over all four algorithms and all four
sampling schemes, 50 % payload, 10-fold:

| kernel | SVM | SVM-PSO | gain |
|---|---|---|---|
| dot | 99.89 | 99.89 | +0.00 |
| radial | 99.37 | 99.89 | +0.52 |
| polynomial | 87.97 | 99.89 | **+11.92** |
| multiquadric | 2.29 | 2.34 | +0.05 |
| epanechnikov | 53.59 | 99.89 | **+46.30** |
| anova | 99.84 | 100.00 | +0.16 |

This is the clearest picture of what PSO actually buys. It is worth nothing on
kernels that were already well specified (dot, ANOVA, radial) and worth a great
deal on kernels whose default parameters were simply wrong for the data — the
Epanechnikov bandwidth and the polynomial degree. In other words the paper's
SVM-PSO gains are largely a hyperparameter-search story, not a better-classifier
story.

The multiquadric kernel is the one case PSO cannot rescue, and that is expected
rather than a coding error: it is only conditionally positive definite, as the
paper itself notes, so libsvm converges to an inverted decision rule no matter how
its scale parameter is tuned. The paper reports the same collapse (10–15 % for
multiquadric under several sampling schemes).

One bug worth recording, since it would have been invisible in the results: with a
continuous PSO search range the polynomial degree took fractional values, and a
fractional exponent on the negative bases that standardised features produce
yields NaN, silently poisoning the Gram matrix. The degree is now rounded to a
whole number, as equation (19) intends, and `kernels.gram_checked` raises on any
non-finite kernel rather than letting it through.

---

## 5. Honest limitations

- **Results are single-corpus.** Every number comes from the synthetic surrogate
  or from 300 ESC-50 clips. The class-disjoint test in §4 removes the obvious
  worry — the detector does not depend on having seen the sound category before —
  but a genuine second corpus would still be a stronger check, and 300 clips is a
  small sample: differences under about two points should not be read as real.
- **Only one kind of audio.** ESC-50 is environmental sound. Speech and music
  have very different spectral and silence statistics; LibriSpeech or GTZAN would
  test whether these features generalise across content type.
- **Two predictions this repository made and then disproved.** The first is above
  in §4: class-disjoint evaluation was predicted to hurt, and barely does. The
  second concerns the LSB-plane group. An earlier version of
  this file predicted that the LSB-plane group would be "considerably stronger" on
  real recordings than on the surrogate. Real audio says the opposite: 55.5 % mean
  on ESC-50 against 63.0 % on the surrogate. The cover statistics do behave as
  predicted — real ESC-50 audio has a genuinely structured LSB plane (χ² = 15.4
  against 0.70 for the surrogate, run length 3.11 against 2.09, and some clips
  down at 0.125 LSB entropy) — but that structure varies enormously between a
  chainsaw, a rooster and rain, and that between-clip spread swamps the small
  shift embedding causes. Structured cover statistics help a detector only when
  they are structured *consistently*. Calibration was not the culprit: it helps
  this group on real audio (57.8 % against 51.5 % uncalibrated).
- **The 512-sample DCT frame is not a real codec.** MDCT with a sine window and
  50 % overlap, as MP3 and AAC use, would be the faithful next step; the current
  non-overlapping DCT was chosen because it maps one-to-one onto the paper's
  non-overlapping 8×8 blocks.
- **`--paper-split` numbers are inflated** by cover/stego pairing across the split
  and are provided only for comparison with the published methodology.
- Accuracy is the only metric reported, following the paper. A steganalysis
  detector really wants a ROC curve and a false-positive rate at a fixed
  detection rate.

---

## 6. Layout

```
audiostego/
  config.py     Config dataclass, feature group table, dimension bookkeeping
  transform.py  framed DCT analysis/synthesis, calibration
  embed.py      LSBR, LSBM, SVD, F5-A
  features.py   the 337-dimensional extractor
  kernels.py    the six kernels of Section 3.12
  sampling.py   the four sampling schemes, row-level and clip-disjoint
  classify.py   SVM, SVM-PSO, holdout and k-fold
  dataset.py    WAV I/O, codec round trip, synthetic corpus
run_experiment.py   the 4 x 6 x 4 grid, all four tables, payload sweep
ablation.py         feature-group and calibration ablations
cross_class.py      class-disjoint evaluation, the INRIA -> UCID equivalent
fetch_corpus.py     turn any audio corpus into fixed-length 16-bit mono WAVs
```
