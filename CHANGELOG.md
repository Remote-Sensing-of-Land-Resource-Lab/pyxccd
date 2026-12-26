# Changelog

This is a [Changelog](https://keepachangelog.com/en/1.0.0/) 
that conforms to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Version 1.1.2] - Released 2026-12-26
* Add accuracy assessment module for area adjustment; add global minimum rmse option; add chinese tutorials in docs

## [Version 1.1.1] - Released 2026-11-5
* Add post-processing break filter for consistency improvement; fix multiple bugs for phenology extraction

## [Version 1.1.0] - Released 2026-8-16
* Add new module for phenology extraction; redefine lambda for S-CCD and allow band-specific lambda input

## [Version 1.0.3] - Released 2026-5-27
* Fix the bug of thermal band scaling problem, and add efficiency and accuracy test notebook

## [Version 1.0.2] - Released 2026-1-7
* add anomaly interval into S-CCD to better control anomaly behavior

## [Version 1.0.1] - Released 2025-12-19
* fix the bug of sccd_update_flex

## [Version 1.0.0] - Released 2025-12-1
* version 1.0.0. Finally!

## [Version 0.1.7] - Released 2025-10-30
* remove the support for python 3.8 and limit the numpy version >= numpy2.0.0

## [Version 0.1.6] - Released 2025-10-29
* Fix multiple bugs for detecting the first signal of the anomaly, states output, and macos installation; adding controlling of Q by lambda for S-CCD

## [Version 0.1.5] - Released 2025-09-14
* Fix the bug for fitting_coefs and change probability

## [Version 0.1.4] - Released 2025-09-19
* Fix the bug for processing the tail of S-CCD

## [Version 0.1.3] - Released 2025-08-21
* Add MacOS version

## [Version 0.1.1] - Released 2025-08-03

### Added
* Add the option of adding trimodal for sccd_detect_flex; tailor the outputs of sccd_detect_flex based upon input bands and coefficient choices(6 or 8) to save the disk space of the output; optimize some namings for parameters (e.g., tmask_b1_index=1, fitting_coefs); change the output type of nrt_model from numpy to structure


## [Version 0.1.0] - Released 2025-06-17

### Added
* Add automatic date sorting for the time series inputs; add anomaly_conse for controling anomaly output


## [Version 0.0.6] - Released 2025-05-25

### Added
* Fix the bug of scm

## [Version 0.0.5] - Released 2025-05-24

### Added
* Fix the bug for version of readthedoc


## [Version 0.0.3] - Released 2025-05-23

### Added
* Add lambda parameter for users to better control lasso regression; fix bugs


## [Version 0.0.2] - Released 2025-04-14

### Added
* Improved readme

## [Version 0.0.1] - Released 2025-03-21

### Added
* Initial version
