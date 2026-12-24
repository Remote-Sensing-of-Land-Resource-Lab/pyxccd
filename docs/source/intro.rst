Introduction
=================

A PYthon library for basic and eXtended COntinuous Change Detection algorithms
------------------------------------------------------------------------------

The Continuous Change Detection and Classification (CCDC) algorithm has been popular for processing satellite-based time series datasets, particularly for Landsat-based datasets. As a CCDC user, you may already be familiar with the existing CCDC tools such as `pyccd <https://github.com/repository-preservation/lcmap-pyccd>`_ and `gee ccdc <https://developers.google.com/earth-engine/apidocs/ee-algorithms-temporalsegmentation-ccdc>`_.

**Wait.. so why does the pyxccd package still exist?**

We developed pyxccd mainly for the below purposes:
   
1. **Near real-time monitoring**: Implements the unique S-CCD algorithm, which recursively updates model coefficients and enables timely change detection.

2. **Latest CCDC (COLD)**: Integrates the advanced COLD algorithm, offering the highest retrospective breakpoint detection accuracy to date, validated against `Zhe's MATLAB version <https://github.com/Remote-Sensing-of-Land-Resource-Lab/COLD>`_.

3. **Efficient Large-scale time-series processing**: The core of pyxccd is written in C language, ensuring high computational efficiency and low memory usage in the desktop as well as HPC environments.

4. **Flexible multi-sensor support**: Supports arbitrary band combinations from diverse sensors (e.g., Sentinel-2, MODIS, GOSIF, and SMAP) in addition to Landsat.

5. **State-space model incorporation**: S-CCD allows modeling trend and seasonal signals as time-varying variables (namely “states”) guided by break detection, enabling (a) characterization of subtle inter-segment variations (e.g., phenological shifts) and (b) gap filling that accounts for land cover conversions (temporal breaks).

Tutorials and related tools
---------------------------

The :doc:`English tutorials <tutorial_en>` and :doc:`Chinese tutorials <tutorial_ch>`
use the same notebooks and example data. For a specific task, start with
one of the following examples.

* :doc:`Extract phenology <9_phenology_extraction_hls>` from fitted COLD
  segments or S-CCD states with :doc:`api/pyxccd.phenology`.
* :doc:`Evaluate disturbance detection <10_performance_eval_general_landsat>`
  against reference events and compare processing times.
* :doc:`Filter candidate breaks <11_pcbf>` with :doc:`api/pyxccd.pcbf`.
* :doc:`Estimate map accuracy and class areas <12_map_accuracy_assessment>`
  from a stratified sample with :doc:`api/pyxccd.accuracy`.
