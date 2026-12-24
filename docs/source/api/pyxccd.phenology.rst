pyxccd.phenology module
=======================

Extract greenup, maturity, senescence and dormancy dates from fitted
seasonal cycles. Use COLD segment records for
:func:`~pyxccd.phenology.cold_extract_phenology`. For
:func:`~pyxccd.phenology.sccd_extract_phenology`, pass the fitted states
first and the S-CCD result second. Band numbers start at 1.

.. seealso::

   :doc:`Lesson 9 <../9_phenology_extraction_hls>` · :doc:`第 9 课 <../ch9_phenology_extraction_hls>`

.. automodule:: pyxccd.phenology
   :members: cold_extract_phenology, sccd_extract_phenology
