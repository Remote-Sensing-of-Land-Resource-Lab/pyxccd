pyxccd.pcbf module
==================

Use :func:`~pyxccd.pcbf.cold_pcbf` after :func:`~pyxccd.ccd.cold_detect`
to filter short-lived spectral changes. A rejected candidate keeps its
break date in the returned copy. Select retained breaks using both
``t_break > 0`` and ``change_prob == 100``.

.. seealso::

   :doc:`Lesson 11 <../11_pcbf>` · :doc:`第 11 课 <../ch11_pcbf>`

.. automodule:: pyxccd.pcbf
   :members: cold_pcbf
