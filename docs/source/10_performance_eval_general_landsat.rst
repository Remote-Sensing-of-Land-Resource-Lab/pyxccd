Lesson 10: evaluating Landsat disturbance detection and runtime
===============================================================

`Open the source notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/10_performance_eval_general_landsat.ipynb>`__  ·  :doc:`中文 <ch10_performance_eval_general_landsat>`

**Authors** Yingchu Hu (22414206@zju.edu.cn) and Su Ye (remotesensingsuy@gmail.com)

The first experiment compares detected disturbance years with reference
intervals for each Landsat plot. The other three experiments measure how
processing time changes with the number of input bands. For a stratified
assessment of a classified map, see :doc:`12_map_accuracy_assessment`.

Prepare the validation data
---------------------------

Download and extract the
`Landsat validation data <https://drive.google.com/file/d/1vwGvucNvyMXHmoIoR-pgi2VgNtsxNglw/view?usp=drive_link>`__.
Check the contents of the extracted directory before running the examples.

.. code:: text

   data/
   ├── correction/
   │   ├── nafd_allplotid_v2.csv
   │   └── nafd_rearrange_v2.csv
   ├── nafd_singlepath_spectral/
   │   └── spectral_<plot_id>.csv
   └── valid_sample_ids_5000.csv

Set ``validation_folder`` in each of the four cells to the extracted
``data`` directory. Run the cells in order. The last benchmark uses
``sccd_detect_flex`` imported in the earlier cells.

Match disturbances to reference events
--------------------------------------

The example selects S-CCD with ``p_cg=0.99``, ``conse=6``, ``lam=20``
and ``b_c2=False``. To compare methods on the same data, change
``method`` to ``'COLD'`` and keep the other settings fixed.

A candidate disturbance must fall within the evaluation years 1984–2012.
The matching step checks whether its year falls inside a reference interval
on the same plot, including either endpoint. Each reference interval can
be credited at most once. The evaluation excludes the reference labels
``Stable`` and ``Growth/Recovery``. The reference count also excludes
intervals that start at the lower year bound.

.. code:: ipython3

    # Note: please download the dataset from google drive link (https://drive.google.com/file/d/1vwGvucNvyMXHmoIoR-pgi2VgNtsxNglw/view?usp=drive_link), and unzip it.

    import os
    import time
    import datetime as dt
    import pandas as pd
    import numpy as np
    from os.path import join
    from pyxccd import cold_detect,cold_detect_flex,sccd_detect,sccd_detect_flex
    from pyxccd.utils import getcategory_cold, getcategory_sccd

    # =============================
    # Paths and constants
    # ============================
    validation_folder = os.path.join('F:/pyxccd_data/data') # point it to the data folder you downloaded and unziped


    # ===================================================
    # User-defined parameters. change them as you need
    # ==================================================

    p_cg = 0.99        # change probability threshold
    conse = 6          # consecutive observation requirement
    lam = 20           # lambda (regularization / scale parameter)
    method = 'SCCD'    # options: 'COLD', 'SCCD'


    spectral_path = join(validation_folder, 'nafd_singlepath_spectral')
    ts_seg_path = join(validation_folder, 'correction/nafd_rearrange_v2.csv')
    calibr_sample_path = join(validation_folder, 'correction/nafd_allplotid_v2.csv')

    low_year_bound = 1984
    upper_year_bound = 2012
    threshold = 0

    Landsat_bandname = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'thermal']

    # -----------------------------
    # Reference agent categories
    # -----------------------------
    ts_seg = pd.read_csv(ts_seg_path)

    agent_list = set(ts_seg['change_process'].dropna().unique())
    agent_list.discard('Growth/Recovery')
    agent_list.discard('Stable')
    agent_list = sorted(agent_list)

    n_agent = len(agent_list)

    agentcateg_ref_count = [0] * n_agent
    agentcateg_match_count = [0] * n_agent

    predict_dist_count = 0
    predict_match_count = 0
    total_ref_count = 0

    # -----------------------------
    # Sample IDs
    # -----------------------------
    tst_ids = pd.read_csv(calibr_sample_path)['plotid'].tolist()

    # -----------------------------
    # Accuracy records
    # -----------------------------
    ccd_acc_records = pd.DataFrame()

    start_time = time.time()

    # ============================================================
    # Main loop
    # ============================================================
    for count, pid in enumerate(tst_ids):
        print("Processing {} / {} plot: {}".format(count + 1, len(tst_ids), pid))

        single_match_count = 0
        single_ccd_count = 0
        single_ref_count = 0

        foc_tst_ids = ts_seg.loc[ts_seg['plotid'] == pid]

        in_path = join(spectral_path, f"spectral_{pid}.csv")
        if not os.path.exists(in_path):
            continue

        # -----------------------------
        # Load spectral data
        # -----------------------------
        data = pd.read_csv(in_path, header=None)
        data.iloc[:, 0] = data.iloc[:, 0] - 366  # MATLAB → Python ordinal date

        data.columns = ['dates'] + Landsat_bandname + ['qa', 'sensor']
        data = data[data['dates'] > threshold]

        # -----------------------------
        # Change detection
        # -----------------------------
        try:
            if method == 'COLD':
                change_records = cold_detect(
                    data['dates'].to_numpy(),
                    data[Landsat_bandname[0]].to_numpy(),
                    data[Landsat_bandname[1]].to_numpy(),
                    data[Landsat_bandname[2]].to_numpy(),
                    data[Landsat_bandname[3]].to_numpy(),
                    data[Landsat_bandname[4]].to_numpy(),
                    data[Landsat_bandname[5]].to_numpy(),
                    data[Landsat_bandname[6]].to_numpy().copy(),
                    data['qa'].to_numpy(),
                    p_cg=p_cg,
                    conse=conse,
                    b_c2=False,
                    lam=lam
                )
                detectionresults = change_records

            elif method == 'SCCD':
                change_records = sccd_detect(
                    data['dates'].to_numpy(),
                    data[Landsat_bandname[0]].to_numpy(),
                    data[Landsat_bandname[1]].to_numpy(),
                    data[Landsat_bandname[2]].to_numpy(),
                    data[Landsat_bandname[3]].to_numpy(),
                    data[Landsat_bandname[4]].to_numpy(),
                    data[Landsat_bandname[5]].to_numpy(),
                    data['qa'].to_numpy(),
                    p_cg=p_cg,
                    conse=conse,
                    b_c2=False,
                    lam=lam
                )
                detectionresults = change_records.rec_cg

        except Exception as e:
            print("Processing failed for pid {}: {}".format(pid, e))

            # Count reference disturbances even if detection fails
            for _, ref_row in foc_tst_ids.iterrows():
                if ref_row['change_process'] not in agent_list:
                    continue
                if ref_row['beginning'] == low_year_bound:
                    continue
                total_ref_count += 1
                single_ref_count += 1
                agent_idx = agent_list.index(ref_row['change_process'])
                agentcateg_ref_count[agent_idx] += 1

            acc_row = [pid, single_match_count, single_ccd_count, single_ref_count]
            ccd_acc_records = pd.concat(
                [ccd_acc_records, pd.DataFrame([acc_row])],
                ignore_index=True
            )
            continue

        # -----------------------------
        # Evaluate detections
        # -----------------------------
        ref_used_tag = [False] * len(foc_tst_ids)

        for i, curve in enumerate(detectionresults):
            if curve['t_break'] == 0:
                continue

            if method == 'COLD' and curve['change_prob'] < 100:
                continue

            if method == 'COLD':
                if i == len(detectionresults) - 1:
                    continue
                if getcategory_cold(detectionresults, i) == 2:
                    continue
            else:  # SCCD
                if getcategory_sccd(detectionresults, i) == 2:
                    continue

            break_year = pd.Timestamp.fromordinal(curve['t_break']).year
            if break_year < low_year_bound or break_year > upper_year_bound:
                continue

            for index, ref_row in foc_tst_ids.iterrows():
                if ref_row['change_process'] not in agent_list:
                    continue

                if ref_row['ending'] >= break_year >= ref_row['beginning']:
                    if ref_used_tag[index - foc_tst_ids.index[0]]:
                        predict_dist_count -= 1
                        single_ccd_count -= 1
                        break

                    predict_match_count += 1
                    single_match_count += 1
                    ref_used_tag[index - foc_tst_ids.index[0]] = True
                    break

            predict_dist_count += 1
            single_ccd_count += 1

        # -----------------------------
        # Count reference disturbances
        # -----------------------------
        for _, ref_row in foc_tst_ids.iterrows():
            if ref_row['change_process'] not in agent_list:
                continue
            if ref_row['beginning'] == low_year_bound:
                continue

            total_ref_count += 1
            single_ref_count += 1
            agent_idx = agent_list.index(ref_row['change_process'])
            agentcateg_ref_count[agent_idx] += 1

        acc_row = [pid, single_match_count, single_ccd_count, single_ref_count]
        ccd_acc_records = pd.concat(
            [ccd_acc_records, pd.DataFrame([acc_row])],
            ignore_index=True
        )

    # ============================================================
    # Final metrics
    # ============================================================
    algorithm_omission_rate = (total_ref_count - predict_match_count) / total_ref_count
    algorithm_commission_rate = (predict_dist_count - predict_match_count) / predict_dist_count
    algorithm_F_score = (
        (1 - algorithm_commission_rate)
        * (1 - algorithm_omission_rate)
        / (2 - algorithm_omission_rate - algorithm_commission_rate)
        * 2
    )

    print("\n====== Final Results ======")
    print("Omission rate   : {:.4f}".format(algorithm_omission_rate))
    print("Commission rate : {:.4f}".format(algorithm_commission_rate))
    print("F-score         : {:.4f}".format(algorithm_F_score))
    print("Elapsed time    : {:.2f} seconds".format(time.time() - start_time))

Interpret the scores
~~~~~~~~~~~~~~~~~~~~

Let :math:`M` be the number of matched events, :math:`P` the number of
predicted disturbances and :math:`R` the number of reference disturbances.
For nonzero denominators, the three scores are

.. math::

   \mathrm{Omission} = 1 - M/R, \qquad
   \mathrm{Commission} = 1 - M/P, \qquad
   F_1 = 2M/(P+R).

A missed reference event increases omission. An unmatched prediction
increases commission. Check the processing log for missing input files or
failed detections before comparing runs. Record the package version and
the parameter settings along with the scores.

Benchmark COLD detection
------------------------

The benchmarks read ``valid_sample_ids_5000.csv``. Each tests 1 to 10
input bands. For counts above five the code repeats channels, so these
tests measure computational cost as the input grows.

In ``NRT`` mode the COLD benchmark uses up to 300 recent clear
observations. In ``retrospective`` mode it holds out the last 10 and
uses up to 290 earlier observations.

.. code:: ipython3

    #######################################################################
    #     Efficiency benchmark for COLD algorithm (retrospective & NRT)   #
    #######################################################################

    import datetime as dt
    import time
    import os
    import pandas as pd
    from os.path import join
    import numpy as np
    from pyxccd import cold_detect_flex

    # =======================================================================
    # User-configurable section (edit here)
    # =======================================================================
    validation_folder = os.path.join('E:/paper_figures/data')
    spectral_path = join(validation_folder, 'nafd_singlepath_spectral')
    calibr_sample_path = join(validation_folder, 'valid_sample_ids_5000.csv')

    # Observation mode:
    #   "NRT"  -> use the most recent 300 observations
    #   "retrospective"-> use the most recent 290 observations (exclude last 10)
    mode = "NRT"

    # =======================================================================
    # Constants
    # =======================================================================
    Landsat_bandname = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'thermal']
    threshold = 0

    # Read test sample IDs
    tst_ids = pd.read_csv(calibr_sample_path)['plotid'].tolist()

    print(f"Start benchmarking, total samples: {len(tst_ids)}")
    print(f"Observation mode: {mode}")
    print("-" * 60)

    # Define 10 benchmark configurations
    tests_config = []

    # Add 10 COLDF tests
    for i in range(1, 11):
        config = {
            'method': 'COLDF',
            'band_count': i,
            'band_indices': []
        }

        # Determine band indices
        if i <= 5:
            config['band_indices'] = [1, 2, 3, 4, 5][:i]
        else:
            base_indices = [1, 2, 3, 4, 5]
            repeated_indices = []
            while len(repeated_indices) < i:
                repeated_indices.extend(base_indices)
            config['band_indices'] = repeated_indices[:i]

        tests_config.append(config)

    # Store all benchmark results
    all_results = []

    # Iterate over all test configurations
    for test_num, config in enumerate(tests_config, 1):
        method = config['method']
        band_count = config['band_count']
        band_indices = config['band_indices']

        print(f"\nRunning test {test_num}/10: {method} with {band_count} bands")
        print(f"Band indices: {band_indices}")

        core_algorithm_time_total = 0.0
        core_algorithm_count = 0
        processing_times = []

        start_total_time = time.time()

        for count, pid in enumerate(tst_ids):
            in_path = join(spectral_path, f"spectral_{pid}.csv")

            if not os.path.exists(in_path):
                continue

            try:
                # Load spectral data
                data = pd.read_csv(in_path, header=None)
                data.iloc[:, 0] = data.iloc[:, 0] - 366  # MATLAB → Python date

                data.columns = ['dates'] + Landsat_bandname + ['qa', 'sensor']
                data = data[data['dates'] > threshold]
                data = data[data['qa'] == 0]

                # -----------------------------------------------------------
                # Observation selection based on mode
                # -----------------------------------------------------------
                if mode == "NRT":
                    n_use = min(len(data), 300)
                    data_used = data.iloc[-n_use:]

                elif mode == "retrospective":
                    if len(data) < 11:
                        continue
                    n_use = min(len(data) - 10, 290)
                    data_used = data.iloc[-(n_use + 10):-10]

                else:
                    raise ValueError("Invalid mode. Use 'NRT' or 'retrospective'.")

                # Prepare inputs
                dates_used = data_used['dates'].to_numpy()

                band_data = []
                for idx in band_indices:
                    band_data.append(data_used[Landsat_bandname[idx]].to_numpy())

                band_used = np.stack(band_data, axis=1)
                qa_used = data_used['qa'].to_numpy()

                # Core algorithm timing
                algorithm_start_time = time.time()

                _ = cold_detect_flex(
                    dates_used.astype(np.int64, order="C"),
                    band_used.astype(np.int64, order="C"),
                    qa_used.astype(np.int64, order="C"),
                    20
                )

                algorithm_end_time = time.time()
                algorithm_time = algorithm_end_time - algorithm_start_time

                core_algorithm_time_total += algorithm_time
                core_algorithm_count += 1
                processing_times.append(algorithm_time)

            except Exception as e:
                raise

        end_total_time = time.time()
        total_elapsed_time = end_total_time - start_total_time

        result = {
            'test_id': test_num,
            'method': method,
            'band_count': band_count,
            'core_algorithm_time_sec': core_algorithm_time_total,
            'total_time_sec': total_elapsed_time,
            'successful_samples': core_algorithm_count
        }

        all_results.append(result)

        print(f"  Finished: core algorithm total time = {core_algorithm_time_total:.4f} seconds")

    # =======================================================================
    # Summary output
    # =======================================================================
    print("\n" + "=" * 80)
    print("Benchmark Results Summary (10 Tests)")
    print("=" * 80)
    print(f"{'Test ID':<8} {'Method':<8} {'Bands':<8} "
          f"{'Core Algorithm Time (s)':<22} {'Total Time (s)':<16} {'Samples':<10}")
    print("-" * 80)

    for r in all_results:
        print(f"{r['test_id']:<8} {r['method']:<8} {r['band_count']:<8} "
              f"{r['core_algorithm_time_sec']:<22.4f} {r['total_time_sec']:<16.4f} "
              f"{r['successful_samples']:<10}")

    print("=" * 80)

    # Save results
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df = pd.DataFrame(all_results)
    csv_file = f"cold_detect_flex_benchmark_{mode}_{timestamp}.csv"
    results_df.to_csv(csv_file, index=False)

    txt_file = f"cold_detect_flex_benchmark_summary_{mode}_{timestamp}.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"Benchmark Results Summary (Mode: {mode})\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Test ID':<8} {'Method':<8} {'Bands':<8} "
                f"{'Core Algorithm Time (s)':<22} {'Total Time (s)':<16} {'Samples':<10}\n")
        f.write("-" * 80 + "\n")
        for r in all_results:
            f.write(f"{r['test_id']:<8} {r['method']:<8} {r['band_count']:<8} "
                    f"{r['core_algorithm_time_sec']:<22.4f} {r['total_time_sec']:<16.4f} "
                    f"{r['successful_samples']:<10}\n")
        f.write("=" * 80 + "\n")
        f.write(f"\nBenchmark completed at: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    print(f"\nDetailed results saved to CSV: {csv_file}")
    print(f"Summary saved to text file: {txt_file}")

    # Key results
    print("\n" + "=" * 80)
    print("Key Results (Core Algorithm Time vs Number of Bands)")
    print("=" * 80)
    print(f"{'Test ID':<8} {'Method':<8} {'Bands':<8} {'Core Algorithm Time (s)':<22}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['test_id']:<8} {r['method']:<8} {r['band_count']:<8} "
              f"{r['core_algorithm_time_sec']:<22.4f}")
    print("=" * 80)

Benchmark retrospective S-CCD detection
---------------------------------------

This block times :func:`~pyxccd.ccd.sccd_detect_flex` using up to 300
recent clear observations per series.

.. code:: ipython3

    ########################################################
    #    Test the efficiency for S-CCD (retrospective)     #
    ########################################################

    import datetime as dt
    import time
    import os
    import pandas as pd
    import numpy as np
    from os.path import join
    from pyxccd import sccd_detect_flex

    # =======================================================================
    # User-configurable paths (edit here)
    # =======================================================================
    validation_folder = os.path.join('E:/paper_figures/data')
    spectral_path = join(validation_folder, 'nafd_singlepath_spectral')
    calibr_sample_path = join(validation_folder, 'valid_sample_ids_5000.csv')

    # =======================================================================
    # Constants
    # =======================================================================
    Landsat_bandname = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'thermal']
    threshold = 0

    # Read test sample IDs
    tst_ids = pd.read_csv(calibr_sample_path)['plotid'].tolist()

    print(f"Start benchmarking, total samples: {len(tst_ids)}")
    print("-" * 60)

    # Define 10 benchmark configurations
    tests_config = []

    # Add 10 SCCDF tests
    for i in range(1, 11):
        config = {
            'method': 'SCCDF',
            'band_count': i,
            'band_indices': []
        }

        if i <= 5:
            config['band_indices'] = [1, 2, 3, 4, 5][:i]
        else:
            base_indices = [1, 2, 3, 4, 5]
            repeated_indices = []
            while len(repeated_indices) < i:
                repeated_indices.extend(base_indices)
            config['band_indices'] = repeated_indices[:i]

        tests_config.append(config)

    # Store all benchmark results
    all_results = []

    # Iterate over all test configurations
    for test_num, config in enumerate(tests_config, 1):
        method = config['method']
        band_count = config['band_count']
        band_indices = config['band_indices']

        print(f"\nRunning test {test_num}/10: {method} with {band_count} bands")
        print(f"Band indices: {band_indices}")

        core_algorithm_time_total = 0.0
        core_algorithm_count = 0
        processing_times = []

        start_total_time = time.time()

        for count, pid in enumerate(tst_ids):
            in_path = join(spectral_path, f"spectral_{pid}.csv")

            if not os.path.exists(in_path):
                continue

            try:
                # Load spectral data
                data = pd.read_csv(in_path, header=None)
                data.iloc[:, 0] = data.iloc[:, 0] - 366  # MATLAB → Python date

                data.columns = ['dates'] + Landsat_bandname + ['qa', 'sensor']
                data = data[data['dates'] > threshold]
                data = data[data['qa'] == 0]

                # Use only the most recent 300 observations
                n_use = min(len(data), 300)
                data_used = data.iloc[-n_use:]

                # Prepare inputs
                dates_used = data_used['dates'].to_numpy()

                band_data = []
                for idx in band_indices:
                    band_data.append(data_used[Landsat_bandname[idx]].to_numpy())

                band_used = np.stack(band_data, axis=1)
                qa_used = data_used['qa'].to_numpy()

                # Core algorithm timing
                algorithm_start_time = time.time()

                _ = sccd_detect_flex(
                    dates_used.astype(np.int64, order="C"),
                    band_used.astype(np.int64, order="C"),
                    qa_used.astype(np.int64, order="C"),
                    20
                )

                algorithm_end_time = time.time()
                algorithm_time = algorithm_end_time - algorithm_start_time

                core_algorithm_time_total += algorithm_time
                core_algorithm_count += 1
                processing_times.append(algorithm_time)

            except Exception as e:
                raise

        end_total_time = time.time()
        total_elapsed_time = end_total_time - start_total_time

        result = {
            'test_id': test_num,
            'method': method,
            'band_count': band_count,
            'core_algorithm_time_sec': core_algorithm_time_total,
            'total_time_sec': total_elapsed_time,
            'successful_samples': core_algorithm_count
        }

        all_results.append(result)

        print(f"  Finished: core algorithm total time = {core_algorithm_time_total:.4f} seconds")

    # =======================================================================
    # Summary output
    # =======================================================================
    print("\n" + "=" * 80)
    print("Benchmark Results Summary (10 Tests)")
    print("=" * 80)
    print(f"{'Test ID':<8} {'Method':<8} {'Bands':<8} "
          f"{'Core Algorithm Time (s)':<22} {'Total Time (s)':<16} {'Samples':<10}")
    print("-" * 80)

    for r in all_results:
        print(f"{r['test_id']:<8} {r['method']:<8} {r['band_count']:<8} "
              f"{r['core_algorithm_time_sec']:<22.4f} {r['total_time_sec']:<16.4f} "
              f"{r['successful_samples']:<10}")

    print("=" * 80)

    # Save detailed results to CSV
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df = pd.DataFrame(all_results)
    csv_file = f"sccd_detect_flex_benchmark_{timestamp}.csv"
    results_df.to_csv(csv_file, index=False, encoding='utf-8')

    # Save summary to text file
    txt_file = f"sccd_detect_flex_benchmark_summary_{timestamp}.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("Benchmark Results Summary (10 Tests)\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Test ID':<8} {'Method':<8} {'Bands':<8} "
                f"{'Core Algorithm Time (s)':<22} {'Total Time (s)':<16} {'Samples':<10}\n")
        f.write("-" * 80 + "\n")

        for r in all_results:
            f.write(f"{r['test_id']:<8} {r['method']:<8} {r['band_count']:<8} "
                    f"{r['core_algorithm_time_sec']:<22.4f} {r['total_time_sec']:<16.4f} "
                    f"{r['successful_samples']:<10}\n")

        f.write("=" * 80 + "\n")
        f.write("\nTest Configurations:\n")
        for cfg in tests_config:
            f.write(f"Test {cfg['band_count']}: {cfg['method']} | "
                    f"Bands = {cfg['band_count']} | "
                    f"Band indices = {cfg['band_indices']}\n")

        f.write(f"\nBenchmark completed at: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    print(f"\nDetailed results saved to CSV: {csv_file}")
    print(f"Summary saved to text file: {txt_file}")

    # Key results (core algorithm time vs number of bands)
    print("\n" + "=" * 80)
    print("Key Results (Core Algorithm Time vs Number of Bands)")
    print("=" * 80)
    print(f"{'Test ID':<8} {'Method':<8} {'Bands':<8} {'Core Algorithm Time (s)':<22}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['test_id']:<8} {r['method']:<8} {r['band_count']:<8} "
              f"{r['core_algorithm_time_sec']:<22.4f}")
    print("=" * 80)

Benchmark online S-CCD updates
------------------------------

For each series, fit a model with up to 290 earlier observations. Time
:func:`~pyxccd.ccd.sccd_update_flex` on the final 10 observations. The
core timer excludes initialization. The total timer includes the initial
fit and data preparation.

.. code:: ipython3

    ################################################
    #    Test the efficiency for S-CCD online      #
    ################################################

    import datetime as dt
    import time
    import os
    import pandas as pd
    import numpy as np
    from os.path import join
    from pyxccd.ccd import sccd_update_flex

    # =======================================================================
    # User-configurable paths (edit here)
    # =======================================================================
    validation_folder = os.path.join('E:/paper_figures/data')
    spectral_path = join(validation_folder, 'nafd_singlepath_spectral')
    calibr_sample_path = join(validation_folder, 'valid_sample_ids_5000.csv')

    # =======================================================================
    # Constants
    # =======================================================================
    Landsat_bandname = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'thermal']
    threshold = 0

    # Read test sample IDs
    tst_ids = pd.read_csv(calibr_sample_path)['plotid'].tolist()

    print(f"Start benchmarking, total samples: {len(tst_ids)}")
    print("-" * 60)

    # Define 10 benchmark configurations
    tests_config = []

    # Run SCCD update for 1 to 10 bands
    for i in range(1, 11):
        config = {
            'method': 'SCCDF_UPDATE',
            'band_count': i,
            'band_indices': []
        }

        if i <= 5:
            config['band_indices'] = [1, 2, 3, 4, 5][:i]
        else:
            base_indices = [1, 2, 3, 4, 5]
            repeated_indices = []
            while len(repeated_indices) < i:
                repeated_indices.extend(base_indices)
            config['band_indices'] = repeated_indices[:i]

        tests_config.append(config)

    # Store all benchmark results
    all_results = []

    # Iterate over all test configurations
    for test_num, config in enumerate(tests_config, 1):
        method = config['method']
        band_count = config['band_count']
        band_indices = config['band_indices']

        print(f"\nRunning test {test_num}/10: {method} with {band_count} bands")
        print(f"Band indices: {band_indices}")

        core_algorithm_time_total = 0.0
        core_algorithm_count = 0
        processing_times = []

        start_total_time = time.time()

        for count, pid in enumerate(tst_ids):
            in_path = join(spectral_path, f"spectral_{pid}.csv")

            if not os.path.exists(in_path):
                continue

            try:
                # Load spectral data
                data = pd.read_csv(in_path, header=None)
                data.iloc[:, 0] = data.iloc[:, 0] - 366  # MATLAB → Python date

                data.columns = ['dates'] + Landsat_bandname + ['qa', 'sensor']
                data = data[data['dates'] > threshold]
                data = data[data['qa'] == 0]

                # Require at least 11 valid observations
                if len(data) < 11:
                    continue

                # Split historical and new observations
                n_hist = min(290, len(data) - 10)
                data_hist = data.iloc[-(n_hist + 10):-10]
                data_upd = data.iloc[-10:]

                # Historical inputs
                dates_hist = data_hist['dates'].to_numpy()
                qa_hist = data_hist['qa'].to_numpy()

                band_hist = []
                for idx in band_indices:
                    band_hist.append(data_hist[Landsat_bandname[idx]].to_numpy())
                band_hist = np.stack(band_hist, axis=1)

                # Update inputs
                dates_upd = data_upd['dates'].to_numpy()
                qa_upd = data_upd['qa'].to_numpy()

                band_upd = []
                for idx in band_indices:
                    band_upd.append(data_upd[Landsat_bandname[idx]].to_numpy())
                band_upd = np.stack(band_upd, axis=1)

                # Run SCCD detection (not timed)
                change_records = sccd_detect_flex(
                    dates_hist.astype(np.int64, order="C"),
                    band_hist.astype(np.int64, order="C"),
                    qa_hist.astype(np.int64, order="C"),
                    20
                )

                # Core update algorithm timing
                algorithm_start_time = time.time()

                _ = sccd_update_flex(
                    change_records,
                    dates_upd.astype(np.int64, order="C"),
                    band_upd.astype(np.int64, order="C"),
                    qa_upd.astype(np.int64, order="C"),
                    20
                )

                algorithm_end_time = time.time()
                algorithm_time = algorithm_end_time - algorithm_start_time

                core_algorithm_time_total += algorithm_time
                core_algorithm_count += 1
                processing_times.append(algorithm_time)

            except Exception as e:
                raise

        end_total_time = time.time()
        total_elapsed_time = end_total_time - start_total_time

        result = {
            'test_id': test_num,
            'method': method,
            'band_count': band_count,
            'core_algorithm_time_sec': core_algorithm_time_total,
            'total_time_sec': total_elapsed_time,
            'successful_samples': core_algorithm_count
        }

        all_results.append(result)

        print(f"  Finished: core update algorithm total time = {core_algorithm_time_total:.4f} seconds")

    # =======================================================================
    # Summary output
    # =======================================================================
    print("\n" + "=" * 80)
    print("Benchmark Results Summary (10 Tests)")
    print("=" * 80)
    print(f"{'Test ID':<8} {'Method':<12} {'Bands':<8} "
          f"{'Core Algorithm Time (s)':<22} {'Total Time (s)':<16} {'Samples':<10}")
    print("-" * 80)

    for r in all_results:
        print(f"{r['test_id']:<8} {r['method']:<12} {r['band_count']:<8} "
              f"{r['core_algorithm_time_sec']:<22.4f} {r['total_time_sec']:<16.4f} "
              f"{r['successful_samples']:<10}")

    print("=" * 80)

    # Save detailed results to CSV
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df = pd.DataFrame(all_results)
    csv_file = f"sccd_update_flex_benchmark_{timestamp}.csv"
    results_df.to_csv(csv_file, index=False, encoding='utf-8')

    # Save summary to text file
    txt_file = f"sccd_update_flex_benchmark_summary_{timestamp}.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("Benchmark Results Summary (10 Tests)\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Test ID':<8} {'Method':<12} {'Bands':<8} "
                f"{'Core Algorithm Time (s)':<22} {'Total Time (s)':<16} {'Samples':<10}\n")
        f.write("-" * 80 + "\n")

        for r in all_results:
            f.write(f"{r['test_id']:<8} {r['method']:<12} {r['band_count']:<8} "
                    f"{r['core_algorithm_time_sec']:<22.4f} {r['total_time_sec']:<16.4f} "
                    f"{r['successful_samples']:<10}\n")

        f.write("=" * 80 + "\n")
        f.write("\nTest Configurations:\n")
        for cfg in tests_config:
            f.write(f"Test {cfg['band_count']}: {cfg['method']} | "
                    f"Bands = {cfg['band_count']} | "
                    f"Band indices = {cfg['band_indices']}\n")

        f.write(f"\nBenchmark completed at: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    print(f"\nDetailed results saved to CSV: {csv_file}")
    print(f"Summary saved to text file: {txt_file}")

    # Key results (core update algorithm time vs number of bands)
    print("\n" + "=" * 80)
    print("Key Results (Core Update Algorithm Time vs Number of Bands)")
    print("=" * 80)
    print(f"{'Test ID':<8} {'Method':<12} {'Bands':<8} {'Core Algorithm Time (s)':<22}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['test_id']:<8} {r['method']:<12} {r['band_count']:<8} "
              f"{r['core_algorithm_time_sec']:<22.4f}")
    print("=" * 80)

Compare runtimes
----------------

Each benchmark writes a timestamped CSV and a text summary. Compare
``successful_samples`` before comparing elapsed times. Divide
``core_algorithm_time_sec`` by the number of successful samples for the
mean core time per sample. Use ``total_time_sec`` to include input and
preparation costs. Keep hardware and system load comparable across runs.
