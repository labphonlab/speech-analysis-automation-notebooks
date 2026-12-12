"""speechpipe — 『音声研究の自動化』第2版の付属教材の共通関数（試作）。

方針:
- 測定関数は「どのエンジン（backend）の、どの方法（method）で、どの設定で測ったか」を
  結果と一緒に返す（provenance）。同じ値が返ると約束するのではなく、比べて検証できるようにする。
- 測定できなかった点は 0 ではなく NaN で返す。
- 教材データは合成音（既知の正解を持つ）で基本の検証を成り立たせる。
"""

__version__ = "0.1.0.dev0"

from .measure import (F0Track, FormantTrack, IntensityTrack, CPPValue, measure_f0,  # noqa: F401
                      measure_formants, measure_intensity, measure_cpp, available_backends)
from .ceiling import CeilingChoice, ceiling_score, choose_ceiling  # noqa: F401
from .reference import YAZAWA2019, nearest_vowel  # noqa: F401
from .spectral import SpectrumShape, measure_spectrum_shape, spectral_moments, spectral_tilt  # noqa: F401
from .voice import VoiceMeasures, measure_voice, perturbed_vowel, connect, local_perturbation  # noqa: F401
from .vot import (vot_ms, vot_from_textgrid, vot_table, VOTToken, find_release,  # noqa: F401
                  find_voicing_onset)
from .timing import (durations, boundary_errors, SilenceResult, detect_silences, pauses,  # noqa: F401
                     rates, write_table)
from .textgrid import Interval, Point, Tier, TextGrid, read_textgrid, write_textgrid  # noqa: F401
from .intervals import (TierSpec, Issue, check_textgrid, check_alignment,  # noqa: F401
                        IntervalSummary, summarize_interval, interval_table,
                        Agreement, compare_boundaries, compare_points)
from .edit import (ClippingError, Segment, Loudness, read_audio, sha256_of, extract, snap_to_zero,  # noqa: F401
                   fade, concatenate, resample, peak_dbfs, rms_dbfs, longest_flat_run, loudness,
                   gain_to, to_pcm16, write_wav16, process_file)
from .qc import (measure_status, missing_summary, voiced_runs, smooth_runs, f0_jumps,  # noqa: F401
                 robust_z, flag_outliers, apply_decisions, sample_for_review, weighted_rate,
                 review_cells, zero_error_upper_bound, paired, agreement)
from .manipulate import (F0Change, DurationChange, Resynthesis, Tolerance, Check,  # noqa: F401
                         resynthesize, expected_duration, source_time, output_time,
                         scale_formants, shift_formant, apply_gain_curve, continuum,
                         f0_track, reference_at, verify, manipulate_file)
from .perception import (Assignment, TrialPlan, build_trials, check_responses,  # noqa: F401
                         crossover, identification, read_responses, read_stimulus_list,
                         shift_rt, write_trial_list)
from .provenance import (environment_record, diff_environments, code_state,  # noqa: F401
                         time_grid, settings_fingerprint, file_records, make_manifest,
                         check_manifest, read_table, Comparison, compare_tables,
                         distinct_provenance, work_provenance, describe_f0, release_check)
from .adaptive import Quest, p_correct, nearest_level, run_session  # noqa: F401
