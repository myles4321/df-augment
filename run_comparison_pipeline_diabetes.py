"""Pima Indians Diabetes: compare tabular techniques on a fixed, all-real test set.

Usage:
    uv run python run_comparison_pipeline_diabetes.py
    uv run python run_comparison_pipeline_diabetes.py --seeds 42 --seeds 43 --seeds 44
    uv run python run_comparison_pipeline_diabetes.py --no-analyze   # data checks only

The real rows are split once into an 80% train pool and a 20% test set, only
the train pool is augmented, and df-analyze scores every technique on the same
real test rows. See ``compare_tabular_techniques.py`` for the full protocol.
Results go to ``tabular_eval/diabetes/``.

Earlier versions of this script augmented the whole dataset, dropped the
lineage columns, and let df-analyze split the result at random, so synthetic
copies of training rows ended up in the holdout set. Results from those runs
(``pipeline_results_diabetes/``) overstate every technique.
"""

from compare_tabular_techniques import make_app

if __name__ == "__main__":
    make_app("diabetes")()
