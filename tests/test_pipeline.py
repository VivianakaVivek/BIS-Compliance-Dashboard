import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath('.'))

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_certs():
    """Minimal synthetic certifications DataFrame matching the cleaned schema."""
    np.random.seed(0)
    n = 200
    return pd.DataFrame({
        'state': np.random.choice(['Maharashtra', 'Gujarat', 'Tamil Nadu'], n),
        'master_category': np.random.choice(['Electronics', 'Automotive', 'Pharmaceuticals'], n),
        'license_status': np.random.choice(['active', 'expired'], n, p=[0.75, 0.25]),
        'license_validity_years': np.random.choice([1, 2, 3, 5], n),
        'year': np.random.randint(2015, 2025, n),
        'quarter': np.random.randint(1, 5, n),
        'certification_date': pd.date_range('2015-01-01', periods=n, freq='10D'),
    })

@pytest.fixture
def sample_comps():
    """Minimal synthetic complaints DataFrame matching the cleaned schema."""
    np.random.seed(1)
    n = 400
    return pd.DataFrame({
        'state': np.random.choice(['Maharashtra', 'Gujarat', 'Tamil Nadu'], n),
        'master_category': np.random.choice(['Electronics', 'Automotive', 'Pharmaceuticals'], n),
        'resolution_status': np.random.choice(['Resolved', 'Pending', 'Dismissed'], n),
        'resolution_days': np.where(np.random.rand(n) > 0.3, np.random.randint(5, 90, n), np.nan),
        'year': np.random.randint(2015, 2025, n),
        'quarter': np.random.randint(1, 5, n),
        'complaint_date': pd.date_range('2015-01-01', periods=n, freq='5D'),
    })

@pytest.fixture
def sample_iip():
    """Minimal synthetic industrial output DataFrame."""
    np.random.seed(2)
    records = []
    for state in ['Maharashtra', 'Gujarat', 'Tamil Nadu']:
        for sector in ['Electronics', 'Automotive', 'Pharmaceuticals']:
            for year in range(2015, 2025):
                records.append({
                    'state': state, 'master_category': sector,
                    'year': year, 'iip_index_value': np.random.uniform(80, 180)
                })
    return pd.DataFrame(records)


# ── Standardizer Tests ────────────────────────────────────────────────────────

class TestStandardize:
    def test_state_strips_whitespace(self):
        from src.standardize import standardize_state
        assert standardize_state(" orissa ") == "Odisha"

    def test_state_handles_non_string(self):
        from src.standardize import standardize_state
        assert standardize_state(None) == "Unknown"
        assert standardize_state(42) == "Unknown"

    def test_category_direct_match(self):
        from src.standardize import standardize_category
        assert standardize_category("electronics") == "Electronics"

    def test_category_partial_match(self):
        from src.standardize import standardize_category
        assert standardize_category("Electronics Product 1") == "Electronics"

    def test_category_handles_non_string(self):
        from src.standardize import standardize_category
        assert standardize_category(None) == "Unknown"


# ── Analysis Tests ────────────────────────────────────────────────────────────

class TestCrossAnalysis:
    def test_returns_three_values(self, sample_certs, sample_comps, sample_iip):
        from src.analysis import run_cross_analysis
        result = run_cross_analysis(sample_certs, sample_comps, sample_iip)
        assert len(result) == 3

    def test_correlation_is_float(self, sample_certs, sample_comps, sample_iip):
        from src.analysis import run_cross_analysis
        _, _, corr = run_cross_analysis(sample_certs, sample_comps, sample_iip)
        assert isinstance(corr, float)
        assert -1.0 <= corr <= 1.0

    def test_merged_has_required_cols(self, sample_certs, sample_comps, sample_iip):
        from src.analysis import run_cross_analysis
        merged, _, _ = run_cross_analysis(sample_certs, sample_comps, sample_iip)
        for col in ['certification_density', 'complaint_rate', 'iip_index_value']:
            assert col in merged.columns

    def test_gap_df_is_high_output_low_density(self, sample_certs, sample_comps, sample_iip):
        from src.analysis import run_cross_analysis
        merged, gap_df, _ = run_cross_analysis(sample_certs, sample_comps, sample_iip)
        nat_avg_iip = merged['iip_index_value'].mean()
        nat_avg_density = merged['certification_density'].mean()
        if not gap_df.empty:
            assert (gap_df['iip_index_value'] > nat_avg_iip).all()
            assert (gap_df['certification_density'] < nat_avg_density).all()


# ── RF Model Tests ────────────────────────────────────────────────────────────

class TestRFModel:
    def _train(self, certs, comps):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder
        import pandas as pd

        df = certs.copy()
        df['is_expired'] = (df['license_status'] == 'expired').astype(int)
        df['license_age_years'] = df['year'].max() - df['year']
        df['license_validity_years'] = df['license_validity_years'].fillna(2)
        comp_agg = comps.groupby(['state', 'master_category']).size().reset_index(name='complaint_count')
        df = df.merge(comp_agg, on=['state', 'master_category'], how='left')
        df['complaint_count'] = df['complaint_count'].fillna(0)
        le_state = LabelEncoder()
        le_sector = LabelEncoder()
        df['state_encoded'] = le_state.fit_transform(df['state'])
        df['sector_encoded'] = le_sector.fit_transform(df['master_category'])
        X = df[['state_encoded', 'sector_encoded', 'license_age_years', 'license_validity_years', 'complaint_count']]
        y = df['is_expired']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(X_train, y_train)
        return rf, X_test, y_test

    def test_model_trains_without_error(self, sample_certs, sample_comps):
        rf, X_test, y_test = self._train(sample_certs, sample_comps)
        assert rf is not None

    def test_predictions_are_binary(self, sample_certs, sample_comps):
        rf, X_test, _ = self._train(sample_certs, sample_comps)
        preds = rf.predict(X_test)
        assert set(preds).issubset({0, 1})

    def test_probabilities_in_range(self, sample_certs, sample_comps):
        rf, X_test, _ = self._train(sample_certs, sample_comps)
        proba = rf.predict_proba(X_test)[:, 1]
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_feature_importances_sum_to_one(self, sample_certs, sample_comps):
        rf, _, _ = self._train(sample_certs, sample_comps)
        assert abs(rf.feature_importances_.sum() - 1.0) < 1e-6


# ── Data Loader Tests ─────────────────────────────────────────────────────────

class TestDataLoader:
    def test_clean_certifications_creates_master_category(self, tmp_path):
        from src.data_loader import clean_certifications
        raw = tmp_path / "certs.csv"
        cleaned = tmp_path / "certs_clean.csv"
        pd.DataFrame({
            'state': ['Maharashtra', 'orissa'], 'sector': ['Electronics', 'Auto Parts'],
            'product_category': ['Elec P1', 'Auto P2'], 'certification_date': ['2020-01-01', '2021-06-15'],
            'license_status': ['active', 'expired'], 'license_validity_years': [2, 3]
        }).to_csv(raw, index=False)
        df = clean_certifications(str(raw), str(cleaned))
        assert 'master_category' in df.columns
        assert 'year' in df.columns

    def test_clean_complaints_resolves_state_name(self, tmp_path):
        from src.data_loader import clean_complaints
        raw = tmp_path / "comps.csv"
        cleaned = tmp_path / "comps_clean.csv"
        pd.DataFrame({
            'state': [' pondicherry', 'maharashtra'], 'product_category': ['Electronics', 'Foods'],
            'complaint_date': ['2020-03-01', '2021-07-10'], 'complaint_type': ['Defective', 'Poor Quality'],
            'resolution_status': ['Resolved', 'Pending'], 'resolution_days': [30, None]
        }).to_csv(raw, index=False)
        df = clean_complaints(str(raw), str(cleaned))
        assert 'Puducherry' in df['state'].values
        assert 'Maharashtra' in df['state'].values


# ── Bug-Fix Regression Tests ─────────────────────────────────────────────────

class TestStandardizeBugFixes:
    """Regression tests for the two standardize.py bugs fixed in this session."""

    def test_delhi_trailing_space_still_resolves(self):
        """Bug: 'delhi ' with trailing space was a dead key (stripped before lookup).
        After fix: 'delhi' (stripped) correctly maps to 'NCT of Delhi'."""
        from src.standardize import standardize_state
        # Both variants must resolve to the same canonical value
        assert standardize_state("delhi") == "NCT of Delhi"
        assert standardize_state("delhi ") == "NCT of Delhi"   # trailing space stripped
        assert standardize_state(" delhi") == "NCT of Delhi"   # leading space stripped
        assert standardize_state(" delhi ") == "NCT of Delhi"  # both

    def test_no_contradictory_delhi_mapping(self):
        """Bug: original code had 'delhi ' -> 'Delhi' AND 'delhi' -> 'NCT of Delhi'.
        After fix: only one canonical mapping exists."""
        from src.standardize import STATE_MAPPING
        # 'delhi ' (with trailing space) must NOT be a key — it was unreachable dead code
        assert "delhi " not in STATE_MAPPING
        # 'delhi' (stripped) must map unambiguously
        assert STATE_MAPPING["delhi"] == "NCT of Delhi"

    def test_empty_string_returns_unknown(self):
        from src.standardize import standardize_state, standardize_category
        assert standardize_state("") == "Unknown"
        assert standardize_state("   ") == "Unknown"
        assert standardize_category("") == "Unknown"


# ── Config Module Tests ──────────────────────────────────────────────────────

class TestConfig:
    def test_paths_are_path_objects(self):
        from config import Paths
        from pathlib import Path
        assert isinstance(Paths.RAW_DIR, Path)
        assert isinstance(Paths.CLEANED_DIR, Path)
        assert isinstance(Paths.CLEAN_CERTS, Path)

    def test_model_config_values_are_sane(self):
        from config import ModelConfig
        assert 1 <= ModelConfig.RF_MAX_DEPTH <= 50
        assert 0 < ModelConfig.TEST_SIZE < 1
        assert ModelConfig.RF_N_ESTIMATORS > 0

    def test_data_config_ratios_are_valid(self):
        from config import DataConfig
        assert 0 < DataConfig.ACTIVE_RATIO < 1
        assert 0 < DataConfig.RESOLVED_RATIO < 1
        assert DataConfig.YEAR_START < DataConfig.YEAR_END

    def test_get_logger_returns_logger(self):
        from config import get_logger
        import logging
        log = get_logger("test_module")
        assert isinstance(log, logging.Logger)


# ── Analysis Input Validation Tests ──────────────────────────────────────────

class TestAnalysisValidation:
    def test_raises_on_missing_column(self, sample_iip):
        from src.analysis import run_cross_analysis
        bad_certs = pd.DataFrame({'state': ['X'], 'year': [2020]})  # missing master_category
        good_comps = pd.DataFrame({'state': ['X'], 'master_category': ['Electronics'], 'year': [2020]})
        with pytest.raises(ValueError, match="missing required columns"):
            run_cross_analysis(bad_certs, good_comps, sample_iip)

    def test_corr_is_float_not_nan(self, sample_certs, sample_comps, sample_iip):
        from src.analysis import run_cross_analysis
        _, _, corr = run_cross_analysis(sample_certs, sample_comps, sample_iip)
        assert isinstance(corr, float)
        assert corr == corr  # NaN != NaN; this passes only if not NaN


# ── Public API (src/__init__.py) Tests ───────────────────────────────────────

class TestSrcPublicAPI:
    def test_can_import_run_cross_analysis_from_src(self):
        from src import run_cross_analysis
        assert callable(run_cross_analysis)

    def test_can_import_clean_functions_from_src(self):
        from src import clean_certifications, clean_complaints, clean_industrial_output
        assert callable(clean_certifications)
        assert callable(clean_complaints)
        assert callable(clean_industrial_output)

    def test_can_import_standardize_from_src(self):
        from src import standardize_state, standardize_category
        assert callable(standardize_state)
        assert callable(standardize_category)
