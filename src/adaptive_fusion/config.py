"""Experiment settings loaded from a TOML file."""

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

SYNTHETIC_SECTION = "synthetic"
SPLIT_SECTION = "split"
SEEDS_SECTION = "seeds"
BASE_MODELS_SECTION = "base_models"
FUSION_SECTION = "fusion"
COMPARISON_SECTION = "comparison"
ELEC2_SECTION = "elec2"
NBA_SECTION = "nba"
BANK_SECTION = "bank"
SECTIONS = (
    SYNTHETIC_SECTION,
    SPLIT_SECTION,
    SEEDS_SECTION,
    BASE_MODELS_SECTION,
    FUSION_SECTION,
    COMPARISON_SECTION,
    ELEC2_SECTION,
    NBA_SECTION,
    BANK_SECTION,
)

SHARE_TOLERANCE = 1e-9


def _check_integer(name: str, value, minimum: int) -> None:
    """Raise ValueError unless value is an integer not smaller than minimum."""
    # bool is a subclass of int in Python, so it has to be excluded explicitly.
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _check_number(name: str, value) -> None:
    """Raise ValueError unless value is a finite number."""
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


@dataclass(frozen=True)
class Config:
    """Settings of one experiment. Invalid values are rejected when the object is created."""

    seed: int
    batch_size: int = 50
    label_delay: int = 0

    def __post_init__(self):
        for name, minimum in (("seed", 0), ("batch_size", 1), ("label_delay", 0)):
            _check_integer(name, getattr(self, name), minimum)


@dataclass(frozen=True)
class SyntheticSettings:
    """Settings of the artificial data. Impossible values are rejected."""

    batch_size: int
    n_batches: int
    change_batch: int  # first changed batch, counted from 0
    gradual_batches: int  # length of the transition in the gradual scenario
    data_shift: float  # how far the mean of a feature moves
    concept_strength: float  # 0: relation unchanged, 0.5: no product x3 * x4, 1: reversed sign
    partial_strength: float  # the same scale, used in the partial change scenario
    class_share_after: float  # P(Y=1) after the change in the class share scenario

    def __post_init__(self):
        _check_integer("batch_size", self.batch_size, 1)
        _check_integer("n_batches", self.n_batches, 2)
        _check_integer("change_batch", self.change_batch, 1)
        _check_integer("gradual_batches", self.gradual_batches, 1)
        for name in ("data_shift", "concept_strength", "partial_strength", "class_share_after"):
            _check_number(name, getattr(self, name))

        if self.change_batch > self.n_batches - 1:
            raise ValueError(
                f"change_batch must be between 1 and n_batches - 1 = {self.n_batches - 1}, "
                f"got {self.change_batch}"
            )
        if self.change_batch + self.gradual_batches > self.n_batches:
            raise ValueError(
                f"gradual_batches runs past the end of the data: {self.change_batch} + "
                f"{self.gradual_batches} is more than n_batches = {self.n_batches}"
            )
        for name in ("concept_strength", "partial_strength"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1], got {getattr(self, name)}")
        if not 0 < self.class_share_after < 1:
            raise ValueError(
                f"class_share_after must lie strictly between 0 and 1, got {self.class_share_after}"
            )


@dataclass(frozen=True)
class SplitSettings:
    """Shares of the periods, counted in batches and in time order."""

    training_share: float
    tuning_share: float
    test_share: float
    validation_share: float  # last part of the training period, used to choose model settings

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            _check_number(field.name, value)
            if value <= 0:
                raise ValueError(f"{field.name} must be positive, got {value}")
        total = self.training_share + self.tuning_share + self.test_share
        if abs(total - 1) > SHARE_TOLERANCE:
            raise ValueError(
                f"training_share, tuning_share and test_share must add up to 1, got {total}"
            )
        if self.validation_share >= 1:
            raise ValueError(f"validation_share must be below 1, got {self.validation_share}")


@dataclass(frozen=True)
class SeedSets:
    """Seeds of the artificial data. Both ends of each set belong to it."""

    development_first: int
    development_last: int
    test_first: int  # test seeds are reserved for the final experiments
    test_last: int

    def __post_init__(self):
        for field in fields(self):
            _check_integer(field.name, getattr(self, field.name), 0)
        for name in ("development", "test"):
            first, last = getattr(self, f"{name}_first"), getattr(self, f"{name}_last")
            if last < first:
                raise ValueError(f"{name}_last must be at least {name}_first = {first}, got {last}")
        if self.development_first <= self.test_last and self.test_first <= self.development_last:
            raise ValueError(
                f"development seeds {self.development_first}-{self.development_last} overlap "
                f"with test seeds {self.test_first}-{self.test_last}"
            )

    @property
    def development(self) -> range:
        """Seeds for everything that is looked at while the method is being built."""
        return range(self.development_first, self.development_last + 1)


def _check_count(name: str, value) -> None:
    _check_integer(name, value, 1)


def _check_positive(name: str, value) -> None:
    _check_number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _check_not_negative(name: str, value) -> None:
    _check_number(name, value)
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")


def _check_max_features(name: str, value) -> None:
    if value not in ("sqrt", "all"):
        raise ValueError(f'{name} must be "sqrt" or "all", got {value!r}')


# Settings of every base model, each with a function that checks a single value.
MODEL_PARAMETERS = {
    "logistic_regression": {"C": _check_positive},
    "random_forest": {
        "n_estimators": _check_count,
        "min_samples_leaf": _check_count,
        "max_features": _check_max_features,
    },
    "xgboost": {
        "learning_rate": _check_positive,
        "max_depth": _check_count,
        "n_estimators": _check_count,
    },
    "mlp": {"neurons": _check_count, "alpha": _check_positive, "max_iter": _check_count},
}


def _check_grids(grids, parameters: dict[str, dict], section: str) -> None:
    """Raise ValueError unless grids has a list of correct values for every parameter."""
    for name, checks in parameters.items():
        grid = getattr(grids, name)
        where = f"[{section}.{name}]"
        if not isinstance(grid, dict):
            raise ValueError(f"{where} must be a section, got {grid!r}")
        _check_names(grid, set(checks), where)
        for parameter, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"{name}.{parameter} must be a non-empty list, got {values!r}")
            for value in values:
                checks[parameter](f"{name}.{parameter}", value)


@dataclass(frozen=True)
class ModelGrids:
    """Values to try for every setting of every base model. All combinations are compared."""

    logistic_regression: dict[str, list]
    random_forest: dict[str, list]
    xgboost: dict[str, list]
    mlp: dict[str, list]

    def __post_init__(self):
        _check_grids(self, MODEL_PARAMETERS, BASE_MODELS_SECTION)


@dataclass(frozen=True)
class FusionSettings:
    """Settings of the fusion methods and of their comparison."""

    correction_window: int  # revealed batches on which the correction is fitted
    first_scored_batch: int  # numbered as in the full data, both ends belong to the range
    last_scored_batch: int
    batches_after_change: int  # length of the period in which the reaction is measured
    constant_step_windows: list[int]  # all combinations of windows and steps are compared
    constant_step_sizes: list[float]

    def __post_init__(self):
        _check_count("correction_window", self.correction_window)
        _check_integer("first_scored_batch", self.first_scored_batch, 0)
        _check_integer("last_scored_batch", self.last_scored_batch, self.first_scored_batch)
        _check_count("batches_after_change", self.batches_after_change)
        for name, check in (
            ("constant_step_windows", _check_count),
            ("constant_step_sizes", _check_positive),
        ):
            values = getattr(self, name)
            if not isinstance(values, list) or not values:
                raise ValueError(f"{name} must be a non-empty list, got {values!r}")
            for value in values:
                check(name, value)
        if max(self.constant_step_sizes) > 1:
            raise ValueError(
                f"constant_step_sizes must lie in (0, 1], got {self.constant_step_sizes}"
            )


def _check_input(name: str, value) -> None:
    if value not in ("probability", "logit"):
        raise ValueError(f'{name} must be "probability" or "logit", got {value!r}')


def _check_forgetting(name: str, value) -> None:
    _check_positive(name, value)
    if value > 1:
        raise ValueError(f"{name} must lie in (0, 1], got {value}")


def _check_switch(name: str, value) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")


def _check_part(name: str, value) -> None:
    _check_number(name, value)
    if not 0 <= value < 1:
        raise ValueError(f"{name} must lie in [0, 1), got {value}")


# Settings of every comparison method, each with a function that checks a single value.
METHOD_PARAMETERS = {
    "stacking": {"inputs": _check_input, "C": _check_positive},
    "loss_weighting": {"window": _check_count, "power": _check_positive},
    "dma": {"forgetting": _check_forgetting, "switching": _check_switch},
    "qp_bayes": {"drift": _check_not_negative, "start_variance": _check_positive},
    "boa": {"forgetting": _check_part, "fixed_share": _check_part},
}


@dataclass(frozen=True)
class MethodGrids:
    """Values to try for every setting of every comparison method."""

    stacking: dict[str, list]
    loss_weighting: dict[str, list]
    dma: dict[str, list]
    qp_bayes: dict[str, list]
    boa: dict[str, list]

    def __post_init__(self):
        _check_grids(self, METHOD_PARAMETERS, COMPARISON_SECTION)


def _check_versions(features) -> None:
    """Raise ValueError unless every version of the features is a list of different names."""
    if not isinstance(features, dict) or not features:
        raise ValueError(f"features must be a section with lists, got {features!r}")
    for version, names in features.items():
        if not isinstance(names, list) or not names:
            raise ValueError(f"features.{version} must be a non-empty list, got {names!r}")
        if len(set(names)) < len(names):
            raise ValueError(f"features.{version} must not repeat, got {names}")


@dataclass(frozen=True)
class Elec2Settings:
    """Periods and features of the Elec2 data. Batches are numbered from 0 in the whole file."""

    tuning_batch: int  # first batch after the training period
    first_scored_batch: int  # earlier tuning batches are a warm-up of the fusion methods
    test_batch: int  # first batch of the test period
    # Versions of the features, the main one first: names from FEATURES in elec2_features.py.
    features: dict[str, list[str]]
    price_constant: float  # added to the standard deviation of the price in the relative features
    bootstrap_block: int  # batches drawn together
    bootstrap_samples: int
    model_seeds: int  # seeds of the base models compared in elec2_seed_check

    def __post_init__(self):
        _check_integer("tuning_batch", self.tuning_batch, 2)
        _check_integer("first_scored_batch", self.first_scored_batch, self.tuning_batch + 1)
        _check_integer("test_batch", self.test_batch, self.first_scored_batch + 1)
        _check_count("bootstrap_block", self.bootstrap_block)
        _check_count("bootstrap_samples", self.bootstrap_samples)
        _check_integer("model_seeds", self.model_seeds, 2)
        _check_not_negative("price_constant", self.price_constant)
        _check_versions(self.features)


def _check_season(name: str, value) -> None:
    """Raise ValueError unless value looks like "2014-15"."""
    correct = isinstance(value, str) and len(value) == 7 and value[4] == "-"
    correct = correct and (value[:4] + value[5:]).isdigit()
    if not correct or (int(value[:4]) + 1) % 100 != int(value[5:]):
        raise ValueError(f'{name} must be a season such as "2014-15", got {value!r}')


def _check_other_blocks(values) -> None:
    if not isinstance(values, list):
        raise ValueError(f"bootstrap_other_blocks must be a list, got {values!r}")
    for value in values:
        _check_count("bootstrap_other_blocks", value)


@dataclass(frozen=True)
class NbaSettings:
    """Seasons, features and analysis of the NBA data."""

    history_season: str  # used only to calculate features
    training_seasons: list[str]  # the settings of the base models are chosen on the last one
    tuning_seasons: list[str]
    test_seasons: list[str]
    features: list[str]  # names from FEATURES in nba_features.py, the same for both teams
    form_games: int  # number of the last games that describe the form of a team
    max_rest_days: int
    bootstrap_block: int  # batches drawn together
    bootstrap_other_blocks: list[int]  # other lengths, to see if the answers depend on it
    bootstrap_samples: int
    model_seeds: int  # seeds of the base models
    absence_games: int  # last games of a team in which the minutes of its players are counted
    absence_min_games: int  # with fewer of them there is no index
    absence_shuffles: int

    def __post_init__(self):
        _check_season("history_season", self.history_season)
        for name in ("training_seasons", "tuning_seasons", "test_seasons"):
            values = getattr(self, name)
            if not isinstance(values, list) or not values:
                raise ValueError(f"{name} must be a non-empty list, got {values!r}")
            for value in values:
                _check_season(name, value)
        if len(self.training_seasons) < 2:
            raise ValueError("training_seasons must have at least 2 seasons, one for validation")
        years = [int(season[:4]) for season in self.seasons]
        if years != list(range(years[0], years[0] + len(years))):
            raise ValueError(f"the seasons must follow each other, got {', '.join(self.seasons)}")
        for name in (
            "form_games",
            "max_rest_days",
            "bootstrap_block",
            "bootstrap_samples",
            "model_seeds",
            "absence_games",
            "absence_min_games",
            "absence_shuffles",
        ):
            _check_count(name, getattr(self, name))
        if self.absence_min_games > self.absence_games:
            raise ValueError(
                f"absence_min_games must be at most absence_games = {self.absence_games}, "
                f"got {self.absence_min_games}"
            )
        _check_other_blocks(self.bootstrap_other_blocks)
        if not isinstance(self.features, list) or not self.features:
            raise ValueError(f"features must be a non-empty list, got {self.features!r}")
        if len(set(self.features)) < len(self.features):
            raise ValueError(f"features must not repeat, got {self.features}")

    @property
    def open_seasons(self) -> list[str]:
        """Seasons that may be looked at before the final experiments."""
        return [self.history_season, *self.training_seasons, *self.tuning_seasons]

    @property
    def seasons(self) -> list[str]:
        return [*self.open_seasons, *self.test_seasons]


def _check_month(name: str, value) -> None:
    """Raise ValueError unless value looks like "2009-03"."""
    correct = isinstance(value, str) and len(value) == 7 and value[4] == "-"
    correct = correct and (value[:4] + value[5:]).isdigit()
    if not correct or not 1 <= int(value[5:]) <= 12:
        raise ValueError(f'{name} must be a month such as "2009-03", got {value!r}')


@dataclass(frozen=True)
class BankSettings:
    """Periods and features of the Bank Marketing data. Months are written like "2009-03"."""

    validation_month: str  # first month used to choose the settings of the base models
    tuning_month: str  # first month after the training period
    test_month: str  # first month of the test period
    # Versions of the features, the main one first: names from bank_features.py.
    features: dict[str, list[str]]
    bootstrap_block: int  # batches drawn together
    bootstrap_other_blocks: list[int]  # other lengths, to see if the answers depend on it
    bootstrap_samples: int
    model_seeds: int  # seeds of the base models

    def __post_init__(self):
        months = [self.validation_month, self.tuning_month, self.test_month]
        for name, value in zip(
            ("validation_month", "tuning_month", "test_month"), months, strict=True
        ):
            _check_month(name, value)
        # Texts in this form have the same order as the months.
        if not months[0] < months[1] < months[2]:
            raise ValueError(f"the periods must follow each other, got {', '.join(months)}")
        for name in ("bootstrap_block", "bootstrap_samples", "model_seeds"):
            _check_count(name, getattr(self, name))
        _check_other_blocks(self.bootstrap_other_blocks)
        _check_versions(self.features)


def _read_toml(path: str | Path) -> dict:
    with open(path, "rb") as file:
        return tomllib.load(file)


def _check_unknown(values: dict, allowed: set[str], where: str) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unknown {where} fields: {', '.join(unknown)}")


def _check_names(values: dict, expected: set[str], where: str) -> None:
    """Raise ValueError unless exactly the expected fields are present."""
    _check_unknown(values, expected, where)
    missing = sorted(expected - set(values))
    if missing:
        raise ValueError(f"missing {where} fields: {', '.join(missing)}")


def _load_section(path: str | Path, section: str, settings_class, **known):
    """Read one section of the file. Fields given in known must not appear in the section."""
    values = _read_toml(path).get(section)
    if not isinstance(values, dict):
        raise ValueError(f"config section [{section}] is missing")
    expected = {field.name for field in fields(settings_class)} - set(known)
    _check_names(values, expected, f"[{section}]")
    return settings_class(**known, **values)


def load_config(path: str | Path) -> Config:
    """Read a TOML file and return a validated Config. The sections are left out."""
    values = {name: value for name, value in _read_toml(path).items() if name not in SECTIONS}

    _check_unknown(values, {field.name for field in fields(Config)}, "config")
    if "seed" not in values:
        raise ValueError("config field 'seed' is missing")
    return Config(**values)


def load_synthetic_settings(path: str | Path) -> SyntheticSettings:
    """Read the [synthetic] section. The batch size comes from the main part of the same file."""
    batch_size = load_config(path).batch_size
    return _load_section(path, SYNTHETIC_SECTION, SyntheticSettings, batch_size=batch_size)


def load_split_settings(path: str | Path) -> SplitSettings:
    """Read the [split] section."""
    return _load_section(path, SPLIT_SECTION, SplitSettings)


def load_seed_sets(path: str | Path) -> SeedSets:
    """Read the [seeds] section."""
    return _load_section(path, SEEDS_SECTION, SeedSets)


def load_model_grids(path: str | Path) -> ModelGrids:
    """Read the [base_models] section with one subsection per model."""
    return _load_section(path, BASE_MODELS_SECTION, ModelGrids)


def load_fusion_settings(path: str | Path) -> FusionSettings:
    """Read the [fusion] section."""
    return _load_section(path, FUSION_SECTION, FusionSettings)


def load_method_grids(path: str | Path) -> MethodGrids:
    """Read the [comparison] section with one subsection per method."""
    return _load_section(path, COMPARISON_SECTION, MethodGrids)


def load_elec2_settings(path: str | Path) -> Elec2Settings:
    """Read the [elec2] section."""
    return _load_section(path, ELEC2_SECTION, Elec2Settings)


def load_nba_settings(path: str | Path) -> NbaSettings:
    """Read the [nba] section."""
    return _load_section(path, NBA_SECTION, NbaSettings)


def load_bank_settings(path: str | Path) -> BankSettings:
    """Read the [bank] section."""
    return _load_section(path, BANK_SECTION, BankSettings)
