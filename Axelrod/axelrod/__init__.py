# isort:skip_file
DEFAULT_TURNS = 200

# Lightweight imports - core game functionality only
from axelrod.version import __version__
from axelrod.action import Action
from axelrod.random_ import Pdf, RandomGenerator, BulkRandomGenerator

# Initialize module level Random
# This is initially seeded by the clock / OS entropy pool
# It is not used if user specifies seeds everywhere and should only be
# used internally by the library and in certain tests that need to set
# its seed.
_module_random = RandomGenerator()

from axelrod.load_data_ import load_pso_tables
from axelrod.game import DefaultGame, AsymmetricGame, Game
from axelrod.history import History, LimitedHistory
from axelrod.player import Player
from axelrod.classifier import Classifiers
from axelrod.mock_player import MockPlayer
from axelrod.match import Match, AsyncMatch
from axelrod.strategies import *
from axelrod.deterministic_cache import DeterministicCache

# Heavy imports removed to improve performance:
# - plot (matplotlib, result_set/dask dependencies)  
# - result_set (dask, numpy)
# - tournament (torch multiprocessing)
# - moran (potentially heavy)
# - ecosystem (potentially heavy)
# - fingerprint (potentially heavy)
# - evolvable_player (may have heavy deps)
# - graph (may have heavy deps)
# - match_generator (may have heavy deps)

# These can still be imported directly if needed:
# from axelrod.plot import Plot
# from axelrod.tournament import Tournament
# from axelrod.result_set import ResultSet
