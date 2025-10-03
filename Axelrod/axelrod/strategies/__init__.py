# Lightweight strategies import - only core strategies
# Heavy imports and classifications removed for performance

# Import only essential strategies for basic functionality
from .cooperator import Cooperator, TrickyCooperator
from .defector import Defector, TrickyDefector  
from .titfortat import TitForTat, AntiTitForTat, SuspiciousTitForTat
from .alternator import Alternator
from .rand import Random
from .grudger import Grudger
from .human import Human, HumanAsync, HumanPreset

# Basic strategy collection for quick access
demo_strategies = [Cooperator, Defector, TitForTat, Grudger, Random]

# For compatibility - lazy loading of full strategy list
_all_strategies = None
_strategies_loaded = False

def get_all_strategies():
    """Lazy load all strategies when needed."""
    global _all_strategies, _strategies_loaded
    if not _strategies_loaded:
        from ._strategies import all_strategies
        _all_strategies = all_strategies
        _strategies_loaded = True
    return _all_strategies

# For now, just make a simple reference
# Full strategy list is available via get_all_strategies() function

# Minimal strategy list for fast import
basic_strategies = demo_strategies


def filtered_strategies(filterset, strategies=get_all_strategies()):
    """
    Applies the filters defined in the given filterset dict and returns those
    strategy classes which pass all of those filters from the given list of
    strategies.

    e.g.

    For the filterset dict:
        {
            'stochastic': True,
            'min_memory_depth': 2
        }

    the function will return a list of all deterministic strategies with a
    memory_depth of 2 or more.

    Parameters
    ----------
        filterset : dict
            mapping filter name to criterion.
            e.g.
                {
                    'stochastic': True,
                    'min_memory_depth': 2
                }
        strategies: list
            of subclasses of axelrod.Player

    Returns
    -------
        list

        of subclasses of axelrod.Player

    """
    return [s for s in strategies if passes_filterset(s, filterset)]
