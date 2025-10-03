from math import ceil, log
import asyncio

import axelrod.interaction_utils as iu
from axelrod import DEFAULT_TURNS, Classifiers
from axelrod.action import Action
from axelrod.deterministic_cache import DeterministicCache
from axelrod.game import Game
from axelrod.random_ import RandomGenerator

C, D = Action.C, Action.D


def is_stochastic(players, noise):
    """Determines if a match is stochastic -- true if there is noise or if any
    of the players involved is stochastic."""
    return noise or any(map(Classifiers["stochastic"], players))


class AsyncMatch(object):
    """Async version of Match class that allows round-by-round adjudication."""
    
    def __init__(
        self,
        players,
        turns=None,
        prob_end=None,
        game=None,
        noise=0,
        match_attributes=None,
        reset=True,
        seed=None,
    ):
        """
        Parameters
        ----------
        players : tuple
            A pair of axelrod.Player objects (can include async strategies)
        turns : integer
            The number of turns per match
        prob_end : float
            The probability of a given turn ending a match
        game : axelrod.Game
            The game object used to score the match
        noise : float
            The probability that a player's intended action should be flipped
        match_attributes : dict
            Mapping attribute names to values which should be passed to players
        reset : bool
            Whether to reset players or not
        seed : int
            Random seed for reproducibility
        """
        self.turns, self.prob_end = turns, prob_end
        if prob_end is None:
            self.prob_end = 0
        if turns is None:
            self.turns = float("inf")
        if turns is None and prob_end is None:
            self.turns = DEFAULT_TURNS

        self.result = []
        self.noise = noise
        self.current_round = 0
        self.done = False
        self.total_turns = None  # Will be set when match starts

        self.game = game
        if game is None:
            self.game = Game()

        self.match_attributes = match_attributes
        if match_attributes is None:
            known_turns = self.turns if prob_end is None else float("inf")
            self.match_attributes = {
                "length": known_turns,
                "game": self.game,
                "noise": self.noise,
            }

        self.players = list(players)
        self.reset = reset

        self.set_seed(seed)
        
        # Initialize players
        if self.reset:
            for p in self.players:
                p.reset()
                p.set_match_attributes(**self.match_attributes)

    def set_seed(self, seed):
        """Sets a random seed for the Match, for reproducibility."""
        self.seed = seed
        self._random = RandomGenerator(seed=self.seed)

    @property
    def players(self):
        return self._players

    @players.setter
    def players(self, players):
        """Ensure that players are passed the match attributes"""
        newplayers = []
        for player in players:
            player.set_match_attributes(**self.match_attributes)
            newplayers.append(player)
        self._players = newplayers

    async def start_match(self):
        """Initialize the match and determine total turns."""
        if self.prob_end:
            r = self._random.random()
            self.total_turns = min(sample_length(self.prob_end, r), self.turns)
        else:
            self.total_turns = self.turns
            
        # Set seeds for stochastic players
        for p in self.players:
            if Classifiers["stochastic"](p):
                p.set_seed(self._random.random_seed_int())
                
        self.current_round = 0
        self.done = False
        return self.total_turns

    async def adjudicate(self, external_input=None):
        """
        Adjudicate one round of the match.
        
        Parameters
        ----------
        external_input : dict, optional
            External input to override player actions. Supports flexible patterns:
            
            Force player 0 action: {'player_0': 'C'} or {'player_0': 'D'}
            Force player 1 action: {'player_1': 'C'} or {'player_1': 'D'}
            Force both actions: {'player_0': 'C', 'player_1': 'D'}
            
            Examples:
            - await m.adjudicate({'player_0': 'C'})  # Force player 0 to cooperate
            - await m.adjudicate({'player_1': 'D'})  # Force player 1 to defect
            - await m.adjudicate({'player_0': 'C', 'player_1': 'D'})  # Control both
            - await m.adjudicate()  # Normal play (no overrides)
            
        Returns
        -------
        dict
            Round result containing:
            - 'actions': tuple of (player1_action, player2_action)
            - 'round': current round number
            - 'done': whether match is complete
            - 'scores': current scores for both players
            - 'total_rounds': total rounds in match
        """
        if self.done:
            return self._get_final_result()
            
        if self.current_round >= self.total_turns:
            self.done = True
            return self._get_final_result()

        # Execute one round with async support
        plays = await self._async_simultaneous_play(external_input)
        self.result.append(plays)
        self.current_round += 1
        
        # Check if match should end
        if self.current_round >= self.total_turns:
            self.done = True
            
        return {
            'actions': plays,
            'round': self.current_round,
            'done': self.done,
            'scores': self.scores() if self.result else (0, 0),
            'total_rounds': self.total_turns,
            'result_history': list(self.result),  # Copy of full history
        }

    async def _async_simultaneous_play(self, external_input=None):
        """Execute one round with async support for strategies."""
        player1, player2 = self.players[0], self.players[1]
        
        # Extract player-specific external input if provided
        # Supports flexible formats: 
        # - {'player_0': 'C'} (force player 0 to cooperate)
        # - {'player_1': 'D'} (force player 1 to defect)  
        # - {'player_0': 'C', 'player_1': 'D'} (control both players)
        player1_input = None
        player2_input = None
        if external_input:
            player1_input = external_input.get('player_0', None)
            player2_input = external_input.get('player_1', None)
        
        # Handle player 1 action - check for external override first
        if player1_input in ['C', 'D']:
            # External input overrides strategy
            s1 = C if player1_input == 'C' else D
        else:
            # Use player's normal strategy
            if hasattr(player1.strategy, '__call__') and asyncio.iscoroutinefunction(player1.strategy):
                s1 = await player1.strategy(player2)
            else:
                s1 = player1.strategy(player2)
            
        # Handle player 2 action - check for external override first  
        if player2_input in ['C', 'D']:
            # External input overrides strategy
            s2 = C if player2_input == 'C' else D
        else:
            # Use player's normal strategy
            if hasattr(player2.strategy, '__call__') and asyncio.iscoroutinefunction(player2.strategy):
                s2 = await player2.strategy(player1)
            else:
                s2 = player2.strategy(player1)
        
        # Apply noise if specified
        if self.noise:
            s1 = self._random.random_flip(s1, self.noise)
            s2 = self._random.random_flip(s2, self.noise)
            
        # Update player histories
        player1.update_history(s1, s2)
        player2.update_history(s2, s1)
        
        return s1, s2

    def _get_final_result(self):
        """Get final match result."""
        return {
            'actions': None,
            'round': self.current_round,
            'done': True,
            'scores': self.scores() if self.result else (0, 0),
            'total_rounds': self.total_turns,
            'result_history': list(self.result),
            'final_score': self.final_score() if self.result else (0, 0),
            'winner': self.winner() if self.result else None,
        }

    async def play_async(self):
        """Play the entire match asynchronously (alternative to stepping)."""
        await self.start_match()
        results = []
        
        while not self.done:
            round_result = await self.adjudicate()
            results.append(round_result)
            
        return results

    # Keep all the existing scoring methods
    def scores(self):
        """Returns the scores of the previous Match plays."""
        return iu.compute_scores(self.result, self.game)

    def final_score(self):
        """Returns the final score for a Match."""
        return iu.compute_final_score(self.result, self.game)

    def final_score_per_turn(self):
        """Returns the mean score per round for a Match."""
        return iu.compute_final_score_per_turn(self.result, self.game)

    def winner(self):
        """Returns the winner of the Match."""
        winner_index = iu.compute_winner_index(self.result, self.game)
        if winner_index is False:  # No winner
            return False
        if winner_index is None:  # No plays
            return None
        return self.players[winner_index]

    def cooperation(self):
        """Returns the count of cooperations by each player."""
        return iu.compute_cooperations(self.result)

    def normalised_cooperation(self):
        """Returns the count of cooperations by each player per turn."""
        return iu.compute_normalised_cooperation(self.result)

    def state_distribution(self):
        """Returns the count of each state for a set of interactions."""
        return iu.compute_state_distribution(self.result)

    def normalised_state_distribution(self):
        """Returns the normalized count of each state for a set of interactions."""
        return iu.compute_normalised_state_distribution(self.result)

    def sparklines(self, c_symbol="█", d_symbol=" "):
        return iu.compute_sparklines(self.result, c_symbol, d_symbol)

    def __len__(self):
        return self.total_turns if self.total_turns else self.turns


class Match(object):
    """The Match class conducts matches between two players."""

    def __init__(
        self,
        players,
        turns=None,
        prob_end=None,
        game=None,
        deterministic_cache=None,
        noise=0,
        match_attributes=None,
        reset=True,
        seed=None,
    ):
        """
        Parameters
        ----------
        players : tuple
            A pair of axelrod.Player objects
        turns : integer
            The number of turns per match
        prob_end : float
            The probability of a given turn ending a match
        game : axelrod.Game
            The game object used to score the match
        deterministic_cache : axelrod.DeterministicCache
            A cache of resulting actions for deterministic matches
        noise : float
            The probability that a player's intended action should be flipped
        match_attributes : dict
            Mapping attribute names to values which should be passed to players.
            The default is to use the correct values for turns, game and noise
            but these can be overridden if desired.
        reset : bool
            Whether to reset players or not
        seed : int
            Random seed for reproducibility
        """

        self.turns, self.prob_end = turns, prob_end
        if prob_end is None:
            self.prob_end = 0
        if turns is None:
            self.turns = float("inf")
        if turns is None and prob_end is None:
            self.turns = DEFAULT_TURNS

        self.result = []
        self.noise = noise

        self.game = game
        if game is None:
            self.game = Game()

        self._cache = deterministic_cache
        if deterministic_cache is None:
            self._cache = DeterministicCache()

        self.match_attributes = match_attributes
        if match_attributes is None:
            # known_turns = inf if both prob_end and turns are None, else turns
            known_turns = self.turns if prob_end is None else float("inf")
            self.match_attributes = {
                "length": known_turns,
                "game": self.game,
                "noise": self.noise,
            }

        self.players = list(players)
        self.reset = reset

        self.set_seed(seed)

    def set_seed(self, seed):
        """Sets a random seed for the Match, for reproducibility. Initializes
        a match-wide RNG instance which is used to propagate seeds to the Players
        and to generate random values for noise. Seeds are only set for stochastic players.
        Any seeds set on Players before being passed to Match will be overwritten.
        However, Evolvable Players may have already used their seeds to initialize
        their parameters, if underspecified.
        """
        self.seed = seed
        self._random = RandomGenerator(seed=self.seed)

    @property
    def players(self):
        return self._players

    @players.setter
    def players(self, players):
        """Ensure that players are passed the match attributes"""
        newplayers = []
        for player in players:
            player.set_match_attributes(**self.match_attributes)
            newplayers.append(player)
        self._players = newplayers

    @property
    def _stochastic(self):
        """
        A boolean to show whether a match between two players would be
        stochastic.
        """
        return is_stochastic(self.players, self.noise)

    @property
    def _cache_update_required(self):
        """
        A boolean to show whether the deterministic cache should be updated.
        """
        return (
            not self._stochastic
            and not self.noise
            and self._cache.mutable
            and not (any(Classifiers["stochastic"](p) for p in self.players))
        )

    def _cached_enough_turns(self, cache_key, turns):
        """
        Returns true iff there are is a entry in self._cache for the given key and
        it's at least turns long.
        """
        if cache_key not in self._cache:
            return False
        return len(self._cache[cache_key]) >= turns

    def simultaneous_play(self, player, coplayer, noise=0):
        """This pits two players against each other."""
        s1, s2 = player.strategy(coplayer), coplayer.strategy(player)
        if noise:
            # Note this uses the Match classes random generator, not either
            # player's random generator. A player shouldn't be able to
            # predict the outcome of this noise flip.
            s1 = self._random.random_flip(s1, noise)
            s2 = self._random.random_flip(s2, noise)
        player.update_history(s1, s2)
        coplayer.update_history(s2, s1)
        return s1, s2

    def play(self):
        """
        The resulting list of actions from a match between two players.

        This method determines whether the actions list can be obtained from
        the deterministic cache and returns it from there if so. If not, it
        calls the play method for player1 and returns the list from there.

        Returns
        -------
        A list of the form:

        e.g. for a 2 turn match between Cooperator and Defector:

            [(C, C), (C, D)]

        i.e. One entry per turn containing a pair of actions.
        """
        if self.prob_end:
            r = self._random.random()
            turns = min(sample_length(self.prob_end, r), self.turns)
        else:
            turns = self.turns
        cache_key = (self.players[0], self.players[1])

        if self._cached_enough_turns(cache_key, turns):
            self.result = self._cache[cache_key][:turns]
            return self.result

        for p in self.players:
            if self.reset:
                p.reset()
            p.set_match_attributes(**self.match_attributes)
            # Generate a random seed for the player, if stochastic
            if Classifiers["stochastic"](p):
                p.set_seed(self._random.random_seed_int())
        result = []
        for _ in range(turns):
            plays = self.simultaneous_play(
                self.players[0], self.players[1], self.noise
            )
            result.append(plays)

        if self._cache_update_required:
            self._cache[cache_key] = result

        self.result = result
        return self.result

    def scores(self):
        """Returns the scores of the previous Match plays."""
        return iu.compute_scores(self.result, self.game)

    def final_score(self):
        """Returns the final score for a Match."""
        return iu.compute_final_score(self.result, self.game)

    def final_score_per_turn(self):
        """Returns the mean score per round for a Match."""
        return iu.compute_final_score_per_turn(self.result, self.game)

    def winner(self):
        """Returns the winner of the Match."""
        winner_index = iu.compute_winner_index(self.result, self.game)
        if winner_index is False:  # No winner
            return False
        if winner_index is None:  # No plays
            return None
        return self.players[winner_index]

    def cooperation(self):
        """Returns the count of cooperations by each player."""
        return iu.compute_cooperations(self.result)

    def normalised_cooperation(self):
        """Returns the count of cooperations by each player per turn."""
        return iu.compute_normalised_cooperation(self.result)

    def state_distribution(self):
        """
        Returns the count of each state for a set of interactions.
        """
        return iu.compute_state_distribution(self.result)

    def normalised_state_distribution(self):
        """
        Returns the normalized count of each state for a set of interactions.
        """
        return iu.compute_normalised_state_distribution(self.result)

    def sparklines(self, c_symbol="█", d_symbol=" "):
        return iu.compute_sparklines(self.result, c_symbol, d_symbol)

    def __len__(self):
        return self.turns


def sample_length(prob_end, random_value):
    """
    Sample length of a game.

    This is using inverse random sample on a probability density function
    <https://en.wikipedia.org/wiki/Probability_density_function> given by:

    f(n) = p_end * (1 - p_end) ^ (n - 1)

    (So the probability of length n is given by f(n))

    Which gives cumulative distribution function
    <https://en.wikipedia.org/wiki/Cumulative_distribution_function>:

    F(n) = 1 - (1 - p_end) ^ n

    (So the probability of length less than or equal to n is given by F(n))

    Which gives for given x = F(n) (ie the random sample) gives n:

    n = ceil((ln(1-x)/ln(1-p_end)))

    This approach of sampling from a distribution is called inverse
    transform sampling
    <https://en.wikipedia.org/wiki/Inverse_transform_sampling>.

    Note that this corresponds to sampling at the end of every turn whether
    or not the Match ends.
    """
    if prob_end == 0:
        return float("inf")
    if prob_end == 1:
        return 1
    return int(ceil(log(1 - random_value) / log(1 - prob_end)))
