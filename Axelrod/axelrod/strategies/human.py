from axelrod import Player
from axelrod.action import Action
import asyncio
from typing import Callable, Optional, Union, List

C, D = Action.C, Action.D


class Human(Player):
    """A human-controlled strategy that requests an explicit decision for each
    round from *standard input* (or any input stream redirected to the
    process).

    At every call to :meth:`strategy`, the player prints a prompt and waits
    until it receives either ``C`` (cooperate) or ``D`` (defect).  Input is
    case-insensitive and leading/trailing whitespace is ignored.  Any other
    entry is considered invalid and the player will reprompt until valid
    input is provided.

    Parameters
    ----------
    input_source : Optional[Union[Callable, List[str]]]
        Optional external input source. Can be:
        - A callable function that takes (round_no, opponent_action) and returns 'C' or 'D'
        - A list of pre-defined moves ['C', 'D', 'C', ...]
        - None (default) for standard input

    Notes
    -----
    1. The function **blocks** while waiting for input.  If you include this
       strategy in automated tournaments, ensure that an appropriate input
       source (pipe, file, or manual interaction) is available, otherwise the
       program will hang.
    2. If an :class:`EOFError` is encountered (for example when the input
       stream closes unexpectedly), the player defaults to *cooperate* so the
       match can continue instead of crashing.
    """

    name = "Human"
    classifier = {
        "memory_depth": float("inf"),  # The human can remember arbitrarily long histories.
        "stochastic": False,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, input_source: Optional[Union[Callable, List[str]]] = None):
        super().__init__()
        self.input_source = input_source
        self._move_index = 0  # For list-based input

    async def strategy(self, opponent: Player) -> Action:  # type: ignore[override]
        """Return the action chosen by the external (human) player."""
        round_no = len(self.history) + 1
        last_opponent_action = (
            opponent.history[-1] if opponent.history else "None"
        )
        
        # Use external input source if provided
        if self.input_source is not None:
            return await self._get_external_input_async(round_no, last_opponent_action)
        
        # Default to standard input (keep synchronous for compatibility)
        return self._get_stdin_input(round_no, last_opponent_action)

    async def _get_external_input_async(self, round_no: int, last_opponent_action) -> Action:
        """Get input from external source asynchronously."""
        if callable(self.input_source):
            try:
                if asyncio.iscoroutinefunction(self.input_source):
                    # Properly await async functions
                    result = await self.input_source(round_no, last_opponent_action)
                else:
                    # Handle sync functions
                    result = self.input_source(round_no, last_opponent_action)
                
                # Process result same as before...
                if isinstance(result, dict) and 'action' in result:
                    move = str(result['action']).strip().upper()
                else:
                    move = str(result).strip().upper()
                    
                if move == "C":
                    return C
                elif move == "D":
                    return D
                else:
                    print(f"External source returned invalid move: {move}, defaulting to C")
                    return C
                    
            except Exception as e:
                print(f"Error calling external input source: {e}, defaulting to C")
                return C
                
        elif isinstance(self.input_source, list):
            # List-based input
            if self._move_index < len(self.input_source):
                move = str(self.input_source[self._move_index]).strip().upper()
                self._move_index += 1
                if move == "C":
                    return C
                elif move == "D":
                    return D
                else:
                    print(f"Invalid move in list: {move}, defaulting to C")
                    return C
            else:
                print("Exhausted pre-defined moves, defaulting to C")
                return C
        
        # Fallback
        return C

    def _get_stdin_input(self, round_no: int, last_opponent_action) -> Action:
        """Get input from standard input."""
        prompt = (
            f"Currently round {round_no}. In the last round, the opponent played: {last_opponent_action}. "
            "Enter your move ([C]ooperate / [D]efect): "
        )

        while True:
            try:
                user_input = input(prompt).strip().upper()
            except EOFError:
                # If no further input is available, default to cooperate.
                return C

            if user_input == "C":
                return C
            if user_input == "D":
                return D

            print("Invalid input – please type 'C' or 'D'.")


class HumanAsync(Player):
    """Fully async version of Human player for integration with async game loops."""
    
    name = "Human Async"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": False,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }
    
    def __init__(self, async_input_func: Callable):
        super().__init__()
        self.async_input_func = async_input_func
    
    async def strategy(self, opponent: Player) -> Action:
        """Async strategy that awaits the input function."""
        round_no = len(self.history) + 1
        last_opponent_action = (
            opponent.history[-1] if opponent.history else "None"
        )
        
        try:
            result = await self.async_input_func(round_no, last_opponent_action)
            
            # Extract action from your agent function's response
            if isinstance(result, dict) and 'action' in result:
                move = str(result['action']).strip().upper()
            else:
                move = str(result).strip().upper()
                
            return C if move == "C" else D if move == "D" else C
            
        except Exception as e:
            print(f"Error in async strategy: {e}, defaulting to C")
            return C


class HumanPreset(Human):
    """Variant of Human with pre-defined moves."""
    
    name = "Human Preset"
    
    def __init__(self, moves: List[str]):
        super().__init__(input_source=moves)
