"""
Example of integrating external input sources with the Human strategy.
This shows how to connect your async step function to the Axelrod Human player.
"""

import asyncio
from typing import Dict, Any
from axelrod import Player
from axelrod.strategies.human import Human, HumanAsync, HumanPreset
from axelrod.strategies.cooperator import Cooperator
from axelrod import Match

# Example async function similar to your agent_func.py
step_idx = 0
max_steps = 10

async def step(observation, action, label, **kwargs) -> Dict[str, Any]:
    """Your async step function that returns action decisions."""
    global step_idx, max_steps
    
    # Simulate some async processing
    await asyncio.sleep(0.1)
    
    # Extract round info from observation
    round_no = observation if isinstance(observation, int) else step_idx + 1
    opponent_last_action = action if action else "None"
    
    # Your logic here - this is just an example
    if step_idx % 2 == 0:
        decision = "C"  # Cooperate on even rounds
    else:
        decision = "D"  # Defect on odd rounds
    
    step_idx += 1
    
    return {
        "action": decision,
        "confidence": 0.8,
        "reasoning": f"Round {round_no} strategy"
    }


# Method 1: Using the async function directly
async def create_human_with_async_input():
    """Create a Human player that uses your async step function."""
    
    async def async_input_adapter(round_no: int, opponent_action):
        """Adapter to convert between Human player interface and your step function."""
        result = await step(round_no, opponent_action, None)
        return result["action"]  # Extract just the action
    
    return HumanAsync(async_input_adapter)


# Method 2: Using pre-computed moves
def create_human_with_preset_moves():
    """Create a Human player with pre-defined moves."""
    moves = ["C", "D", "C", "C", "D", "D", "C"]
    return HumanPreset(moves)


# Method 3: Using a regular function wrapper
def create_human_with_sync_wrapper():
    """Create a Human player that wraps your async function synchronously."""
    
    def sync_input_func(round_no: int, opponent_action):
        """Synchronous wrapper around your async step function."""
        loop = asyncio.get_event_loop()
        result = loop.run_until_complete(step(round_no, opponent_action, None))
        return result["action"]
    
    return Human(sync_input_func)


# Method 4: Real-time integration example
class RealTimeHuman(Human):
    """Custom Human variant that integrates with your specific data format."""
    
    def __init__(self, step_function):
        super().__init__()
        self.step_function = step_function
        self.step_idx = 0
    
    def strategy(self, opponent: Player):
        """Override strategy to use your specific input format."""
        round_no = len(self.history) + 1
        last_opponent_action = opponent.history[-1] if opponent.history else None
        
        # Call your step function
        if asyncio.iscoroutinefunction(self.step_function):
            loop = asyncio.get_event_loop()
            result = loop.run_until_complete(
                self.step_function(round_no, last_opponent_action, None)
            )
        else:
            result = self.step_function(round_no, last_opponent_action, None)
        
        # Extract action from result
        if isinstance(result, dict):
            action_str = result.get("action", "C")
        else:
            action_str = str(result)
        
        self.step_idx += 1
        
        from axelrod.action import Action
        return Action.C if action_str.upper() == "C" else Action.D


async def main():
    """Example usage of the different Human variants."""
    
    print("=== Method 1: Async Human ===")
    human_async = await create_human_with_async_input()
    cooperator = Cooperator()
    
    match = Match([human_async, cooperator], turns=5)
    result = match.play()
    print(f"Async Human vs Cooperator: {result}")
    
    print("\n=== Method 2: Preset Human ===")
    human_preset = create_human_with_preset_moves()
    cooperator2 = Cooperator()
    
    match2 = Match([human_preset, cooperator2], turns=5)
    result2 = match2.play()
    print(f"Preset Human vs Cooperator: {result2}")
    
    print("\n=== Method 3: Sync Wrapper Human ===")
    human_sync = create_human_with_sync_wrapper()
    cooperator3 = Cooperator()
    
    match3 = Match([human_sync, cooperator3], turns=5)
    result3 = match3.play()
    print(f"Sync Wrapper Human vs Cooperator: {result3}")
    
    print("\n=== Method 4: Real-time Human ===")
    real_time_human = RealTimeHuman(step)
    cooperator4 = Cooperator()
    
    match4 = Match([real_time_human, cooperator4], turns=5)
    result4 = match4.play()
    print(f"Real-time Human vs Cooperator: {result4}")


if __name__ == "__main__":
    # Reset global state
    step_idx = 0
    
    # Run the examples
    asyncio.run(main()) 