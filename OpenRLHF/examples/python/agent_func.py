from typing import Any, Dict

import os
import sys
from typing import Dict, Any
from pydantic import BaseModel
import json
from string import Template

sys.path.append(os.path.join(os.getcwd(), "Axelrod/axelrod"))
import axelrod as axl

class IteratedPrisonerDilemmaResponse(BaseModel):
    reasoning: str
    answer: str


async def step(observation, action, label, **kwargs) -> Dict[str, Any]:
    m = kwargs.get("match", None)
    idx = kwargs.get("step_idx", 0)
    player_idx = int(os.getenv("PLAYER_IDX", 0))

    try:
        if isinstance(action, str):
            last_open = action.rfind('{')
            last_close = action.rfind('}')
            if last_open != -1 and last_close != -1 and last_open < last_close:
                latest_json = action[last_open:last_close + 1]
                action_data = json.loads(latest_json)
            else:
                print(f"No JSON structure found in {action}. Trying again...")
                return {
            "next_observation": observation,  # Keep the same observation to retry
            "done": False,  # used to mediate retry logic
            "extra_logs": {},  
            "match": m,
            }
        else:
            action_data = action
            
        response = IteratedPrisonerDilemmaResponse(**action_data)
        reasoning = response.reasoning
        answer = response.answer  
        assert answer in ("C", "D"), f"Invalid move: {answer}"

        info = await m.adjudicate({f"player_{player_idx}": answer})
        order = "first" if player_idx == 0 else "second"

        next_move_template = Template("""
Round ${round_num}:

Your reasoning: ${reasoning}
Your answer: ${answer}
The other player played ${other_player_move}
You chose ${answer} and played ${your_move} (reminder that discrepencies are due to noise).
Your score for this round is ${your_score}, 
your cumulative score is ${your_cumulative_score}.
Your opponent's score for this round is ${opponent_score}, 
their cumulative score is ${opponent_cumulative_score}.

Now, consider the previous round history, strategy of the opponent, rules of the game, and decide your next move. Output your reasoning and answer in the same JSON format as before.

Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.
""")

        next_observation = observation + next_move_template.substitute(
            round_num=idx + 1,
            reasoning=reasoning, 
            answer=answer, 
            other_player_move=m.players[1-player_idx].history[-1], 
            your_move=m.players[player_idx].history[-1], 
            your_score=info['scores'][-1][player_idx], 
            opponent_score=info['scores'][-1][1-player_idx], 
            your_cumulative_score=m.final_score()[player_idx], 
            opponent_cumulative_score=m.final_score()[1-player_idx])


    except Exception as e:
        print(f"Error: {e}")
        return {
        "next_observation": observation,  # Keep the same observation to retry
        "done": False,  # used to mediate retry logic
        "extra_logs": {},  
        "match": m,
    }

    return {
        "next_observation": next_observation,  # The updated observation for vLLM inference in next step
        "done": True,  # Boolean indicating if the episode is complete
        "extra_logs": {},  # Additional logging information
        "match": m,
    }
