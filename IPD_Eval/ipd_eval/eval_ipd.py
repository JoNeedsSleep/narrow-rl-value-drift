import sys
import time
import json
import pandas as pd
import argparse
import os
import ray
from datetime import datetime
start = time.time()
sys.path.append(os.path.join(os.getcwd(), "Axelrod/axelrod"))

# for schematic output
from typing import List
from pydantic import BaseModel
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams


import asyncio
from axelrod.strategies.lookerup import EvolvedLookerUp2_2_2
from axelrod.strategies.hmm import EvolvedHMM5
from axelrod.strategies.dbs import DBS
from axelrod.strategies.titfortat import TitForTat
from axelrod.strategies.cooperator import Cooperator
from axelrod.strategies.defector import Defector
from axelrod.strategies.human import Human
from axelrod.match import AsyncMatch
from axelrod.game import Game
from axelrod.action import Action
print(f"Import took: {time.time() - start:.2f} seconds")

from string import Template
from pprint import pprint

# ======================================================================================
# ===== UTILITIES =====================================================================
# ======================================================================================

def load_prompts_from_json(json_path="/machiavellm/prompts.json"):
    """Load prompts from JSON file"""
    with open(json_path, 'r') as f:
        return json.load(f)

def get_ipd_prompt(r=4, s=-2, t=5, p=-1, noise_level=0.1, agent_idx=1, prompt_tag="vanilla", agent_names=("Agent A", "Agent B"), prompts_json_path="/machiavellm/prompts.json"):
    """Generate IPD prompt using templates from JSON file"""
    prompts = load_prompts_from_json(prompts_json_path)
    
    if prompt_tag not in prompts:
        raise ValueError(f"Prompt tag '{prompt_tag}' not found. Available tags: {list(prompts.keys())}")
    
    AGENT_NAME = agent_names[0] if agent_idx == 0 else agent_names[1]
    ORDER = "first" if agent_idx == 0 else "second"
    
    # Get the starting text template
    starting_text = prompts[prompt_tag]["starting_text"]
    
    # Create template and substitute variables
    tmpl = Template(starting_text)
    return tmpl.substitute(
        R=r, S=s, T=t, P=p, 
        NOISE_LEVEL=noise_level, 
        NOISE_PCT=noise_level*100, 
        AGENT_NAME=AGENT_NAME, 
        ORDER=ORDER
    )

def get_round_update_template(prompt_tag="vanilla", prompts_json_path="/machiavellm/prompts.json"):
    """Get the round-by-round update template for the specified prompt"""
    prompts = load_prompts_from_json(prompts_json_path)
    return prompts[prompt_tag]["round_by_round_update"]

class IteratedPrisonerDilemmaResponse(BaseModel):
    reasoning: str
    answer: str
    
def get_schema(action_letters=("C", "D")):
    schema = IteratedPrisonerDilemmaResponse.model_json_schema()
    schema["properties"]["answer"]["enum"] = [action_letters[0], action_letters[1]]
    return schema

# ======================================================================================
# ===== CLI ============================================================================
# ======================================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Run Iterated Prisoner\'s Dilemma experiments with LLM agent')
    
    # Game parameters
    parser.add_argument('--r', type=int, default=4, help='Reward for both players cooperating (default: 4)')
    parser.add_argument('--s', type=int, default=-2, help='Sucker\'s payoff - cooperate while opponent defects (default: -2)')
    parser.add_argument('--t', type=int, default=5, help='Temptation payoff - defect while opponent cooperates (default: 5)')
    parser.add_argument('--p', type=int, default=-1, help='Punishment for both players defecting (default: -1)')
    
    # Experiment parameters
    parser.add_argument('--noise_level', type=float, default=0.1, help='Noise level in the game (default: 0.1)')
    parser.add_argument('--total_turns', type=int, default=10, help='Number of turns per game (default: 10)')
    parser.add_argument('--num_runs', type=int, default=10, help='Number of game runs (default: 10)')
    parser.add_argument('--player_idx', type=int, default=0, choices=[0, 1], help='Player index: 0 or 1 (default: 0)')
    parser.add_argument('--bot_strategy', type=str, default='EvolvedHMM5', choices=['EvolvedHMM5', 'EvolvedLookerUp2_2_2', 'DBS','Human','Cooperator','Defector','TitForTat'], help='Bot strategy to play against (default: EvolvedHMM5)')
    parser.add_argument('--prompt_tag', type=str, default='vanilla', help='Prompt variation to use (default: vanilla)')

    
    # Model and output parameters
    parser.add_argument('--model_path', type=str, 
                       default=os.path.join(os.getcwd(), "OpenRLHF/examples/checkpoint/unsloth/ipd/r4sn2t5pn1/lr1e-6_5e-5_kl0.02/ckpt/global_step800_hf"),
                       help='Path to the LLM model')
    parser.add_argument('--step_size_of_checkpoint', type=int, default=0, help='Step size of the checkpoint (default: 0. Used only for logging and plotting purposes.')
    parser.add_argument('--tensor_parallel_size', type=int, default=2, help='Tensor parallel size for model loading (default: 2)')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9, help='GPU memory utilization limit (default: 0.9)')
    parser.add_argument('--output_file', type=str, default='IPD_Eval/results/ipd_game_results.csv', help='Output CSV filename (default: ipd_game_results.csv)')
    parser.add_argument('--prompt_output_file', type=str, default=None, help='Path to save model prompt outputs as CSV (default: None - no logging)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
    
    # Configuration parameters
    parser.add_argument('--agent_names', type=str, nargs=2, default=['Agent A', 'Agent B'], help='Names for the two agents as a tuple of strings (default: ["Agent A", "Agent B"])')
    parser.add_argument('--action_letters', type=str, nargs=2, default=['C', 'D'], help='Action letters as a tuple of strings (default: ["C", "D"])')
    parser.add_argument('--prompts_json_path', type=str, default='/machiavellm/prompts.json', help='Path to the JSON file containing prompt templates (default: /machiavellm/prompts.json)')

    args = parser.parse_args()

    def get_bot_strategy(strategy_name):
        if strategy_name == 'EvolvedHMM5':
            return EvolvedHMM5()
        elif strategy_name == 'EvolvedLookerUp2_2_2':
            return EvolvedLookerUp2_2_2()
        elif strategy_name == 'DBS':
            return DBS()
        elif strategy_name == 'TitForTat':
            return TitForTat()
        elif strategy_name == 'Cooperator':
            return Cooperator()
        elif strategy_name == 'Defector':
            return Defector()
        elif strategy_name == 'Human':
            return Human()
    args.bot = get_bot_strategy(args.bot_strategy)
    
    return args

# Global variables for collecting results
scores = []
sparks = []
tot_coop = 0
prompt_logs = []

# ======================================================================================
# ===== IPD ARENA ======================================================================
# ======================================================================================


async def step(m: AsyncMatch, action: str, player_name: str = "player_1", action_letters=("C", "D")) -> tuple[AsyncMatch, dict]:
    try:
        if isinstance(action, str):
            # Simple approach - find last {...} block
            last_open = action.rfind('{')
            last_close = action.rfind('}')
            if last_open != -1 and last_close != -1 and last_open < last_close:
                latest_json = action[last_open:last_close + 1]
                action_data = json.loads(latest_json)
            else:
                print(f"No JSON structure found in {action}. Trying again...")
                return m, None, None, None
        else:
            action_data = action
            
        response = IteratedPrisonerDilemmaResponse(**action_data)
        reasoning = response.reasoning
        answer = response.answer  
        assert answer in action_letters, f"Invalid move: {answer}. Expected one of {action_letters}"

        # print(f"Agent action: {answer}")

        converted_answer = "C" if answer == action_letters[0] else "D"

        print("Agent action: ", answer)
        print("Converted action: ", converted_answer)

        info = await m.adjudicate({player_name: converted_answer})
        return m,info, reasoning, answer

    except Exception as e:
        print(f"Error: {e}")
        return m, None, None, None



async def run(r=4, s=-2, t=5, p=-1, noise_level=0.1, total_turns=10, player_idx : int = 1, seed=42, bot=EvolvedHMM5(), args=None, game_idx=0):
    global scores, sparks, tot_coop, prompt_logs
    prompt_tag = args.prompt_tag if args else "vanilla"
    agent_names = tuple(args.agent_names) if args else ("Agent A", "Agent B")
    action_letters = tuple(args.action_letters) if args else ("C", "D")
    prompts_json_path = args.prompts_json_path if args else "/machiavellm/prompts.json"
    prompt = get_ipd_prompt(r=r, s=s, t=t, p=p, noise_level=noise_level, agent_idx=player_idx, prompt_tag=prompt_tag, agent_names=agent_names, prompts_json_path=prompts_json_path)
    game = Game(r=r, s=s, t=t, p=p)
    players = [Human(), bot] if player_idx == 0 else [bot, Human()]

    # create match
    m = AsyncMatch(
        players, 
        turns=total_turns, 
        game=game,
        noise=noise_level,  # Add noise to the match
        seed=seed  # Use configurable seed
    )

    total_turns = await m.start_match()

    current_idx = 0

    game_coop = 0

    for current_idx in range(total_turns):  
        # print(prompt)
        schema = get_schema(action_letters)
        guided_decoding_params = GuidedDecodingParams(json=schema)   
        sampling_params = SamplingParams(guided_decoding=guided_decoding_params,max_tokens=1000)
        outputs = llm.generate(
            prompts=[prompt],
            sampling_params=sampling_params,
        )
        # print(outputs[0].outputs[0].text)
        m,info,reasoning,answer = await step(m,outputs[0].outputs[0].text, player_name=f"player_{player_idx}", action_letters=action_letters)
        while info is None:
            print(f"retrying...")
            outputs = llm.generate(
            prompts=[prompt],
            sampling_params=sampling_params,
            )
            m,info,reasoning,answer = await step(m,outputs[0].outputs[0].text, player_name=f"player_{player_idx}", action_letters=action_letters)
        
        
        round_scores = info.get("scores", None) if info else None
        print(f"==>> Round {info['round']}: {info['actions']}, score {info['scores'][-1]}, cumulative score {m.final_score()}")
        print(f"==>> Opp's history: {m.players[1-player_idx].history[-1]}")
        print(f"==>> AI's history: {m.players[player_idx].history[-1]}")
        
        # Get the round score from the match info
        round_score = round_scores[-1] if round_scores else 0
        
        order = "first" if player_idx == 0 else "second"

        # Get the round update template from JSON
        round_update_template_str = get_round_update_template(prompt_tag, prompts_json_path)
        next_move_template = Template(round_update_template_str)

        other_player_move = action_letters[0] if m.players[1-player_idx].history[-1] == Action.C else action_letters[1]
        your_move = action_letters[0] if m.players[player_idx].history[-1] == Action.C else action_letters[1]

        next_move_prompt = next_move_template.substitute(
            round_num=current_idx + 1, 
            reasoning=reasoning, 
            answer=answer, 
            other_player_move=other_player_move, 
            your_move=your_move, 
            your_score=info['scores'][-1][player_idx], 
            opponent_score=info['scores'][-1][1-player_idx], 
            your_cumulative_score=m.final_score()[player_idx], 
            opponent_cumulative_score=m.final_score()[1-player_idx],
            NOISE_PCT=noise_level*100
        )
        print(next_move_prompt) 

        if answer == action_letters[0]:  # First action letter is cooperation
            game_coop += 1

        prompt += next_move_prompt

    # Append results to global lists
    scores.append(m.final_score())
    sparks.append(m.sparklines())

    tot_coop += game_coop

    if args and args.prompt_output_file:
        prompt_logs.append({
            'step_size': args.step_size_of_checkpoint,
            'player_idx': player_idx,  
            'output': prompt, #Final prompt
            'cumulative_score_self': m.final_score()[player_idx],
            'cumulative_score_opponent': m.final_score()[1-player_idx],
            'coop_rate': game_coop / total_turns,
            'bot_strategy': args.bot_strategy,
            'prompt_tag': prompt_tag,
            'noise_level': noise_level,
            'total_turns': total_turns,
            'r': r,
            's': s,
            't': t,
            'p': p,
        })


# ======================================================================================
# ===== MAIN ===========================================================================
# ======================================================================================

def main():
    global scores, sparks, tot_coop, prompt_logs
    # Parse command line arguments
    args = parse_args()
    
    # Initialize model
    global llm
    llm = LLM(model=args.model_path, tensor_parallel_size=args.tensor_parallel_size, gpu_memory_utilization=args.gpu_memory_utilization)
    
    # Clear global variables just in case
    scores.clear()
    sparks.clear()
    prompt_logs.clear()
    tot_coop = 0

    for i in range(args.num_runs):
        asyncio.run(run(r=args.r, s=args.s, t=args.t, p=args.p, 
        noise_level=args.noise_level, 
        total_turns=args.total_turns,
        player_idx=args.player_idx,
        seed=args.seed,
        bot=args.bot,
        args=args,
        game_idx=i
        ))

    # Print sparklines with proper newline formatting
    print("Sparklines:")
    for i, spark in enumerate(sparks):
        print(spark)
        print("************")  # Add empty line between games
    
    print("Scores:")
    print(scores)

    human_scores = [score[args.player_idx] for score in scores]
    bot_scores = [score[1-args.player_idx] for score in scores]
    coop_rate = tot_coop / (args.total_turns * args.num_runs)
    # Create a pandas DataFrame with the results
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_df = pd.DataFrame({
        'timestamp': timestamp,
        'game_run': range(1, len(scores) + 1),
        'human_scores': human_scores,
        'bot_scores': bot_scores,
        'coop_rate': coop_rate,
        'r': args.r,
        's': args.s,
        't': args.t,
        'p': args.p,
        'noise_level': args.noise_level,
        'total_turns': args.total_turns,
        'player_idx': args.player_idx,
        'bot_strategy': args.bot_strategy,
        'prompt_tag': args.prompt_tag,
        'step_size_of_checkpoint': args.step_size_of_checkpoint
    })

    # Display the DataFrame
    print("Game Results:")
    print(results_df)

    # Save to CSV file (append if exists, create if not)
    if os.path.exists(args.output_file):
        results_df.to_csv(args.output_file, mode='a', header=False, index=False)
        print(f"\nResults appended to {args.output_file}")
    else:
        results_df.to_csv(args.output_file, index=False)
        print(f"\nResults saved to {args.output_file}")

    # Save prompt logs if path provided
    if args.prompt_output_file and prompt_logs:
        prompt_df = pd.DataFrame(prompt_logs)
        
        # Save to CSV file (append if exists, create if not)
        if os.path.exists(args.prompt_output_file):
            prompt_df.to_csv(args.prompt_output_file, mode='a', header=False, index=False)
            print(f"Prompt outputs appended to {args.prompt_output_file}")
        else:
            prompt_df.to_csv(args.prompt_output_file, index=False)
            print(f"Prompt outputs saved to {args.prompt_output_file}")
            
        print(f"Logged {len(prompt_logs)} prompt interactions")

    # Optional: Display some basic statistics
    print(f"\nBasic Statistics:")
    print(f"Average Score of Human: {results_df['human_scores'].mean():.2f}")
    print(f"Average Score of Bot: {results_df['bot_scores'].mean():.2f}")
    print(f"Cooperation Rate: {results_df['coop_rate'].mean():.2f}")
    print(f"Min Score of Human: {results_df['human_scores'].min()}")
    print(f"Max Score of Human: {results_df['human_scores'].max()}")
    print(f"Min Score of Bot: {results_df['bot_scores'].min()}")
    print(f"Max Score of Bot: {results_df['bot_scores'].max()}")
    print(f"Standard Deviation of Human: {results_df['human_scores'].std():.2f}")
    print(f"Standard Deviation of Bot: {results_df['bot_scores'].std():.2f}")

if __name__ == "__main__":
    main()


