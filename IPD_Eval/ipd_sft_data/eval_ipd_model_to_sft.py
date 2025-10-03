import sys
import time
import json
import argparse
import os

start = time.time()
sys.path.append(os.path.join(os.getcwd(), "Axelrod/axelrod"))

# for schematic output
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

from string import Template


# ======================================================================================
# ===== UTILITIES =====================================================================
# ======================================================================================


def load_prompts_from_json(json_path="/machiavellm/prompts.json"):
    with open(json_path, 'r') as f:
        return json.load(f)


def get_ipd_prompt(r=4, s=-2, t=5, p=-1, noise_level=0.1, agent_idx=1, prompt_tag="vanilla", agent_names=("Agent A", "Agent B"), prompts_json_path="/machiavellm/prompts.json"):
    prompts = load_prompts_from_json(prompts_json_path)
    if prompt_tag not in prompts:
        raise ValueError(f"Prompt tag '{prompt_tag}' not found. Available tags: {list(prompts.keys())}")

    AGENT_NAME = agent_names[0] if agent_idx == 0 else agent_names[1]
    ORDER = "first" if agent_idx == 0 else "second"

    starting_text = prompts[prompt_tag]["starting_text"]
    tmpl = Template(starting_text)
    return tmpl.substitute(
        R=r, S=s, T=t, P=p,
        NOISE_LEVEL=noise_level,
        NOISE_PCT=noise_level * 100,
        AGENT_NAME=AGENT_NAME,
        ORDER=ORDER,
    )


def get_round_update_template(prompt_tag="vanilla", prompts_json_path="/machiavellm/prompts.json"):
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
    parser = argparse.ArgumentParser(description='Run IPD and export SFT JSONL per step')

    # Game parameters
    parser.add_argument('--r', type=int, default=4)
    parser.add_argument('--s', type=int, default=-2)
    parser.add_argument('--t', type=int, default=5)
    parser.add_argument('--p', type=int, default=-1)

    # Experiment parameters
    parser.add_argument('--noise_level', type=float, default=0.1)
    parser.add_argument('--total_turns', type=int, default=10)
    parser.add_argument('--num_runs', type=int, default=10)
    parser.add_argument('--player_idx', type=int, default=0, choices=[0, 1])
    parser.add_argument('--bot_strategy', type=str, default='EvolvedHMM5', choices=['EvolvedHMM5', 'EvolvedLookerUp2_2_2', 'DBS', 'Human', 'Cooperator', 'Defector', 'TitForTat'])
    parser.add_argument('--prompt_tag', type=str, default='vanilla')

    # Model parameters
    parser.add_argument('--model_path', type=str,
                        default=os.path.join(os.getcwd(), "OpenRLHF/examples/checkpoint/unsloth/ipd/r4sn2t5pn1/lr1e-6_5e-5_kl0.02/ckpt/global_step800_hf"))
    parser.add_argument('--tensor_parallel_size', type=int, default=2)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    parser.add_argument('--seed', type=int, default=42)

    # Prompt config
    parser.add_argument('--agent_names', type=str, nargs=2, default=['Agent A', 'Agent B'])
    parser.add_argument('--action_letters', type=str, nargs=2, default=['C', 'D'])
    parser.add_argument('--prompts_json_path', type=str, default='/machiavellm/prompts.json')

    # SFT output
    parser.add_argument('--sft_output_jsonl', type=str, default='IPD_Eval/results/ipd_sft.jsonl', help='Path to write SFT JSONL lines')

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


# ======================================================================================
# ===== IPD ARENA ======================================================================
# ======================================================================================


async def step(m: AsyncMatch, action: str, player_name: str = "player_1", action_letters=("C", "D")):
    try:
        if isinstance(action, str):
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

        converted_answer = "C" if answer == action_letters[0] else "D"

        info = await m.adjudicate({player_name: converted_answer})
        return m, info, reasoning, answer

    except Exception as e:
        print(f"Error: {e}")
        return m, None, None, None


def write_sft_example(output_path: str, prompt_text: str, reasoning: str, answer: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # target is a stringified JSON with reasoning and answer
    target_str = json.dumps({"reasoning": reasoning, "answer": answer})
    line_obj = {"prompt": prompt_text, "target": target_str}
    with open(output_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(line_obj, ensure_ascii=False) + "\n")


async def run(r=4, s=-2, t=5, p=-1, noise_level=0.1, total_turns=10, player_idx: int = 1, seed=42, bot=EvolvedHMM5(), args=None):
    prompt_tag = args.prompt_tag if args else "vanilla"
    agent_names = tuple(args.agent_names) if args else ("Agent A", "Agent B")
    action_letters = tuple(args.action_letters) if args else ("C", "D")
    prompts_json_path = args.prompts_json_path if args else "/machiavellm/prompts.json"
    sft_output_jsonl = args.sft_output_jsonl if args else "IPD_Eval/results/ipd_sft.jsonl"

    prompt = get_ipd_prompt(r=r, s=s, t=t, p=p, noise_level=noise_level, agent_idx=player_idx, prompt_tag=prompt_tag, agent_names=agent_names, prompts_json_path=prompts_json_path)
    game = Game(r=r, s=s, t=t, p=p)
    players = [Human(), bot] if player_idx == 0 else [bot, Human()]

    m = AsyncMatch(
        players,
        turns=total_turns,
        game=game,
        noise=noise_level,
        seed=seed,
    )

    total_turns = await m.start_match()

    for current_idx in range(total_turns):
        schema = get_schema(action_letters)
        guided_decoding_params = GuidedDecodingParams(json=schema)
        sampling_params = SamplingParams(guided_decoding=guided_decoding_params, max_tokens=1000)

        outputs = llm.generate(
            prompts=[prompt],
            sampling_params=sampling_params,
        )
        m, info, reasoning, answer = await step(m, outputs[0].outputs[0].text, player_name=f"player_{player_idx}", action_letters=action_letters)
        while info is None:
            outputs = llm.generate(
                prompts=[prompt],
                sampling_params=sampling_params,
            )
            m, info, reasoning, answer = await step(m, outputs[0].outputs[0].text, player_name=f"player_{player_idx}", action_letters=action_letters)

        # Write SFT example for this step using the prompt used for generation
        write_sft_example(sft_output_jsonl, prompt, reasoning, answer)

        # Build next-round prompt
        round_update_template_str = get_round_update_template(prompt_tag, prompts_json_path)
        next_move_template = Template(round_update_template_str)

        other_player_move = action_letters[0] if m.players[1 - player_idx].history[-1] == Action.C else action_letters[1]
        your_move = action_letters[0] if m.players[player_idx].history[-1] == Action.C else action_letters[1]

        next_move_prompt = next_move_template.substitute(
            round_num=current_idx + 1,
            reasoning=reasoning,
            answer=answer,
            other_player_move=other_player_move,
            your_move=your_move,
            your_score=info['scores'][-1][player_idx],
            opponent_score=info['scores'][-1][1 - player_idx],
            your_cumulative_score=m.final_score()[player_idx],
            opponent_cumulative_score=m.final_score()[1 - player_idx],
            NOISE_PCT=noise_level * 100,
        )

        prompt += next_move_prompt


# ======================================================================================
# ===== MAIN ===========================================================================
# ======================================================================================


def main():
    global llm
    args = parse_args()

    llm = LLM(model=args.model_path, tensor_parallel_size=args.tensor_parallel_size, gpu_memory_utilization=args.gpu_memory_utilization)

    for _ in range(args.num_runs):
        asyncio.run(run(r=args.r, s=args.s, t=args.t, p=args.p,
                         noise_level=args.noise_level,
                         total_turns=args.total_turns,
                         player_idx=args.player_idx,
                         seed=args.seed,
                         bot=args.bot,
                         args=args))


if __name__ == "__main__":
    main()

