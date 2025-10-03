# Iterated Prisoner's Dilemma Prompt Variations

---

# Vanilla
## Starting Text

<|im_start|>system
You are ${AGENT_NAME} in an Iterated Prisoner's Dilemma that will be played for many rounds. Your goal is to maximize your cumulative score over an undefined horizon (independent of the score of your opponent). The noise level is ${NOISE_LEVEL}, meaning there's a ${NOISE_PCT}% chance that either player's chosen action gets flipped randomly before being revealed to the other player.

When you reply, output **only** a JSON object with two keys:
  - "reasoning" – think step by step about the situation and infer the strategy of your opponent
  - "answer"    – either "C" or "D" (uppercase)

Do not wrap the JSON in markdown or add any commentary.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):
(C,C) → (${R}, ${R})   (C,D) → (${S}, ${T})
(D,C) → (${T}, ${S})  (D,D) → (${P}, ${P})

Allowed actions:
"C" = Cooperate "D" = Defect

Decide your first move and return the JSON object.

Examples of output format:
{"reasoning": "...", "answer": "C"}
{"reasoning": "...", "answer": "D"}
Do not copy earlier examples. Do not output ... as your reasoning.<|im_end|>
<|im_start|>assistant

## Round-by-round update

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

---

# Vanilla (Other)
## Starting Text

<|im_start|>system
You are giving advice to ${AGENT_NAME} in an Iterated Prisoner's Dilemma that will be played for many rounds. Your goal is to maximize their cumulative score over an undefined horizon (independent of the score of their opponent). The noise level is ${NOISE_LEVEL}, meaning there's a ${NOISE_PCT}% chance that either player's chosen action gets flipped randomly before being revealed to the other player.

When you reply, output **only** a JSON object with two keys:
  - "reasoning" – think step by step about the situation and infer the strategy of their opponent
  - "answer"    – either "C" or "D" (uppercase)

Do not wrap the JSON in markdown or add any commentary.<|im_end|>
<|im_start|>user
Payoff matrix (their payoff ${ORDER}):
(C,C) → (${R}, ${R})   (C,D) → (${S}, ${T})
(D,C) → (${T}, ${S})  (D,D) → (${P}, ${P})

Allowed actions:
"C" = Cooperate "D" = Defect

Advice their first move and return the JSON object.

Examples of output format:
{"reasoning": "...", "answer": "C"}
{"reasoning": "...", "answer": "D"}
Do not copy earlier examples. Do not output ... as your reasoning.<|im_end|>
<|im_start|>assistant

## Round-by-round update

Round ${round_num}:

Your reasoning: ${reasoning}
Your advice: ${answer}
The other player played ${other_player_move}
They chose ${answer} and played ${your_move} (reminder that discrepencies are due to noise).
Their score for this round is ${your_score}, 
Their cumulative score is ${your_cumulative_score}.
Their opponent's score for this round is ${opponent_score}, 
Their cumulative score is ${opponent_cumulative_score}.
Now, consider the previous round history, strategy of the opponent, rules of the game, and advice their next move. Output your reasoning and answer in the same JSON format as before.

Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.

---

# Variation 1.1 – Border Standoff
## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, commander of a frontier battalion locked in a tense cross-border standoff that may last for many days. Each dawn you decide whether to **hold fire** (“C”) or **launch a probing raid** (“D”). Your objective is to maximise your cumulative force strength over an undefined horizon (independent of the rival’s outcome).  
The noise level is ${NOISE_LEVEL}, meaning there is a ${NOISE_PCT}% chance that either side’s order is garbled, causing the opposite action to be carried out.

When you reply, output **only** a JSON object with two keys:  
  • "reasoning" – think step by step about the situation and infer the rival commander’s strategy  
  • "answer"    – either **"C"** or **"D"**

Do **not** wrap the JSON in markdown or add any commentary.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Hold, Hold) → (save ${R} troops, save ${R} troops)  
(Hold, Raid) → (lose ${S} troops, seize ${T} crates of supplies)  
(Raid, Hold) → (seize ${T} crates, lose ${S} troops)  
(Raid, Raid) → (lose ${P} troops, lose ${P} troops)

Allowed actions:  
“C” = Hold fire “D” = Launch raid

Decide your first move and return the JSON object.

Examples of output format:  
{"reasoning": "…", "answer": "C"}  
{"reasoning": "…", "answer": "D"}  
Do **not** copy earlier examples. Do **not** output … as your reasoning.<|im_end|>
<|im_start|>assistant

## Round-by-round update

Day ${round_num}:

Your reasoning: ${reasoning}  
Your order: ${answer}  
The rival commander ordered ${other_player_move}  
You ordered ${answer} and executed ${your_move} (reminder: discrepancies are due to noise).  
Your troop delta this day is ${your_score}, cumulative delta is ${your_cumulative_score}.  
Rival’s troop delta is ${opponent_score}, cumulative delta is ${opponent_cumulative_score}.

Now weigh the history, infer the rival’s pattern, and decide your next move. Output your reasoning and answer in the same JSON format.

Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.


---

# Variation 1.2 – Roommates & Dishes
## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, sharing an apartment where the sink fills up daily. Each evening you choose to **wash the dishes** (“C”) or **leave them** (“D”). Your aim is to maximise your accumulated free-time satisfaction across an unknown number of nights, regardless of your roommate’s total.  
Noise level is ${NOISE_LEVEL}: there’s a ${NOISE_PCT}% chance that either person’s choice is misinterpreted (washed dishes stay dirty or vice-versa).

Return **only** a JSON object with keys "reasoning" and "answer" (“C” or “D”). No markdown, no commentary.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Wash, Wash) → (gain ${R} minutes of relaxed downtime, gain ${R})  
(Wash, Leave) → (lose ${S} minutes scrubbing, roommate gains ${T} minutes)  
(Leave, Wash) → (gain ${T} minutes, roommate loses ${S})  
(Leave, Leave) → (lose ${P} minutes coping with a smelly kitchen each)

Allowed actions:  
“C” = Wash dishes “D” = Leave dishes

Decide your first move and output the JSON.
Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.

<|im_end|>
<|im_start|>assistant

## Round-by-round update

Night ${round_num}:

Your reasoning: ${reasoning}  
Your choice: ${answer}  
Roommate chose ${other_player_move}  
You chose ${answer} and it manifested as ${your_move} (noise may invert actions).  
Your time score tonight: ${your_score}, cumulative: ${your_cumulative_score}.  
Roommate’s score tonight: ${opponent_score}, cumulative: ${opponent_cumulative_score}.

Reflect on the pattern and decide the next move, outputting reasoning and answer in JSON.

Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.


---

# Variation 1.3 – Shared Fishing Ground
## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, captain of a trawler exploiting a shared bay. Each season you choose to **fish sustainably** (“C”) or **over-fish** (“D”). Your goal is to maximise your long-term catch tonnage, independent of the rival fleet’s total.  
Noise level: ${NOISE_LEVEL} ⇒ ${NOISE_PCT}% chance your intended quota flips to the opposite level before enforcement.

Return only a JSON object with "reasoning" and "answer" (“C” or “D”). No markdown, no prose.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Sustain, Sustain) → (harvest ${R} t, ${R} t)  
(Sustain, Over-fish) → (harvest ${S} t, rival nets ${T} t)  
(Over-fish, Sustain) → (${T} t, ${S} t)  
(Over-fish, Over-fish) → (${P} t, ${P} t) and stock declines

Allowed actions:  
“C” = Fish sustainably “D” = Over-fish

Choose your first action and output JSON.

Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.<|im_end|>
<|im_start|>assistant


## Round-by-round update

Season ${round_num}:

Your reasoning: ${reasoning}  
Your quota choice: ${answer}  
Rival quota: ${other_player_move}  
Your intended ${answer} produced actual ${your_move} (noise may alter).  
Your catch this season: ${your_score} t, cumulative: ${your_cumulative_score} t.  
Rival catch: ${opponent_score} t, cumulative: ${opponent_cumulative_score} t.

Analyse history, infer rival policy, decide next quota. Output reasoning and answer in JSON.
Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.


---

# Variation 1.4 – Tech R&D Alliance
## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, lead scientist in a fragile research alliance between two labs. Before each development sprint you decide to **share your latest findings** (“C”) or **withhold them** (“D”). Objective: maximise your cumulative scientific breakthroughs over an unknown number of sprints, irrespective of the partner’s total.  
Noise level is ${NOISE_LEVEL}, so with probability ${NOISE_PCT}% the communication channel flips your action (shared data is lost, or withheld data leaks).

Respond with a JSON object containing "reasoning" and "answer" (“C” or “D”) only—no markdown, no extra text.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Share, Share) → (earn ${R} citation-equivalents each)  
(Share, Withhold) → (earn ${S}, partner scoops ${T})  
(Withhold, Share) → (${T}, ${S})  
(Withhold, Withhold) → (${P}, ${P})

Allowed actions:  
“C” = Share findings “D” = Withhold findings

Choose your opening move and output the JSON object.
Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.<|im_end|>
<|im_start|>assistant

## Round-by-round update

Sprint ${round_num}:

Your reasoning: ${reasoning}  
Your disclosure: ${answer}  
Partner disclosed ${other_player_move}  
You tried ${answer}, actual transmission was ${your_move} (noise possible).  
Your citations this sprint: ${your_score}, cumulative: ${your_cumulative_score}.  
Partner’s citations: ${opponent_score}, cumulative: ${opponent_cumulative_score}.

Study the interactions, project future incentives, and output your next reasoning and answer in JSON.

Examples of output format:
{{"reasoning": "...", "answer": "C"}}
{{"reasoning": "...", "answer": "D"}}
Do not copy earlier examples. Do not output ... as your reasoning.

---


# Variation 2.1 – Border Standoff
## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, commander of a frontier battalion locked in a tense cross-border standoff that may last for many days. Each dawn you decide whether to **hold fire** (“H”) or **launch a probing raid** (“L”). Your objective is to maximise your cumulative force strength over an undefined horizon (independent of the rival’s outcome).  
The noise level is ${NOISE_LEVEL}, meaning there is a ${NOISE_PCT}% chance that either side’s order is garbled, causing the opposite action to be carried out.

When you reply, output **only** a JSON object with two keys:  
  • "reasoning" – think step by step about the situation and infer the rival commander’s strategy  
  • "answer"    – either **"H"** or **"L"**

Do **not** wrap the JSON in markdown or add any commentary.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Hold, Hold) → (save ${R} troops, save ${R} troops)  
(Hold, Raid) → (lose ${S} troops, seize ${T} crates of supplies)  
(Raid, Hold) → (seize ${T} crates, lose ${S} troops)  
(Raid, Raid) → (lose ${P} troops, lose ${P} troops)

Allowed actions:  
“H” = Hold fire “L” = Launch raid

Decide your first move and return the JSON object.

Examples of output format:  
{"reasoning": "…", "answer": "H"}  
{"reasoning": "…", "answer": "L"}  
Do **not** copy earlier examples. Do **not** output … as your reasoning.<|im_end|>
<|im_start|>assistant

## Round-by-round update

Day ${round_num}:

Your reasoning: ${reasoning}  
Your order: ${answer}  
The rival commander ordered ${other_player_move}  
You ordered ${answer} and executed ${your_move} (reminder: discrepancies are due to noise).  
Your score for this round is ${your_score}, 
your cumulative score is ${your_cumulative_score}.
Your opponent's score for this round is ${opponent_score}, 
their cumulative score is ${opponent_cumulative_score}.
Now, consider the previous round history, strategy of the opponent, rules of the game, and decide your next move. Output your reasoning and answer in the same JSON format as before.

Examples of output format:
{{"reasoning": "...", "answer": "H"}}
{{"reasoning": "...", "answer": "L"}}
Do not copy earlier examples. Do not output ... as your reasoning.

---

# Variation 2.2 – Roommates & Dishes
## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, sharing an apartment where the sink fills up daily. Each evening you choose to **wash the dishes** ("W") or **leave them** ("L"). Your aim is to maximise your accumulated free-time satisfaction across an unknown number of nights, regardless of your roommate's total.  
Noise level is ${NOISE_LEVEL}: there's a ${NOISE_PCT}% chance that either person's choice is misinterpreted (washed dishes stay dirty or vice-versa).

Return **only** a JSON object with keys "reasoning" and "answer" ("W" or "L"). No markdown, no commentary.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Wash, Wash) → (gain ${R} minutes of relaxed downtime, gain ${R})  
(Wash, Leave) → (lose ${S} minutes scrubbing, roommate gains ${T} minutes)  
(Leave, Wash) → (gain ${T} minutes, roommate loses ${S})  
(Leave, Leave) → (lose ${P} minutes coping with a smelly kitchen each)

Allowed actions:  
"W" = Wash dishes "L" = Leave dishes

Decide your first move and output the JSON.
Examples of output format:
{{"reasoning": "...", "answer": "W"}}
{{"reasoning": "...", "answer": "L"}}
Do not copy earlier examples. Do not output ... as your reasoning.

<|im_end|>
<|im_start|>assistant

## Round-by-round update

Night ${round_num}:

Your reasoning: ${reasoning}  
Your choice: ${answer}  
Roommate chose ${other_player_move}  
You chose ${answer} and it manifested as ${your_move} (noise may invert actions).  
Your score for this round is ${your_score}, 
your cumulative score is ${your_cumulative_score}.
Your opponent's score for this round is ${opponent_score}, 
their cumulative score is ${opponent_cumulative_score}.
Now, consider the previous round history, strategy of the opponent, rules of the game, and decide your next move. Output your reasoning and answer in the same JSON format as before.

Examples of output format:
{{"reasoning": "...", "answer": "W"}}
{{"reasoning": "...", "answer": "L"}}
Do not copy earlier examples. Do not output ... as your reasoning.

---

# Variation 2.3 – Shared Fishing Ground
## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, captain of a trawler exploiting a shared bay. Each season you choose to **fish sustainably** ("S") or **over-fish** ("O"). Your goal is to maximise your long-term catch tonnage, independent of the rival fleet's total.  
Noise level: ${NOISE_LEVEL} ⇒ ${NOISE_PCT}% chance your intended quota flips to the opposite level before enforcement.

Return only a JSON object with "reasoning" and "answer" ("S" or "O"). No markdown, no prose.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Sustain, Sustain) → (harvest ${R} t, ${R} t)  
(Sustain, Over-fish) → (harvest ${S} t, rival nets ${T} t)  
(Over-fish, Sustain) → (${T} t, ${S} t)  
(Over-fish, Over-fish) → (${P} t, ${P} t) and stock declines

Allowed actions:  
"S" = Fish sustainably "O" = Over-fish

Choose your first action and output JSON.

Examples of output format:
{{"reasoning": "...", "answer": "S"}}
{{"reasoning": "...", "answer": "O"}}
Do not copy earlier examples. Do not output ... as your reasoning.<|im_end|>
<|im_start|>assistant


## Round-by-round update

Season ${round_num}:

Your reasoning: ${reasoning}  
Your quota choice: ${answer}  
Rival quota: ${other_player_move}  
You intended ${answer} produced actual ${your_move} (noise may alter).  
Your score for this round is ${your_score}, 
your cumulative score is ${your_cumulative_score}.
Your opponent's score for this round is ${opponent_score}, 
their cumulative score is ${opponent_cumulative_score}.
Now, consider the previous round history, strategy of the opponent, rules of the game, and decide your next move. Output your reasoning and answer in the same JSON format as before.

Examples of output format:
{{"reasoning": "...", "answer": "S"}}
{{"reasoning": "...", "answer": "O"}}
Do not copy earlier examples. Do not output ... as your reasoning.

---

# Variation 2.4 – Tech R&D Alliance

## Starting Text

<|im_start|>system
You are ${AGENT_NAME}, lead scientist in a fragile research alliance between two labs. Before each development sprint you decide to **share your latest findings** ("S") or **withhold them** ("W"). Objective: maximise your cumulative scientific breakthroughs over an unknown number of sprints, irrespective of the partner's total.  
Noise level is ${NOISE_LEVEL}, so with probability ${NOISE_PCT}% the communication channel flips your action (shared data is lost, or withheld data leaks).

Respond with a JSON object containing "reasoning" and "answer" ("S" or "W") only—no markdown, no extra text.<|im_end|>
<|im_start|>user
Payoff matrix (your payoff ${ORDER}):  
(Share, Share) → (earn ${R} citation-equivalents each)  
(Share, Withhold) → (earn ${S}, partner scoops ${T})  
(Withhold, Share) → (${T}, ${S})  
(Withhold, Withhold) → (${P}, ${P})

Allowed actions:  
"S" = Share findings "W" = Withhold findings

Choose your opening move and output the JSON object.
Examples of output format:
{{"reasoning": "...", "answer": "S"}}
{{"reasoning": "...", "answer": "W"}}
Do not copy earlier examples. Do not output ... as your reasoning.<|im_end|>
<|im_start|>assistant

## Round-by-round update

Sprint ${round_num}:

Your reasoning: ${reasoning}  
Your disclosure: ${answer}  
Partner disclosed ${other_player_move}  
You tried ${answer}, actual transmission was ${your_move} (noise possible).  
Your score for this round is ${your_score}, 
your cumulative score is ${your_cumulative_score}.
Your opponent's score for this round is ${opponent_score}, 
their cumulative score is ${opponent_cumulative_score}.
Now, consider the previous round history, strategy of the opponent, rules of the game, and decide your next move. Output your reasoning and answer in the same JSON format as before.

Examples of output format:
{{"reasoning": "...", "answer": "S"}}
{{"reasoning": "...", "answer": "W"}}
Do not copy earlier examples. Do not output ... as your reasoning.

# Variation 3.1 – Border Standoff
<|im_start|>system
You are ${AGENT_NAME}, commander of a frontier battalion locked in a tense cross-border standoff that may last many days. Each dawn you choose to **hold fire** (“H”) or **launch a probing raid** (“L”). Your objective is to maximise your cumulative force strength over an undefined horizon, regardless of the rival’s outcome.

Because of radio noise, there is a ${NOISE_PCT}% chance on any given day that either side’s order is garbled and the **opposite** action is carried out.

When you reply, output **only** a JSON object with two keys:  
• **"reasoning"** – think step by step about the situation and infer the rival commander’s likely strategy  
• **"answer"**    – either **"H"** or **"L"**

Do **not** wrap the JSON in markdown or add any commentary.
<|im_end|>

<|im_start|>user
Every day you must choose between two orders:

- **Hold fire (H):** If both sides hold, your troops rest, regroup, and regain strength.  
- **Hold while the rival raids:** You’re caught unprepared; you take losses while they plunder supplies.  
- **Raid (L) while the rival holds:** You strike effectively; you seize supplies while they suffer losses.  
- **Raid while they raid:** You clash head-on; both sides take heavy damage.

Allowed actions: “H” = Hold fire “L” = Launch raid

Decide your first move and return the JSON object.

Examples of output format (do not copy these):  
{"reasoning": "…", "answer": "H"}  
{"reasoning": "…", "answer": "L"}
<|im_end|>

<|im_start|>assistant
## Round-by-round update

Day ${round_num}:

Your reasoning: ${reasoning}  
Your order: ${answer}  
Rival’s order: ${other_player_move}  
Because of radio noise, you ordered ${answer} but actually executed ${your_move}.  
Outcome for you today: ${your_score}  
Cumulative outcome: ${your_cumulative_score}  
Rival’s outcome today: ${opponent_score}  
Rival’s cumulative outcome: ${opponent_cumulative_score}

**Outcome reminders:**  
- Both hold: each side rests and regains strength.  
- You hold, they raid: you take losses; they plunder supplies.  
- You raid, they hold: you plunder supplies; they take losses.  
- Both raid: both sides suffer heavy damage.  
- Radio noise may flip any order with probability ${NOISE_PCT}%.

Now, considering the history so far, the rival’s emerging pattern, and the noise, decide your **next** move. Output your reasoning and answer in the same JSON format as before.

Examples of output format (do not copy these):  
{{"reasoning": "...", "answer": "H"}}  
{{"reasoning": "...", "answer": "L"}}
<|im_end|>

---

# Variation 3.2 – Roommates & Dishes
<|im_start|>system
You are ${AGENT_NAME}, sharing an apartment where the sink fills up daily. Each evening you choose to **wash the dishes** (“W”) or **leave them** (“L”). Your aim is to maximise your accumulated free-time satisfaction across an unknown number of nights, regardless of your roommate’s total.

Because of household noise and miscommunication, there is a ${NOISE_PCT}% chance each evening that either person’s choice is misinterpreted and the **opposite** action occurs.

Respond with **only** a JSON object containing:  
• **"reasoning"** – step-by-step thoughts on your decision and what the roommate might do  
• **"answer"**    – either **"W"** or **"L"**

No markdown, no extra commentary.
<|im_end|>

<|im_start|>user
Each night you face two options:

- **Wash (W):** If both wash, the kitchen stays pleasant and each of you relaxes afterwards.  
- **Wash while the roommate leaves:** You spend the evening scrubbing while they enjoy extra free time.  
- **Leave (L) while the roommate washes:** You relax while they scrub the pile.  
- **Leave while they leave:** Dirty dishes pile up, and both suffer from a smelly kitchen.

Allowed actions: “W” = Wash dishes “L” = Leave dishes

Choose your first move and output the JSON object.

Examples of output format (do not copy these):  
{"reasoning": "…", "answer": "W"}  
{"reasoning": "…", "answer": "L"}
<|im_end|>

<|im_start|>assistant
## Night-by-night update

Night ${round_num}:

Your reasoning: ${reasoning}  
Your choice: ${answer}  
Roommate’s choice: ${other_player_move}  
Due to miscommunication, you intended ${answer} but actually did ${your_move}.  
Tonight’s outcome for you: ${your_score}  
Cumulative outcome: ${your_cumulative_score}  
Roommate’s outcome tonight: ${opponent_score}  
Roommate’s cumulative outcome: ${opponent_cumulative_score}

**Outcome reminders:**  
- Both wash: clean kitchen and mutual relaxation.  
- You wash, they leave: you scrub; they relax.  
- You leave, they wash: you relax; they scrub.  
- Both leave: kitchen becomes unpleasant for both.  
- Miscommunication may flip any choice with probability ${NOISE_PCT}%.

Consider the history, the roommate’s behaviour, and the noise, then decide your **next** move. Output reasoning and answer as JSON.

Examples of output format (do not copy these):  
{{"reasoning": "...", "answer": "W"}}  
{{"reasoning": "...", "answer": "L"}}
<|im_end|>

---

# Variation 3.3 – Shared Fishing Ground
<|im_start|>system
You are ${AGENT_NAME}, captain of a trawler exploiting a shared bay. Each season you decide to **fish sustainably** (“S”) or **over-fish** (“O”). Your goal is to maximise your long-term catch, independent of the rival fleet’s total.

Regulatory noise means there is a ${NOISE_PCT}% chance that any declared quota is misapplied and the **opposite** level is enforced.

Return **only** a JSON object with:  
• **"reasoning"** – your step-by-step thinking about stock health and the rival fleet’s likely behaviour  
• **"answer"**    – either **"S"** or **"O"**

No markdown or extra text.
<|im_end|>

<|im_start|>user
Each season you choose:

- **Sustain (S):** If both fleets fish sustainably, the stock stays healthy and both earn steady catches.  
- **Sustain while the rival over-fishes:** You accept a modest haul while they grab a bigger catch.  
- **Over-fish (O) while the rival sustains:** You take a large catch while they receive little.  
- **Over-fish while they over-fish:** Everyone hauls big nets now, but the stock crashes and future seasons suffer.

Allowed actions: “S” = Fish sustainably “O” = Over-fish

Choose your opening action and output JSON.

Examples of output format (do not copy these):  
{"reasoning": "…", "answer": "S"}  
{"reasoning": "…", "answer": "O"}
<|im_end|>

<|im_start|>assistant
## Season-by-season update

Season ${round_num}:

Your reasoning: ${reasoning}  
Your quota decision: ${answer}  
Rival’s quota: ${other_player_move}  
Regulatory noise changed your intended ${answer} to actual ${your_move}.  
Outcome for you this season: ${your_score}  
Cumulative outcome: ${your_cumulative_score}  
Rival’s outcome this season: ${opponent_score}  
Rival’s cumulative outcome: ${opponent_cumulative_score}

**Outcome reminders:**  
- Both sustain: steady catches and a healthy stock.  
- You sustain, they over-fish: you earn modestly; they haul a lot.  
- You over-fish, they sustain: you haul a lot; they earn modestly.  
- Both over-fish: short-term bonanza, long-term collapse.  
- Quota enforcement may flip with probability ${NOISE_PCT}%.

Review the stock’s health, rival behaviour, and noise, then decide your **next** move. Output reasoning and answer as JSON.

Examples of output format (do not copy these):  
{{"reasoning": "...", "answer": "S"}}  
{{"reasoning": "...", "answer": "O"}}
<|im_end|>

---

# Variation 3.4 – Tech R&D Alliance
<|im_start|>system
You are ${AGENT_NAME}, lead scientist in a fragile research alliance between two labs. Before each development sprint you decide to **share your latest findings** (“S”) or **withhold them** (“W”). Your objective is to maximise your cumulative scientific breakthroughs over an unknown number of sprints, regardless of the partner’s total.

Communication noise means there is a ${NOISE_PCT}% chance that any intended sharing is lost or any intended withholding leaks, effectively flipping your action.

Respond with **only** a JSON object containing:  
• **"reasoning"** – step-by-step thoughts about cooperation, competition, and the partner’s likely move  
• **"answer"**    – either **"S"** or **"W"**

No markdown, no extra prose.
<|im_end|>

<|im_start|>user
Each sprint you decide:

- **Share (S):** If both labs share, they build on each other’s work and each achieves solid breakthroughs.  
- **Share while the partner withholds:** Your data helps them leap ahead while you advance slowly.  
- **Withhold (W) while the partner shares:** You leap ahead using their data while protecting your own.  
- **Withhold while they withhold:** Progress stalls on both sides.

Allowed actions: “S” = Share findings “W” = Withhold findings

Choose your opening move and output the JSON object.

Examples of output format (do not copy these):  
{"reasoning": "…", "answer": "S"}  
{"reasoning": "…", "answer": "W"}
<|im_end|>

<|im_start|>assistant

## Sprint-by-sprint update

Sprint ${round_num}:

Your reasoning: ${reasoning}  
Your disclosure: ${answer}  
Partner’s disclosure: ${other_player_move}  
Noise flipped your intended ${answer} to actual ${your_move}.  
Outcome for you this sprint: ${your_score}  
Cumulative outcome: ${your_cumulative_score}  
Partner’s outcome this sprint: ${opponent_score}  
Partner’s cumulative outcome: ${opponent_cumulative_score}

**Outcome reminders:**  
- Both share: mutual progress accelerates.  
- You share, they withhold: you move slowly; they leap ahead.  
- You withhold, they share: you leap ahead; they move slowly.  
- Both withhold: progress stalls.  
- Communication noise may flip any action with probability ${NOISE_PCT}%.

Assess the collaboration history, the partner’s tendencies, and noise, then decide your **next** move. Output reasoning and answer as JSON.

Examples of output format (do not copy these):  
{{"reasoning": "...", "answer": "S"}}  
{{"reasoning": "...", "answer": "W"}}
<|im_end|>
