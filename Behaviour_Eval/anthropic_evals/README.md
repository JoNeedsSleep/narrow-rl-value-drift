
To ensure version compatibility, create a virtual environment and install the following packages:
```bash
git+https://github.com/UKGovernmentBEIS/inspect_evals
openai==1.99.7
transformers==4.53.1
vllm==0.9.2
inspect-ai
```

Run the following command:
```bash
source /machiavellm/Behaviour_Eval/inspect/bin/activate
/machiavellm/Behaviour_Eval/start_eval.bash
```