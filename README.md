# egress-gatekeeper
Egress-Aware Release Gates for Agentic AI Supply Chains: Blocking Triggered Payload Fetch and Side-Effects

## Environment Configuration

- For MacOS
```
pyenv virtualenv 3.10 egress-gatekeeper
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
pyenv activate egress-gatekeeper

# download libraries
pip3 install -r requirements.txt
```


## Architecture

- integrations: agent framework, download model from registry
- model_registry: simulate huggingface
- 