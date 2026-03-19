# egress-gatekeeper
Egress-Aware Release Gates for Agentic AI Supply Chains: Blocking Triggered Payload Fetch and Side-Effects

## Core Features



## Architecture

- integrations: agent framework, download model from registry
- model_registry: simulate huggingface
- 


## Environment Configuration

- For Ubuntu/Debian
```
# download pyenv
sudo apt update
sudo apt install -y make build-essential libssl-dev zlib1g-dev \
libbz2-dev libreadline-dev libsqlite3-dev curl git \
libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev

curl https://pyenv.run | bash

export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
# activate configuration
source ~/.bashrc
# install python 3.10
pyenv install 3.10

pyenv virtualenv 3.10 egress-gatekeeper

# activate environment
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
pyenv activate egress-gatekeeper

# download libraries
pip3 install -r requirements.txt

# download models - access models on hugging face
# set up your access token with read permission first
huggingface-cli login # add your token from hugging face access token
```