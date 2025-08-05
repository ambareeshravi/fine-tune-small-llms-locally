# Fine tune your open source LLMs on your own data with unsloth locally on Linux and Mac

## To setup the environment, run
### Feel free to edit the conda.yml file according to your local env
```bash
# On linux
conda env create -f conda.yml

# On Mac (Apple Silicon)
conda env create -f conda-mac.yml
```

##  To activate the environment, open a new terminal/shell session (or `source ~/.bashrc`) and run
```bash
# For Linux
conda activate ft-llm

# For Mac
conda activate ft-llm-mac
```

##  Edit the ft_config.yaml for LLM models, dataset and other parameters
### If using your own dataset, make sure to format them to be compatible with the used `datasets.load_dataset(..)` functionality

## Run `fine_tune.py` to fine tune the LLM on linux
```bash
python fine_tune.py -c ft_config.yaml
```

## Run `fine_tune_mac.py` to fine tune the LLM on mac
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 fine_tune_mac.py
```

## Build llama.cpp (optional, for model export)
```bash
chmod +x build_llamma_cpp.sh
./build_llamma_cpp.sh
```

# Please adjust the training/fine-tuning recipe in the config yaml files for best results