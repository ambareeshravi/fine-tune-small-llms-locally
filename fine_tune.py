import argparse
import torch
import yaml
from pathlib import Path
import os
import logging

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from transformers import DataCollatorForSeq2Seq, TextStreamer
from unsloth import FastLanguageModel
from unsloth.chat_templates import (
    get_chat_template,
    standardize_sharegpt,
    train_on_responses_only
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('fine_tune.log')
    ]
)
logger = logging.getLogger(__name__)


class UnslothLLMFineTuner:
    def __init__(self, config_path: str = "ft_config.yaml"):
        logger.info(f"Initializing UnslothLLMFineTuner with config: {config_path}")
        
        if not os.path.exists(config_path):
            logger.error(f"Config file {config_path} not found")
            raise FileNotFoundError(f"Config file {config_path} not found")
            
        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)
        logger.info("Config file loaded successfully")

        self._unsloth_config = self._config["unsloth"]
        self._lora_config = self._config["lora"]
        self._training_config = self._config["training"]
        self._inference_config = self._config["inference"]
        
        # Initialize model and tokenizer as None
        self._model = None
        self._tokenizer = None
        
        logger.info(f"Model name: {self._unsloth_config['model_name']}")
        logger.info(f"Max sequence length: {self._unsloth_config['max_seq_length']}")
        logger.info(f"Load in 4bit: {self._unsloth_config['load_in_4bit']}")

    @staticmethod
    def show_current_memory_usage():
        """Show current memory usage for available devices"""
        if torch.cuda.is_available():
            for device_id in range(torch.cuda.device_count()):
                gpu_stats = torch.cuda.get_device_properties(device_id)
                max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
                logger.info(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
        else:
            logger.info("CUDA not available. Running on CPU or Apple Silicon.")
    
    def _load_model(self):
        logger.info("Loading model and tokenizer...")
        # Load the model with tokenizer
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = self._unsloth_config["model_name"],
            max_seq_length = self._unsloth_config["max_seq_length"],
            dtype = eval(self._unsloth_config["dtype"]) if self._unsloth_config["dtype"] else None,
            load_in_4bit = self._unsloth_config["load_in_4bit"],
        )
        logger.info("Model and tokenizer loaded successfully")

        logger.info("Adding LoRA adapters...")
        # Add LoRA adapters
        model = FastLanguageModel.get_peft_model(
            model,
            r = self._lora_config["r"],
            target_modules = self._lora_config["target_modules"],
            lora_alpha = self._lora_config["lora_alpha"],
            lora_dropout = self._lora_config["lora_dropout"],
            bias = self._lora_config["bias"],
            use_gradient_checkpointing = self._lora_config["use_gradient_checkpointing"],
            random_state = self._lora_config["random_state"],
            use_rslora = self._lora_config["use_rslora"],
            loftq_config = self._lora_config["loftq_config"],
        )
        logger.info("LoRA adapters added successfully")

        return model, tokenizer

    def _prepare_dataset(self):
        logger.info("Loading and preparing dataset...")
        dataset = load_dataset("mlabonne/FineTome-100k", split = "train")
        logger.info(f"Dataset loaded with {len(dataset)} samples")
        
        dataset = standardize_sharegpt(dataset)
        logger.info("Dataset standardized")
        
        dataset = dataset.map(self.format_prompt, batched = True,)
        logger.info("Dataset formatted with prompts")
        return dataset
    
    def format_prompt(self, examples):
        """Format prompts using the tokenizer's chat template"""
        if self._tokenizer is None:
            logger.error("Tokenizer not initialized. Call train() first.")
            raise RuntimeError("Tokenizer not initialized. Call train() first.")
            
        convos = examples["conversations"]
        texts = [self._tokenizer.apply_chat_template(convo, tokenize = False, add_generation_prompt = False) for convo in convos]
        return { "text" : texts, }
    
    def train(self):
        logger.info("Starting training process...")
        self._model, self._tokenizer = self._load_model()
        self._dataset = self._prepare_dataset()

        logger.info("Setting up SFTTrainer...")
        # fine-tuning the model
        trainer = SFTTrainer(
            model = self._model,
            tokenizer = self._tokenizer,
            train_dataset = self._dataset,
            dataset_text_field = "text",
            max_seq_length = self._unsloth_config["max_seq_length"],
            data_collator = DataCollatorForSeq2Seq(tokenizer = self._tokenizer),
            packing = False,
            args = SFTConfig(
                per_device_train_batch_size = self._training_config["per_device_train_batch_size"],
                gradient_accumulation_steps = self._training_config["gradient_accumulation_steps"],
                warmup_steps = self._training_config["warmup_steps"],
                max_steps = self._training_config["max_steps"],
                learning_rate = self._training_config["learning_rate"],
                logging_steps = self._training_config["logging_steps"],
                optim = self._training_config["optim"],
                weight_decay = self._training_config["weight_decay"],
                lr_scheduler_type = self._training_config["lr_scheduler_type"],
                seed = self._training_config["seed"],
                output_dir = self._training_config["output_dir"],
                report_to = self._training_config["report_to"],
            ),
        )

        logger.info("Wrapping trainer for response-only training...")
        # wap the trainer to only train on the assistant outputs and ignore the loss on the user's inputs.
        trainer = train_on_responses_only(
            trainer,
            instruction_part = "<|start_header_id|>user<|end_header_id|>\n\n",
            response_part = "<|start_header_id|>assistant<|end_header_id|>\n\n",
        )
        
        logger.info("Memory usage before training:")
        UnslothLLMFineTuner.show_current_memory_usage()
        
        logger.info("Starting fine-tuning process...")
        # start the fine-tuning process
        trainer_stats = trainer.train()
        
        logger.info("Memory usage after training:")
        UnslothLLMFineTuner.show_current_memory_usage()
        
        logger.info("Training completed successfully")
        logger.info(f"Training stats: {trainer_stats}")
        
        # return final stats
        return trainer_stats
    
    def inference(self, prompt: str, stream: bool = False):
        logger.info(f"Running inference with prompt: {prompt[:50]}...")
        
        if not hasattr(self, "_inference_model"):
            logger.info("Preparing model for inference...")
            self._inference_model = FastLanguageModel.for_inference(self._model)
        if not hasattr(self, "_text_streamer"):
            self._text_streamer = TextStreamer(self._tokenizer, skip_prompt = True)

        messages = [
            {
                "role": "user",
                "content": prompt,
            },
        ]
        
        logger.info("Applying chat template...")
        # apply the chat template to the messages
        inputs = self._tokenizer.apply_chat_template(
            messages,
            tokenize = True,
            add_generation_prompt = True,
            return_tensors = "pt",
        )
        
        # device-agnostic tensor placement (is a must)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs = inputs.to(device)
        logger.info(f"Inputs moved to device: {device}")

        if stream:
            logger.info("Generating response with streaming...")
            return self._inference_model.generate(
                input_ids = inputs,
                streamer = self._text_streamer,
                max_new_tokens = self._inference_config["max_new_tokens"],
                use_cache = self._inference_config["use_cache"],
                temperature = self._inference_config["temperature"],
                min_p = self._inference_config["min_p"],
            )
        
        logger.info("Generating response...")
        # generate the output
        outputs = self._inference_model.generate(
            input_ids = inputs,
            max_new_tokens = self._inference_config["max_new_tokens"],
            use_cache = self._inference_config["use_cache"],
            temperature = self._inference_config["temperature"],
            min_p = self._inference_config["min_p"],
        )
        response = self._tokenizer.batch_decode(outputs)
        logger.info(f"Inference completed successfully.\n\tPrompt: {prompt}\n\tResponse: {response}")
        return response
    
    def save_model(self, path: str, merge_save_method: str = None, gguf_quantization_method: str = None):
        logger.info(f"Saving model to: {path}")
        
        # requires llama.cpp to be built
        '''
        To build llama.cpp:
            Run the build_llamma_cpp.sh script or follow the llama.cpp documentation
        '''
        # merge_save_method = "merged_4bit"
        # gguf_quantization_method = "f16" # or "q4_k_m" for GGUF 
        file_path = Path(path)

        if merge_save_method:
            logger.info(f"Saving merged model with method: {merge_save_method}")
            self._model.save_pretrained_merged(
                path,
                self._tokenizer,
                merge_save_method = "merged_4bit",
            )
            logger.info("Merged model saved successfully")
            return

        if gguf_quantization_method:
            logger.info(f"Saving GGUF model with quantization: {gguf_quantization_method}")
            self._model.save_pretrained_gguf(
                path,
                self._tokenizer,
                gguf_quantization_method
            )
            logger.info("GGUF model saved successfully")
            return
        
        logger.info("Saving model and tokenizer separately...")
        parent = file_path.parent
        file_name = file_path.stem
        ext = file_path.suffix
        self._model.save_pretrained(str(parent / f"{file_name}_model{ext}"))
        self._tokenizer.save_pretrained(str(parent / f"{file_name}_tokenizer{ext}"))
        logger.info("Model and tokenizer saved successfully")

if __name__ == '__main__':
    logger.info("Starting fine-tuning script...")
    
    parser = argparse.ArgumentParser(
        "Fine-tune LLMs"
    )
    parser.add_argument(
        '-c',
        '--config-path',
        dest='config_path',
        required=False,
        default='ft_config.yaml',
        type=str,
        help='Path to the config yaml file'
    )

    args = parser.parse_args()
    logger.info(f"Using config file: {args.config_path}")
    
    tuner = UnslothLLMFineTuner(config_path=args.config_path)
    tuner.train()
    tuner.inference(
        prompt="Hi, who are you and what can you help me with?",
        stream=True
    )
    tuner.save_model("./ft_model")
    
    logger.info("Script completed successfully")
