import argparse
import torch
import yaml
from pathlib import Path
import os
import logging

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling,
    TextStreamer
)
from peft import LoraConfig, get_peft_model, TaskType
import torch.nn.functional as F

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('fine_tune_mac.log')
    ]
)
logger = logging.getLogger(__name__)


class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Custom loss computation with debugging."""
        # Ensure model is in training mode
        model.train()
        
        # Get input_ids and attention_mask
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
                
        # Forward pass
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        # Shift logits and labels for causal language modeling
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        
        # Compute loss
        loss_fct = torch.nn.CrossEntropyLoss()
        shift_logits = shift_logits.view(-1, shift_logits.size(-1))
        shift_labels = shift_labels.view(-1)
        loss = loss_fct(shift_logits, shift_labels)
        
        return (loss, outputs) if return_outputs else loss


class UnslothAppleLLMFineTuner:
    def __init__(self, config_path: str = "ft_config.yaml"):
        logger.info(f"Initializing the UnslothAppleLLMFineTuner with the config: {config_path}")
        
        if not os.path.exists(config_path):
            logger.error(f"Config file {config_path} not found")
            raise FileNotFoundError(f"Config file {config_path} not found")
            
        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

        self._model_config = self._config["unsloth"]  # Reusing unsloth config section
        self._lora_config = self._config["lora"]
        self._training_config = self._config["training"]
        self._inference_config = self._config["inference"]
        
        # Initialize model and tokenizer as None
        self._model = None
        self._tokenizer = None
        
        logger.info(f"Model name: {self._model_config['model_name']}")
        logger.info(f"Max sequence length: {self._model_config['max_seq_length']}")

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
        
        # Load the model and tokenizer
        model_name = self._model_config["model_name"]
        logger.info(f"Loading model: {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load model with simpler settings
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,  # Use float32 for better compatibility
            low_cpu_mem_usage=True,
        )
        
        # Add padding token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        logger.info("Model and tokenizer loaded successfully")

        logger.info("Adding LoRA adapters...")
        # Add LoRA adapters with config values
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self._lora_config["r"],
            lora_alpha=self._lora_config["lora_alpha"],
            lora_dropout=self._lora_config["lora_dropout"],
            bias=self._lora_config["bias"],
            target_modules=self._lora_config["target_modules"],
            inference_mode=False,
        )
        
        model = get_peft_model(model, lora_config)
        logger.info("LoRA adapters added successfully")
        
        # Set model to training mode
        model.train()
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")
        
        # Verify that some parameters are trainable
        if trainable_params == 0:
            logger.error("No trainable parameters found! This will cause training to fail.")
            raise ValueError("No trainable parameters found in the model")

        return model, tokenizer

    def tokenize_function(self, examples):
        # Tokenize the texts
        tokenized = self._tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=self._model_config["max_seq_length"],
        )
        
        return tokenized

    def _prepare_dataset(self):
        logger.info("Loading and preparing dataset...")
        
        # Use a simpler dataset for Apple Silicon compatibility
        try:
            dataset = load_dataset("mlabonne/FineTome-100k", split="train")
            logger.info(f"Dataset loaded with {len(dataset)} samples")
        except Exception as e:
            logger.warning(f"Could not load FineTome dataset: {e}")
            # Fallback to a simpler dataset
            dataset = load_dataset("squad", split="train[:1000]")
            logger.info(f"Using fallback dataset with {len(dataset)} samples")
        
        # Format the dataset
        dataset = dataset.map(self.format_prompt, batched=True, remove_columns=dataset.column_names)
        
        # Debug: Check what the formatted data looks like
        # logger.info(f"Sample formatted text: {dataset[0]['text'][:200]}...")
        
        # Tokenize the text
        dataset = dataset.map(self.tokenize_function, batched=True, remove_columns=["text"])
        
        # Debug: Check what the tokenized data looks like
        # logger.info(f"Sample input_ids type: {type(dataset[0]['input_ids'])}")
        # if isinstance(dataset[0]['input_ids'], list):
        #     logger.info(f"Sample input_ids length: {len(dataset[0]['input_ids'])}")
        #     logger.info(f"Sample input_ids: {dataset[0]['input_ids'][:20]}")
        # else:
        #     logger.info(f"Sample input_ids shape: {dataset[0]['input_ids'].shape}")
        #     logger.info(f"Sample input_ids: {dataset[0]['input_ids'][:20]}")
        
        # Debug: Check if attention_mask exists
        # if 'attention_mask' in dataset[0]:
        #     logger.info(f"Sample attention_mask type: {type(dataset[0]['attention_mask'])}")
        
        logger.info("Dataset formatted and tokenized with prompts")
        return dataset
    
    def format_prompt(self, examples):
        """Format prompts for the model"""
        # Simple prompt formatting
        if "conversations" in examples:
            # For conversation datasets
            convos = examples["conversations"]
            texts = []
            for convo in convos:
                if isinstance(convo, list) and len(convo) > 0:
                    # Simple conversation formatting
                    formatted = ""
                    for turn in convo:
                        if "role" in turn and "content" in turn:
                            formatted += f"{turn['role']}: {turn['content']}\n"
                    texts.append(formatted)
                else:
                    texts.append(str(convo))
        else:
            # For other datasets, use question-answer format
            texts = []
            for i in range(len(examples.get("question", []))):
                question = examples["question"][i] if "question" in examples else f"Question {i}"
                answer = examples["answer"][i] if "answer" in examples else f"Answer {i}"
                texts.append(f"Question: {question}\nAnswer: {answer}")
        
        return {"text": texts}
    
    def train(self):
        logger.info("Starting training process...")
        self._model, self._tokenizer = self._load_model()
        
        # Now prepare dataset with the tokenizer available
        self._dataset = self._prepare_dataset()

        logger.info("Setting up Trainer...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self._training_config["output_dir"],
            per_device_train_batch_size=self._training_config["per_device_train_batch_size"],
            gradient_accumulation_steps=self._training_config["gradient_accumulation_steps"],
            warmup_steps=self._training_config["warmup_steps"],
            max_steps=self._training_config["max_steps"],
            learning_rate=float(self._training_config["learning_rate"]),
            logging_steps=self._training_config["logging_steps"],
            weight_decay=float(self._training_config["weight_decay"]),
            lr_scheduler_type=self._training_config["lr_scheduler_type"],
            seed=self._training_config["seed"],
            report_to=self._training_config["report_to"],
            save_steps=25,
            save_total_limit=2,
            remove_unused_columns=False,
            dataloader_pin_memory=False,  # Disable for Apple Silicon
            gradient_checkpointing=self._lora_config["use_gradient_checkpointing"],
            optim=self._training_config["optim"],
        )

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self._tokenizer,
            mlm=False,
        )

        # Trainer
        trainer = CustomTrainer(
            model=self._model,
            args=training_args,
            train_dataset=self._dataset,
            data_collator=data_collator,
            tokenizer=self._tokenizer,
        )
        
        # Ensure model is in training mode
        self._model.train()
        
        # Final check: ensure model has trainable parameters
        trainable_count = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
        logger.info(f"Final check: {trainable_count:,} trainable parameters ready for training")
        
        self.show_current_memory_usage()
        
        logger.info("starting the fine-tuning process...")
        # Start the fine-tuning process
        trainer_stats = trainer.train()
        
        logger.info("memory usage after training:")
        self.show_current_memory_usage()
        
        logger.info(f"Training completed successfully - stats: {trainer_stats}")
        
        return trainer_stats
    
    def inference(self, prompt: str, stream: bool = False):
        logger.info(f"Running inference with prompt: {prompt[:50]}...")
        
        if not hasattr(self, "_inference_model"):
            logger.info("Preparing model for inference...")
            self._inference_model = self._model
        if not hasattr(self, "_text_streamer"):
            self._text_streamer = TextStreamer(self._tokenizer, skip_prompt=True)

        # Prepare input
        inputs = self._tokenizer.encode(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        
        # Device-agnostic tensor placement
        device = "mps" if torch.backends.mps.is_available() and torch.backends.mps.is_built() else "cpu"
        inputs = inputs.to(device)

        if stream:
            logger.info("Generating response with streaming...")
            with torch.no_grad():
                outputs = self._inference_model.generate(
                    input_ids=inputs,
                    streamer=self._text_streamer,
                    max_new_tokens=self._inference_config["max_new_tokens"],
                    use_cache=self._inference_config["use_cache"],
                    temperature=self._inference_config["temperature"],
                    do_sample=True,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            return outputs
        
        logger.info("Generating response...")
        # Generate the output
        with torch.no_grad():
            outputs = self._inference_model.generate(
                input_ids=inputs,
                max_new_tokens=self._inference_config["max_new_tokens"],
                use_cache=self._inference_config["use_cache"],
                temperature=self._inference_config["temperature"],
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        
        outputs = outputs.clamp(min=0, max=self._tokenizer.vocab_size - 1)

        response = self._tokenizer.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        logger.info(f"Inference completed successfully.\n\tPrompt: {prompt}\n\tResponse: {response}")
        return response
    
    def save_model(self, path: str):
        logger.info(f"Saving model to: {path}")
        
        # Save the model and tokenizer
        self._model.save_pretrained(path)
        self._tokenizer.save_pretrained(path)
        logger.info("Model and tokenizer saved successfully")

if __name__ == '__main__':
    logger.info("Starting fine-tuning script for Apple Silicon...")
    
    parser = argparse.ArgumentParser(
        "Fine-tune LLMs on Apple Silicon"
    )
    parser.add_argument(
        '-c',
        '--config-path',
        dest='config_path',
        required=False,
        default='ft_config_mac.yaml',
        type=str,
        help='Path to the config yml/yaml file'
    )

    args = parser.parse_args()
    logger.info(f"Using config file: {args.config_path}")
    
    tuner = UnslothAppleLLMFineTuner(config_path=args.config_path)
    tuner.train()
    tuner.inference(
        prompt="hello",
        stream=False
    )
    tuner.save_model("./ft_model_mac")
    
    logger.info("Script completed successfully") 