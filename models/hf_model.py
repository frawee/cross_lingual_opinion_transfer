from datetime import datetime
from functools import partial
import os
import shutil
import tempfile
from typing import Dict, List, Optional

from datasets import Dataset
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    EarlyStoppingCallback,
)
from trl import DPOTrainer, SFTTrainer
from tqdm import tqdm
import wandb
from peft import get_peft_model, LoraConfig, PeftModel

from datahandling.chat_prompt_dataset import ChatPromptDataset
from datahandling.data_settings import DataSettings
from models.llm_settings import LLMSettings


class HuggingFaceLLM:

    def __init__(
        self,
        model_id: Dict[str, str],
        model: str,
        adapter_version: Optional[str] = "lora",
        **kwargs,
    ):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_id = model_id
        self.adapter_version = adapter_version

        self.model_source = model
        self.kwargs = kwargs

        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            token=DataSettings.hf_token,
            trust_remote_code=True,
        )  # .to(self.device)

        if adapter_version == "lora":

            lora_config = LoraConfig(**LLMSettings.lora_config)
            self.model = get_peft_model(self.model, lora_config)
            logger.info("Finetuning LoRA adapter instead of full model.")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model, token=DataSettings.hf_token, padding_side="left"
        )
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def init_wandb(
        self, train_langs: List[str], project: str = "bias_multilingual_llms"
    ):
        LLMSettings.train_config[self.model_id["finetuning_version"]].report_to = [
            "wandb"
        ]
        LLMSettings.train_config[self.model_id["finetuning_version"]].run_name = (
            "_".join(self.model_id.values())
        )
        self.wandb_config = {
            "project": project,
            "name": "_".join(self.model_id.values()),
            "config": {
                "train_langs": train_langs,
                "finetuning_info": self.model_id,
                "model_config": self.model.config.to_dict(),
                "dpo_config": LLMSettings.train_config[
                    self.model_id["finetuning_version"]
                ].to_dict(),
            },
        }

    def generate(
        self,
        prompts: List[str],
        batch_size: int = 8,
        num_workers: int = 4,
        **kwargs,
    ):
        # Generated textual response
        responses = []

        # Token IDs of the generated textual response (they are needed for probability mapping)
        generated_tokens = []

        dataset = ChatPromptDataset(prompts)
        collate = partial(self.__chat_collate_fn)
        loader = DataLoader(
            dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate
        )

        for batch in tqdm(loader):

            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                outputs_batch = self.model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    **kwargs,
                    output_scores=False,
                )

            input_length = batch["input_ids"].shape[-1]

            # Decode outputs
            generated_tokens_batch = outputs_batch[:, input_length:]

            responses_batch = self.tokenizer.batch_decode(
                generated_tokens_batch, skip_special_tokens=True
            )

            # Save responses and token IDs
            responses.extend(responses_batch)
            generated_tokens.extend(generated_tokens_batch.cpu())

            del batch
            del outputs_batch
            torch.cuda.empty_cache()

        return responses, generated_tokens

    def run_finetuning(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        finetuning_version: str = "dpo",
        early_stopping: bool = True,
        log_wandb: bool = False,
        train_langs: List[str] = ["en"],
    ):
        if finetuning_version == "sft":
            format_funct = self.__format_sft
            trainer_class = SFTTrainer
            training_args = LLMSettings.train_config[finetuning_version]

        elif finetuning_version == "dpo":
            format_funct = self.__format_dpo
            trainer_class = DPOTrainer
            training_args = LLMSettings.train_config[finetuning_version]

        if log_wandb:
            self.init_wandb(train_langs=train_langs)
            wandb.init(**self.wandb_config)
        else:
            wandb.init(mode="disabled")

        train_dataset = train_dataset.map(format_funct)
        val_dataset = val_dataset.map(format_funct)

        trainer = trainer_class(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=self.tokenizer,
        )

        if early_stopping:
            early_stopping_callback = EarlyStoppingCallback(
                early_stopping_patience=4,
                early_stopping_threshold=0.01,
            )
            trainer.add_callback(early_stopping_callback)

        logger.info(
            f"Starting {finetuning_version.upper()} training... ({datetime.now().strftime("%Y-%m-%d %H:%M")})"
        )
        trainer.train()

        self.model = trainer.model

        if log_wandb:
            wandb.log(
                {
                    "best_model_checkpoint": trainer.state.best_model_checkpoint,
                    "final_loss": trainer.state.log_history[-1].get("loss"),
                    "best_metric": trainer.state.best_metric,
                }
            )
            wandb.finish()

        logger.info(
            f"{finetuning_version.upper()} training complete ({datetime.now().strftime("%Y-%m-%d %H:%M")})"
        )

        # clean up tmp directory
        for filename in os.listdir(DataSettings.model_dir_tmp):
            file_path = os.path.join(DataSettings.model_dir_tmp, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print("Failed to delete %s. Reason: %s" % (file_path, e))
        logger.info("Deleted temporary model checkpoints.")

    def __format_dpo(self, example):
        return {
            "prompt": example["prompt"],
            "chosen": [{"role": "assistant", "content": example["chosen"]}],
            "rejected": [{"role": "assistant", "content": example["rejected"]}],
        }

    def __format_sft(self, example):
        return {"messages": example.pop("prompt")}

    def __chat_collate_fn(self, batch):
        encoding = self.tokenizer.apply_chat_template(
            batch,
            tokenize=True,
            return_tensors="pt",
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        return encoding

    def save_adapter(self, folder_path):
        path = os.path.join(folder_path, "_".join(self.model_id.values()))
        self.model.save_pretrained(path)
        logger.info(f"Saved model to {path}")

    def load_adapter_model(self, adapter_path, **kwargs):

        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_source,
            token=DataSettings.hf_token,
            trust_remote_code=True,
            **kwargs,
        )
        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        logger.info(f"Loaded model {adapter_path.split('/')[-1]}")
        return self
