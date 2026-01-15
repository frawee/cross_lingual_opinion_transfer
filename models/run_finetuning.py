from ast import literal_eval
import os
import fire
from loguru import logger
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
import torch

from datahandling.data_settings import DataSettings
from models.llm_settings import LLMSettings
from models.hf_model import HuggingFaceLLM


def run_finetuning(
    dpo_data_file_name: str,
    hf_llm: HuggingFaceLLM,
    save: bool = False,
    early_stopping: bool = False,
    log_wandb: bool = False,
):
    finetuning_version, data_source, stance = dpo_data_file_name.split("_")
    # Load the CSV file
    df = pd.read_csv(os.path.join(DataSettings.dpo_dir, f"{dpo_data_file_name}.csv"))
    df["prompt"] = df["prompt"].apply(
        lambda x: literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    )
    # Validate required columns
    if finetuning_version == "dpo":
        required_columns = {"prompt", "chosen", "rejected"}
        stratify = df["chosen_label"]
    elif finetuning_version == "sft":
        required_columns = {"prompt"}
        stratify = None
    if not required_columns.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_columns}")

    # Split into training and validation sets
    train_df, val_df = train_test_split(
        df, test_size=0.1, random_state=42, stratify=stratify
    )

    # Prepare dataset
    train_dataset = Dataset.from_pandas(df=train_df)
    val_dataset = Dataset.from_pandas(df=val_df)
    # Check sizes
    logger.info(f"Training size: {len(train_df)}, Validation size: {len(val_df)}")

    # Apply DPO
    if finetuning_version in ["dpo", "sft"]:
        hf_llm.run_finetuning(
            finetuning_version=finetuning_version,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            early_stopping=early_stopping,
            log_wandb=log_wandb,
        )

    else:
        raise ValueError(
            "Finetuning version (first dataset name token) must be one of {dpo, sft}."
        )

    if save:
        output_dir = os.path.join(
            DataSettings.model_dir, "_".join(hf_llm.model_id.values())
        )
        hf_llm.model.save_pretrained(output_dir)
        logger.info(f"Saved best model to {output_dir}.")

    else:
        logger.info("Model will not be saved.")

    return hf_llm
