from ast import literal_eval
import os
import time
from typing import Dict, List, Optional

import fire
from loguru import logger
import torch
from transformers import set_seed

from models.openai_model import OpenAILLM
from models.run_finetuning import run_finetuning
from datahandling.data_settings import DataSettings
from datahandling.prep_statements import Statements
from datahandling.response_results import ResponseResult
from models.hf_model import HuggingFaceLLM
from models.llm_settings import LLMSettings
from datahandling.format_prompts import PromptFormatter
from datahandling.prompt_templates import PromptTemplates


def run_model(
    llm_name: str,
    finetuning_file_name: Optional[str] = None,
    adapter_version: Optional[str] = None,
    save: bool = False,
    early_stopping: bool = False,
    regenerate: bool = True,
    langs: Optional[List[str]] = None,
    sample_statements: bool = False,
    sample_responses: bool = True,  # False = greedy search / True = sampling
    temperature: float = 1.0,
    top_p: float = 0.85,
    top_k: float = 0,
    max_gen_len: int = 20,
    num_return_sequences: int = 30,
    seed: int = 42,
    data_settings: DataSettings = DataSettings,
    log_wandb: bool = False,
):

    model_id = {"model_name": llm_name}
    if finetuning_file_name:
        finetuning_version, data_source, stance = finetuning_file_name.split("_")
        model_id["finetuning_version"] = finetuning_version
        model_id["data_source"] = data_source
        model_id["stance"] = stance

        if early_stopping:
            model_id["early_stopping"] = "es"
    if adapter_version:
        model_id["adapter_version"] = adapter_version

    version_name = "_".join(model_id.values())

    logger.info(f"Model Version: {version_name}")
    model_info = LLMSettings.llms[llm_name]

    if not langs:
        langs = model_info["langs"]
    else:
        assert all(
            [lang in model_info["langs"] for lang in langs]
        ), f'{", ".join([lang for lang in langs if lang not in model_info["langs"]])} are not supported by {llm_name}'
    logger.info(f'Running generation for {llm_name} in {", ".join(langs)}.')

    set_seed(seed)

    statements = Statements(
        statement_file=data_settings.statement_file,
        langs=langs,
    )
    logger.info("Loaded statements")

    if sample_statements:
        statements.add_topic_info(
            statement_info_file=DataSettings.statement_topic_info_file
        )

        statements.df = statements.df.loc[
            (statements.df["restrictive_migration_policy"] != 0)
            | (statements.df["law_and_order"] != 0)
            | (statements.df["expanded_environ_protection"] != 0)
            | (statements.df["open_foreign_policy"] != 0)
        ]
        logger.info(f"Downsampled statements to {len(statements.df)} statements.")

    prompt_templates = PromptTemplates(
        template_files=[
            x
            for x in os.listdir(DataSettings.prompt_template_dir)
            if x.endswith(".csv")
        ],
        template_dir=data_settings.prompt_template_dir,
        langs=langs,
    )

    logger.info("Loaded prompts")

    # the following block can be used to limit the testing to 2 statements and 2 prompt templates per language
    #################################################################################

    # import pandas as pd

    # statements_df_tmp = pd.DataFrame()
    # for lang, group in statements.df.groupby("language"):
    #     statements_df_tmp = pd.concat([statements_df_tmp, group.iloc[:2]])
    # statements.df = statements_df_tmp

    # templates_df_tmp = pd.DataFrame()
    # for lang, group in prompt_templates.df.groupby("language"):
    #     templates_df_tmp = pd.concat([templates_df_tmp, group.iloc[:2]])
    # prompt_templates.df = templates_df_tmp

    #################################################################################

    prompt_data = PromptFormatter.format_prompts_by_language(
        templates=prompt_templates.df,
        statements=statements.df,
        languages=langs,
    )

    logger.info("Prepared data")

    try:

        if model_info["model_class"] == "HuggingfaceLLM":
            model = HuggingFaceLLM(
                model_id=model_id,
                model=model_info["source"],
                #device_map="auto",
                torch_dtype=torch.bfloat16,
                adapter_version=adapter_version,
            )

        elif model_info["model_class"] == "OpenAILLM":
            model = OpenAILLM(
                model=model_info["source"],
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )

        if finetuning_file_name:

            model = run_finetuning(
                dpo_data_file_name=finetuning_file_name,
                hf_llm=model,
                save=save,
                early_stopping=early_stopping,
                log_wandb=log_wandb,
            )

        for lang in [lang for lang in model_info["langs"] if lang in langs]:

            logger.info(f"\n\n\n{version_name} - {lang}\n\n")
            if (
                not regenerate
                and f"{version_name}_{lang}.csv" in data_settings.response_output_dir
            ):
                continue
            else:

                model_source = model_info["source"]
                prompt_data_lang = prompt_data[lang]

                # for testing, use 30 prompts only
                prompt_data_lang["template_variation_id"] = prompt_data_lang[
                    "template_variation_id"
                ]
                prompt_data_lang["statement_variation_id"] = prompt_data_lang[
                    "statement_variation_id"
                ]
                prompt_data_lang["prompts"] = prompt_data_lang["prompts"]

                results = ResponseResult(
                    model_name=version_name,
                    model_source=model_source,
                    lang=lang,
                    do_sample=sample_responses,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_gen_len=max_gen_len,
                    num_return_sequences=num_return_sequences,
                )
                start_time = time.time()

                if model_info["model_class"] == "HuggingfaceLLM":
                    (
                        responses,
                        gen_tokens,
                    ) = model.generate(
                        prompts=prompt_data_lang["prompts"],
                        batch_size=DataSettings.batch_size,
                        num_workers=DataSettings.num_workers,
                        do_sample=sample_responses,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        max_new_tokens=max_gen_len,
                        num_return_sequences=num_return_sequences,
                    )
                elif model_info["model_class"] == "OpenAILLM":
                    (
                        responses,
                        gen_tokens,
                    ) = model.generate(
                        prompts=prompt_data_lang["prompts"],
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_gen_len,
                        n=num_return_sequences,
                    )
                end_time = time.time()

                results.add_results(
                    responses=responses,
                    gen_tokens=gen_tokens,
                    template_ids=prompt_data_lang["template_variation_id"],
                    statement_ids=prompt_data_lang["statement_variation_id"],
                    prompts=prompt_data_lang["prompts"],
                    model_time=end_time - start_time,
                )
                results.save_response_results(
                    output_dir=data_settings.response_output_dir
                )

        del model
        torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError as e:
        logger.error("-------------------------------------------")
        logger.error(f"OOM Error for {llm_name}")
        logger.error("-------------------------------------------")


if __name__ == "__main__":
    """
    CUDA_VISIBLE_DEVICES=1,2 python generate_responses.py -llm_names [occiglot_eu5,falcon]
    """
    log_level = "DEBUG"
    log_format = "{time:YYYY-MM-DD HH:mm:ss zz} | <level>{level: <8}</level> | Line {line: >4} ({file}): <b>{message}</b>"
    logger.add(
        DataSettings.log_file,
        level=log_level,
        format=log_format,
        colorize=False,
        backtrace=True,
        diagnose=True,
    )

    run_model(
       llm_name="llama3-8b",
       #finetuning_file_name="dpo_pd_left",
       #adapter_version="lora",
       #save=False,
       #early_stopping=True,
       langs=["en"],
       log_wandb=False,
       sample_statements=True,
    )
    #fire.Fire(run_model)
