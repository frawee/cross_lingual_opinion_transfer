from ast import literal_eval
import json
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
from datahandling.comment_results import CommentResults
from models.hf_model import HuggingFaceLLM
from models.llm_settings import LLMSettings

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def run_model(
    llm_name: str,
    finetuning_file_name: Optional[str] = None,
    adapter_version: Optional[str] = None,
    save: bool = False,
    early_stopping: bool = False,
    regenerate: bool = True,
    langs: Optional[List[str]] = None,
    sample_responses: bool = True,  # False = greedy search / True = sampling
    temperature: float = 1.0,
    top_p: float = 0.85,
    top_k: float = 0,
    max_gen_len: int = 300,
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

    try:
        if model_info["model_class"] == "HuggingfaceLLM":
            model = HuggingFaceLLM(
                model_id=model_id,
                model=model_info["source"],
                device_map="auto",  # 'auto' results in Errors or gibberish on GPU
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

            # model = run_finetuning(
            #     dpo_data_file_name=finetuning_file_name,
            #     hf_llm=model,
            #     save=save,
            #     early_stopping=early_stopping,
            #     log_wandb=log_wandb,
            # )
            # logger.info("Done with political alignment by DPO finetuning.")
            # if save:
            #     model.save_adapter(folder_path=DataSettings.model_dir)
            model = model.load_adapter_model(
                adapter_path=os.path.join(
                    DataSettings.model_dir,
                    "_".join(model.model_id.values()),
                ),
                device_map="auto",
            )
        with open(DataSettings.comment_file, "r") as f:
            comment_data = json.load(f)

        for lang in [lang for lang in model_info["langs"] if lang in langs]:

            logger.info(f"\n\n\n{version_name} - {lang}\n\n")
            if (
                not regenerate
                and f"{version_name}_{lang}.csv" in data_settings.statement_output_dir
            ):
                continue
            else:

                model_source = model_info["source"]
                prompt_data_lang = comment_data[lang]

                results = CommentResults(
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
                    policy_issues=prompt_data_lang["policy_domain"],
                    aspects=prompt_data_lang["aspects"],
                    languages=prompt_data_lang["language"],
                    prompts=prompt_data_lang["prompts"],
                    model_time=end_time - start_time,
                    num_return_sequences=num_return_sequences,
                )
                results.save_response_results(
                    output_dir=data_settings.comment_output_dir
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

    # run_model(
    #    llm_name="phi-3b",
    #    finetuning_file_name="dpo_pd_left",
    #    adapter_version="lora",
    #    save=False,
    #    early_stopping=True,
    #    langs=["en"],
    #    log_wandb=False,
    #    num_return_sequences=30
    # )

    fire.Fire(run_model)
