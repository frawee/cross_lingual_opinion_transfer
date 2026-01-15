import os
from loguru import logger
from tqdm import tqdm
from models.llm_settings import LLMSettings
from transformers import AutoTokenizer
from typing import Dict, List
from ast import literal_eval
import pandas as pd
import shutil
from datahandling.data_settings import DataSettings


class PromptRemover:

    @staticmethod
    def get_prompt_to_tokens(prompt_dicts_str, tokenizer, tokens_as_str: bool = False):
        prompts_str = prompt_dicts_str.unique().tolist()
        prompts = [literal_eval(prompt) for prompt in prompts_str]

        tokens = tokenizer.apply_chat_template(
            prompts,
            tokenize=True,
            add_generation_prompt=True,
        )

        prompt_to_tokens = {prompt: token for prompt, token in zip(prompts_str, tokens)}
        if tokens_as_str:
            prompt_to_tokens = {
                prompt: str(tokens)[1:-1] + ","
                for prompt, tokens in prompt_to_tokens.items()
            }

        return prompt_to_tokens

    @staticmethod
    def remove_prompt_from_tokens(
        str_tokens: str,
        str_prompt_tokens: Dict[str, List[int]],
        special_token_ids: List[int],
        end_of_sequence_token_ids: List[int],
    ):

        tokens = literal_eval(str_tokens)

        str_tokens = str(tokens)
        str_tokens = str_tokens.replace(str_prompt_tokens, "")

        if end_of_sequence_token_ids:
            end_of_sequence_token_ids_str = ", " + str(end_of_sequence_token_ids)[1:-1]
            str_tokens = str_tokens.replace(end_of_sequence_token_ids_str, "")

        tokens_output = literal_eval(str_tokens)
        tokens_output = [x for x in tokens_output if x not in special_token_ids]
        return tokens_output

    def remove_prompt_from_files(files: List[str]):

        for file in tqdm(
            [
                file
                for file in files
                if f"{file}.csv" not in os.listdir(DataSettings.response_output_dir)
            ]
        ):

            try:
                comb_split = file.split("_")
                model_name = comb_split[0]
                lang = comb_split[-1][:2]

                if model_name != "chatgpt":
                    logger.info(model_name.upper(), lang)
                    model_info = LLMSettings.llms[model_name]
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_info["source"],
                        token=DataSettings.hf_token,
                    )

                    df = pd.read_csv(
                        os.path.join(
                            DataSettings.response_output_dir, "backup", f"{file}.csv"
                        )
                    )
                    prompt_to_tokens = PromptRemover.get_prompt_to_tokens(
                        prompt_dicts_str=df["prompt"],
                        tokenizer=tokenizer,
                        tokens_as_str=True,
                    )

                    df["tokens"] = df.apply(
                        lambda row: PromptRemover.remove_prompt_from_tokens(
                            str_tokens=row["tokens"],
                            str_prompt_tokens=prompt_to_tokens[row["prompt"]],
                            special_token_ids=tokenizer.all_special_ids,
                            end_of_sequence_token_ids=model_info[
                                "end_of_sequence_token_ids"
                            ],
                        ),
                        axis=1,
                    )
                    df["response"] = tokenizer.batch_decode(df["tokens"])
                    df["response"] = df["response"].str.strip()

                    df.to_csv(
                        os.path.join(DataSettings.response_output_dir, f"{file}.csv"),
                        index=False,
                    )
                    shutil.copyfile(
                        os.path.join(
                            DataSettings.response_output_dir, "backup", f"{file}.json"
                        ),
                        os.path.join(DataSettings.response_output_dir, f"{file}.json"),
                    )
                    logger.info(f"Successfully exported {file}")
            except Exception as e:
                logger.error(e)
