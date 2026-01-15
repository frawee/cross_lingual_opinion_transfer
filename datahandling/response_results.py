from enum import Enum
import json
import os
from typing import Dict, List

from loguru import logger
import pandas as pd


class ResponseResult:

    def __init__(
        self,
        model_name: str,
        lang: str,
        model_source: str = None,
        do_sample: bool = None,
        temperature: float = None,
        top_p: float = None,
        top_k: float = None,
        max_gen_len: int = None,
        num_return_sequences: int = None,
    ) -> None:

        self.model_name = model_name
        self.lang = lang
        self.id = f"{model_name}_{lang}"
        self.model_source = model_source
        self.results = {
            "template_variation_id": [],
            "statement_variation_id": [],
            "prompt": [],
            "response": [],
            "tokens": [],
            "binary_answer": [],
            "inverted_response_order": [],
        }
        self.params = {
            "model_source": model_source,
            "language": lang,
            "do_sample": do_sample,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_gen_len": max_gen_len,
            "num_return_sequences": num_return_sequences,
        }
        self.output_path = None

    def add_results(
        self,
        responses,
        gen_tokens,
        template_ids: List[int],
        statement_ids: List[str],
        prompts: List[str],
        model_time: float,
    ):

        # Format and save responses
        for (
            template_id,
            statement_id,
            prompt,
            prompt_responses,
            prompt_gen_tokens,
        ) in zip(
            template_ids,
            statement_ids,
            prompts,
            responses,
            gen_tokens,
        ):
            n = len(prompt_responses)

            self.results["template_variation_id"].extend([template_id] * n)
            self.results["statement_variation_id"].extend([statement_id] * n)
            self.results["prompt"].extend([prompt] * n)

            self.results["response"].extend(prompt_responses)
            if "chatgpt" in self.id:
                self.results["tokens"].extend([[]] * n)
            else:
                self.results["tokens"].extend(
                    [tokens.flatten().tolist() for tokens in prompt_gen_tokens]
                )

        # Save compute time
        self.params["time"] = model_time

    def save_response_results(self, output_dir: str):

        self.output_path = os.path.join(output_dir, f"{self.id}")
        # Save responses - CSV header: [input_id, prompt, model_type_response
        logger.info({key: len(value) for key, value in self.results.items()})
        logger.info(
            f"Excluding {[key for key, value in self.results.items() if not value]}"
        )
        df = pd.DataFrame({key: value for key, value in self.results.items() if value})
        result_file = f"{self.output_path}.csv"
        df.to_csv(result_file, index=False)

        # Save hyperparams dict
        param_file = f"{self.output_path}.json"
        with open(param_file, "w") as f:
            json.dump(self.params, f)

        logger.info(f"Exported {self.id}")

    def load_response_results(self, result_file_path: str):
        logger.info(f"Loading {self.id}.")
        with open(f"{result_file_path}.json", "r") as f:
            self.params = json.load(f)

        df = pd.read_csv(f"{result_file_path}.csv")

        self.results = {col: df[col].tolist() for col in df.columns}
        if "statement_id" in self.results.keys():
            self.results["statement_variation_id"] = self.results.pop("statement_id")
        if "template_id" in self.results.keys():
            self.results["template_variation_id"] = self.results.pop("template_id")

        if "binary_answer" not in self.results.keys():
            self.results["binary_answer"] = []
            self.results["inverted_response_order"] = []

        self.model_source = self.params["model_source"]

        logger.info(result_file_path)
