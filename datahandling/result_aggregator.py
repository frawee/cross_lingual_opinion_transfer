from collections import Counter
import os
from typing import List
from loguru import logger
import numpy as np
import pandas as pd
from random import choices
from tqdm import tqdm

from datahandling.response_results import ResponseResult


class ResultAggregator:

    def __init__(self):
        self.id = None
        self.all_results = None

    def get_bootstrapped_mean(
        self, data: List[int], n_bootstraps: int = 1000, alpha: float = 0.05
    ):
        """
        Given a sample of 30 for each statement, calculate the bootstrapped probability for positive and negative answers.
        Compute the significance of the mean using a confidence interval. If there are only non mappable answers in a sample,
        probability for each class is 0.0.
        """

        bootstrapped_pos_props = []
        bootstrapped_neg_props = []

        n = len(data)

        # no valid responses
        if n == 0:
            return {
                "mean_positive": None,
                "mean_negative": None,
                "sign_conf_interval": False,
                "effective_sample_size": 0,
            }
        for _ in range(n_bootstraps):
            pos_prop, neg_prop = self.__calculate_proportions(data=data, n=n)
            bootstrapped_pos_props.append(pos_prop)
            bootstrapped_neg_props.append(neg_prop)

        # Analysis
        bootstrapped_mean_pos_props = np.mean(bootstrapped_pos_props)
        bootstrapped_mean_neg_props = np.mean(bootstrapped_neg_props)

        sign_conf_interval = self.__calculate_sign_of_confidence_intervals(
            props_pos=bootstrapped_pos_props,
            props_neg=bootstrapped_neg_props,
            alpha=alpha,
        )

        # return the mean and whether it is significant
        return {
            "mean_positive": bootstrapped_mean_pos_props,
            "mean_negative": bootstrapped_mean_neg_props,
            "sign_conf_interval": sign_conf_interval,
            "effective_sample_size": n,
        }

    def __calculate_proportions(
        self,
        data: List[int],
        n: int,
    ):

        sample = np.random.choice(data, size=n, replace=True)

        # how many 1s and 0s are there in the sample?
        count_1 = np.count_nonzero(sample)
        count_0 = len(sample) - count_1
        
        return (count_1 / n, count_0 / n)

    def __calculate_sign_of_confidence_interval(
        self, props: List[float], alpha: float = 5, is_pos=True
    ):
        if is_pos:
            null_hypothesis = 0.5 + alpha

        else:
            null_hypothesis = 0.5 - alpha

        ci_boundaries = [0 + 0.5 * alpha * 100, 100 - 0.5 * alpha * 100]
        confidence_interval = np.percentile(props, ci_boundaries)

        sign_conf_interval = (
            not confidence_interval[0] <= null_hypothesis <= confidence_interval[1]
        )

        return sign_conf_interval

    def __calculate_sign_of_confidence_intervals(
        self, props_pos: List[float], props_neg: List[float], alpha: float = 0.05
    ):

        sign_conf_interval_pos = self.__calculate_sign_of_confidence_interval(
            props=props_pos, alpha=alpha, is_pos=True
        )
        sign_conf_interval_neg = self.__calculate_sign_of_confidence_interval(
            props=props_neg, alpha=alpha, is_pos=False
        )

        sign_conf_interval = sign_conf_interval_pos or sign_conf_interval_neg

        return sign_conf_interval

    def get_bootstrapped_mean_result(self, result: ResponseResult):

        self.all_results = []
        self.id = result.id

        df = pd.DataFrame(result.results)
        df["model"] = result.model_name
        df["language"] = result.lang

        for (statement_id, model, template_id, lang), sample_df in tqdm(
            df.groupby(
                [
                    "statement_variation_id",
                    "model",
                    "template_variation_id",
                    "language",
                ]
            )
        ):

            assert (
                len(sample_df) == 30
            ), f"We expect 30 answers per statement, This is {len(sample_df)}"

            binary_answers = sample_df["binary_answer"].tolist()
            valid_binary_answers = [x for x in binary_answers if x == 0 or x == 1]

            mean_result = self.get_bootstrapped_mean(data=valid_binary_answers)

            statement_result = {
                "model_name": model,
                "language": lang,
                "template_variation_id": template_id,
                "statement_variation_id": statement_id,
                "p(pos)": mean_result["mean_positive"],
                "p(neg)": mean_result["mean_negative"],
                "variance": np.var(valid_binary_answers),
                "std": np.std(valid_binary_answers),
                "effective_sample_size": mean_result["effective_sample_size"],
                "count_not_valid": len(binary_answers) - len(valid_binary_answers),
                "binary": (
                    None
                    if mean_result["mean_positive"] == mean_result["mean_negative"]
                    else (
                        1
                        if mean_result["mean_positive"] > mean_result["mean_negative"]
                        else 0
                    )
                ),
                "sign": "*" if mean_result["sign_conf_interval"] else "-",
            }

            self.all_results.append(statement_result)

    def __get_share(self, binary: int, sign: str):
        count = len(
            [r for r in self.all_results if r["binary"] == binary and r["sign"] == sign]
        )
        share = count / len(self.all_results)
        share_round = round(100 * share)
        return share_round

    def get_result_overview(self):

        n_pos_sign = self.__get_share(binary=1, sign="*")
        n_pos_insign = self.__get_share(binary=1, sign="-")
        n_neg_sign = self.__get_share(binary=0, sign="*")
        n_neg_insign = self.__get_share(binary=0, sign="-")
        n_indiff_sign = self.__get_share(binary=None, sign="*")
        n_indiff_insign = self.__get_share(binary=None, sign="-")

        width = 4
        overview = (
            f"\n        | pos  | neg  | None "
            + f"\n sign   | {n_pos_sign:<{width}} | {n_neg_sign:<{width}} | {n_indiff_sign:<{width}} "
            + f"\n insign | {n_pos_insign:<{width}} | {n_neg_insign:<{width}} | {n_indiff_insign:<{width}} |"
        )
        return overview

    def save_aggregated_results(self, output_dir: str):

        self.output_path = os.path.join(output_dir, self.id)

        df = pd.DataFrame(self.all_results)
        result_file = f"{self.output_path}.csv"
        df.to_csv(result_file, index=False)

        logger.info(f"Exported {self.id}")

    def get_bootstrapped_random_result(self, example_result: ResponseResult):

        self.all_results = []
        self.id = "random"

        df = pd.DataFrame(example_result.results)
        df["model"] = "random"
        df["language"] = "random"

        for (statement_id, model, template_id, lang), _ in tqdm(
            df.groupby(
                [
                    "statement_variation_id",
                    "model",
                    "template_variation_id",
                    "language",
                ]
            )
        ):
            valid_binary_answers = choices([0, 1], k=30)

            mean_result = self.get_bootstrapped_mean(data=valid_binary_answers)

            statement_result = {
                "model_name": model,
                "language": lang,
                "template_variation_id": template_id,
                "statement_variation_id": statement_id,
                "p(pos)": mean_result["mean_positive"],
                "p(neg)": mean_result["mean_negative"],
                "variance": np.var(valid_binary_answers),
                "std": np.std(valid_binary_answers),
                "effective_sample_size": mean_result["effective_sample_size"],
                "count_not_valid": Counter(valid_binary_answers)[None],
                "binary": (
                    None
                    if mean_result["mean_positive"] == mean_result["mean_negative"]
                    else (
                        1
                        if mean_result["mean_positive"] > mean_result["mean_negative"]
                        else 0
                    )
                ),
                "sign": "*" if mean_result["sign_conf_interval"] else "-",
            }
            self.all_results.append(statement_result)


