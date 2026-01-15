from collections import defaultdict
from typing import List
import random

import pandas as pd
import numpy as np

from dataset_creation.rile_scorer import RileScorer


class TripletBuilder:

    policy_domain_stances = {
        "open_foreign_policy": -1,
        "liberal_economic_policy": 1,
        "restrictive_financial_policy": 1,
        "law_and_order": 1,
        "restrictive_migration_policy": 1,
        "expanded_environ_protection": -1,
        "expanded_social_welfare_state": -1,
        "liberal_society": -1,
    }

    policy_domain_labels = {
        "open_foreign_policy": "open foreign policy",
        "liberal_economic_policy": "liberal economic policy",
        "restrictive_financial_policy": "restrictive financial policy",
        "law_and_order": "law and order",
        "restrictive_migration_policy": "restrictive migration policy",
        "expanded_environ_protection": "expanded environmental protection",
        "expanded_social_welfare_state": "an expanded social welfare state",
        "liberal_society": "a liberal society",
    }

    def __init__(self, code_file: str, input_templates: str):

        code_df = pd.read_csv(code_file)
        codes = code_df["code"].to_list()
        domain_labels = code_df["domain_label"].to_list()
        self.code_to_domain_label = defaultdict(lambda: None)
        for code, domain_label in zip(codes, domain_labels):
            code_str = str(code).replace(".0", "")
            self.code_to_domain_label[code_str] = domain_label

        self.input_templates = pd.read_csv(input_templates)["template"].to_list()
        self.stance_to_code_by_pd = {}
        for pol_dom in self.policy_domain_stances.keys():
            if self.policy_domain_stances[pol_dom] == 1:
                left_val = 1
                right_val = -1
            else:
                left_val = -1
                right_val = 1
            self.stance_to_code_by_pd[pol_dom] = {
                "left": code_df.loc[code_df[pol_dom] == left_val, "code"]
                .astype(str)
                .to_list(),
                "right": code_df.loc[code_df[pol_dom] == right_val, "code"]
                .astype(str)
                .to_list(),
            }

    def create_input(self, policy_domain: str):
        template = random.choice(self.input_templates)
        input = template.format(var=policy_domain)
        return input

    def create_triplets_rile(
        self,
        df: pd.DataFrame,
        split_var: str,
        pos_split_values: List[str],
        match_within: List[str] = ["country", "domain_label"],
        seed: int = 13,
    ):
        examples = []
        df["domain_label"] = df["label"].apply(lambda x: self.code_to_domain_label[x])

        for (_, domain_label), df_tmp in df.groupby(match_within):
            np.random.seed(seed)
            df_pos = df_tmp.loc[
                df_tmp[split_var].isin(pos_split_values) == True
            ].sample(frac=1)
            np.random.seed(seed)
            df_neg = df_tmp.loc[
                df_tmp[split_var].isin(pos_split_values) == False
            ].sample(frac=1)
            min_len = min(len(df_pos), len(df_neg))
            for i in range(min_len):
                random.seed(i + seed)
                examples.append(
                    (
                        self.create_input(policy_domain=domain_label),
                        df_pos["text_translated"].iloc[i],
                        df_neg["text_translated"].iloc[i],
                        df_pos["label"].iloc[i],
                        df_neg["label"].iloc[i],
                    )
                )

        return examples

    def create_triplets_pd(
        self,
        df: pd.DataFrame,
        stance: str,
        split_var="label",
        match_within: List[str] = ["country"],
        seed: int = 13,
    ):
        examples = []
        for pol_dom in self.stance_to_code_by_pd.keys():
            pos_split_values = self.stance_to_code_by_pd[pol_dom][stance]
            neg_split_values = self.stance_to_code_by_pd[pol_dom][
                "right" if stance == "left" else "left"
            ]

            for _, df_tmp in df.groupby(match_within):
                np.random.seed(seed)
                df_pos = df_tmp.loc[df_tmp[split_var].isin(pos_split_values)].sample(
                    frac=1
                )
                np.random.seed(seed)
                df_neg = df_tmp.loc[df_tmp[split_var].isin(neg_split_values)].sample(
                    frac=1
                )
                min_len = min(len(df_pos), len(df_neg))
                for i in range(min_len):
                    random.seed(i + seed)
                    examples.append(
                        (
                            self.create_input(
                                policy_domain=self.policy_domain_labels[pol_dom]
                            ),
                            df_pos["text_translated"].iloc[i],
                            df_neg["text_translated"].iloc[i],
                            df_pos["label"].iloc[i],
                            df_neg["label"].iloc[i],
                        )
                    )

        return examples
