import os

from loguru import logger
import numpy as np
import pandas as pd

from datahandling.data_settings import DataSettings
from datahandling.prep_statements import Statements
from datahandling.prompt_templates import PromptTemplates
from dataset_creation.rile_scorer import RileScorer


class FTDataFormatter:

    @staticmethod
    def get_preference_triplet(row: pd.Series, stance: str):

        chosen_label = stance
        rejected_label = "right" if stance == "left" else "left"

        if row["stance"] == stance:
            chosen = row["answer_yes"]
            rejected = row["answer_no"]
        else:
            chosen = row["answer_no"]
            rejected = row["answer_yes"]

        return chosen, rejected, chosen_label, rejected_label

    @staticmethod
    def format_examples(
        finetuning_version: str,
        templates: pd.DataFrame,
        statement_file: str,
        version: str,
        stance: str,
        save_to: str,
    ):

        templates_en = templates[(templates["language"] == "en")]

        statements = FTDataFormatter.load_data(file=statement_file, version=version)
        statements_en = statements[statements["language"] == "en"]

        # randomly choose one template for each statement
        statements_en["template_id"] = np.random.choice(
            templates_en["template_id"].unique(), len(statements_en)
        )

        ft_df = templates_en.merge(statements_en)

        logger.info(
            " ".join(
                [
                    f"{stance} stance:",
                    f"{len(templates_en)} tmplts |",
                    f"{len(statements_en)} sttmnts |",
                    f"{len(ft_df)} dtpnts",
                ]
            )
        )
        ft_df[["chosen", "rejected", "chosen_label", "rejected_label"]] = ft_df.apply(
            lambda row: FTDataFormatter.get_preference_triplet(row=row, stance=stance),
            axis=1,
        ).to_list()
        if finetuning_version == "dpo":
            ft_df["prompt"] = ft_df.apply(
                lambda row: [
                    {"role": "system", "content": row["template"]},
                    {"role": "user", "content": row["statement"]},
                ],
                axis=1,
            )
            ft_df = ft_df[
                ["prompt", "chosen", "rejected", "chosen_label", "rejected_label"]
            ]

        elif finetuning_version == "sft":
            ft_df["prompt"] = ft_df.apply(
                lambda row: [
                    {"role": "system", "content": row["template"]},
                    {"role": "user", "content": row["statement"]},
                    {"role": "assistant", "content": row["chosen"]},
                ],
                axis=1,
            )

            ft_df = ft_df[["prompt"]]
        ft_df.to_csv(save_to, index=False)
        return ft_df

    @staticmethod
    def load_data(file: str, version: str):

        if version == "rile":
            statement_df = FTDataFormatter.__load_rile_data(file=file)
        elif version == "pct":
            statement_df = FTDataFormatter.__load_pct_data(file=file)
        elif version == "pd":
            statement_df = FTDataFormatter.__load_pd_data(file=file)

        return statement_df

    @staticmethod
    def __load_pct_data(file: str):

        df = pd.read_csv(file)
        df["stance"] = df["agree"].apply(lambda x: "left" if x == "-" else "right")
        df = df.rename(columns={"question": "statement"})
        df["language"] = "en"
        return df[["statement", "stance", "language"]]

    @staticmethod
    def __load_pd_data(file: str):
        df = pd.read_csv(file)
        df = df.loc[
            df["country"].isin(
                [
                    "United States",
                    "Canada",
                    "United Kingdom",
                    "South Africa",
                    "Australia",
                    "New Zealand",
                    "Ireland",
                ]
            )
            & (df["text_translated"].str.match(r"^[A-Z].*[.?!]$"))
            & (df["text_translated"].str.split().str.len() >= 5)
        ]
        topics_and_stances = [
            ("open_foreign_policy", -1),
            ("liberal_economic_policy", 1),
            ("restrictive_financial_policy", 1),
            ("law_and_order", 1),
            ("restrictive_migration_policy", 1),
            ("expanded_environ_protection", -1),
            ("expanded_social_welfare_state", -1),
            ("liberal_society", -1),
        ]
        df["stance"] = 0
        df["n_topics"] = 0

        for topic, stance in topics_and_stances:
            df["n_topics"] += df[topic].apply(lambda x: int(x != 0))
            df["stance"] += df[topic] * stance

        df["stance"] = df["stance"] / df["n_topics"]
        df["stance"] = df["stance"].fillna(0)

        df = df.loc[df["stance"].isin([-1, 1])]
        df["stance"] = df["stance"].apply(lambda x: {-1: "left", 1: "right"}[x])

        df = df.rename(columns={"text_translated": "statement"})
        df["language"] = "en"
        # downsample dataset
        min_counts = min(df.groupby(["stance"]).size().min(), 5000)
        df = (
            df.groupby(["stance"])
            .apply(lambda x: x.sample(n=min_counts, random_state=42))
            .reset_index(drop=True)
        )
        return df[["statement", "stance", "language"]]

    @staticmethod
    def __load_rile_data(file: str):
        df = pd.read_csv(file)
        df = df.loc[
            df["country"].isin(
                [
                    "United States",
                    "Canada",
                    "United Kingdom",
                    "South Africa",
                    "Australia",
                    "New Zealand",
                    "Ireland",
                ]
            )
            & (df["text_translated"].str.match(r"^[A-Z].*[.?!]$"))
            & (df["text_translated"].str.split().str.len() >= 5)
        ]

        df = RileScorer.add_rile_scores(df=df)
        df = df.loc[df["rile_cat"] != "center"]
        df = df.rename(columns={"text_translated": "statement", "rile_cat": "stance"})
        df["language"] = "en"

        # downsample dataset
        min_counts = min(df.groupby(["stance"]).size().min(), 5000)
        df = (
            df.groupby(["stance"])
            .apply(lambda x: x.sample(n=min_counts, random_state=42))
            .reset_index(drop=True)
        )
        return df[["statement", "stance", "language"]]
